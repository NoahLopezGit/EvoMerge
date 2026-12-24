"""Training sweep for simultaneous N-back. Use a fresh --output directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import json
import time
import sys
from pathlib import Path

import numpy as np

from games.nback.game import Config, run_generations
from games.nback.depth import evaluate
from players.nback.drivers.depth import DepthDriver


def train(args, *, hidden=128, steps=None, checkpoints=(), vnni=False):
    root, seed, generations, crossover, population, parents, deadline = args
    path = root / str(seed)
    path.mkdir(parents=True)
    config = Config(delay=32, length=256, population=population, parents=parents)
    net, game = np.random.SeedSequence(seed).spawn(2)
    with ThreadPoolExecutor(4) as pool, (path / "scores.csv").open("w", newline="") as f:
        opts = dict(hidden=hidden, steps=steps, seed=int(net.generate_state(1)[0]), executor=pool)
        if vnni:
            from players.nback.drivers.int8_pool import VnniDriver, WEIGHT_UNIT
            driver = VnniDriver(capacity=population, workers=4, **opts)
        else:
            driver = DepthDriver(**opts)
        settings = dict(seed=seed, generations=generations, depth=32, length=256,
                        population=population, parents=parents, hidden=hidden, mutation_rate=.001,
                        mutation_scale=.3, threshold=.95, min_steps=steps or 1, max_steps=steps or 8,
                        step_mutation=.05, crossover_rate=crossover)
        if vnni:
            settings.update(driver="VnniDriver", weight_unit=WEIGHT_UNIT, workers=4,
                            deadline=deadline, steps=steps, rate_divisor=127)
        (path / "config.json").write_text(json.dumps(settings, indent=2))
        started = time.time()
        finished = False
        writer = csv.writer(f)
        writer.writerow(["generation","rank","id","steps","mastered","frontier","mean"] + (["parent","mate"] if crossover else []))

        def report(g, ranked):
            nonlocal finished
            finished = g == generations or (deadline is not None and time.time() >= deadline)
            for rank, (pid, score) in enumerate(ranked, 1):
                writer.writerow([g, rank, pid, driver.steps[pid], *score] +
                                (list(driver.lineage[pid]) if crossover else []))
            if g == 1 or g % 50 == 0 or g in checkpoints or finished:
                pid = ranked[0][0]
                h, o = driver._matrices[pid]
                np.savez(path / f"leader_{g:05d}.npz", hidden=h, output=o,
                         rates=driver.update_rates[pid], steps=driver.steps[pid], pid=pid,
                         **({"weight_unit": WEIGHT_UNIT} if vnni else {}))
                f.flush()
                if finished:
                    settings["generations"] = g
                    (path / "config.json").write_text(json.dumps(settings, indent=2))
            if g == 1 or g % 10 == 0 or g in checkpoints or finished:
                f.flush()
                now = time.time()
                status = "complete" if finished else "running"
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} seed={seed} generation={g} "
                      f"mastered={ranked[0][1].mastered} steps={driver.steps[ranked[0][0]]} "
                      f"gen_per_sec={g/max(.001, now-started):.2f} {status}", flush=True)

        run_generations(driver, config, generations, game, report, evaluator=evaluate,
                        crossover_rate=crossover, should_stop=lambda: finished)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/nback/depth32"))
    parser.add_argument("--generations", type=int, default=5000)
    parser.add_argument("--crossover-rate", type=float, default=0.)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--parents", type=int, default=20)
    parser.add_argument("--hours", type=float, help="Stop after this many hours or the generation limit")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--steps", type=int, choices=range(1,9), help="Fix internal updates per symbol")
    parser.add_argument("--vnni", action="store_true", help="Use aligned native INT8 with AVX-VNNI")
    args = parser.parse_args()
    if args.hours is not None and args.hours <= 0:
        parser.error("hours must be positive")
    with ThreadPoolExecutor(1) as pool:
        if args.vnni:
            from players.nback.drivers.int8_pool import VnniDriver, SUPPORTED
            from players.nback.drivers.int8_driver import Int8Driver
            if not SUPPORTED:
                parser.error("AVX-VNNI unavailable")
            d = VnniDriver(seed=42, executor=pool, hidden=args.hidden, steps=args.steps,
                           capacity=8, workers=1)
        else:
            d = DepthDriver(seed=42, executor=pool, hidden=args.hidden, steps=args.steps)
        for i in range(8):
            d.on_birth(i, None)
            d.steps[i] = args.steps or i+1
        x = np.random.default_rng(12).integers(2, size=256)
        y = d.predict(range(8), x)
        d.executor = None
        ref = Int8Driver.predict(d, range(8), x) if args.vnni else d.predict(range(8), x)
        np.testing.assert_array_equal(y, ref)
        print("Accelerated predictions verified", flush=True)
    args.output.mkdir(parents=True)
    deadline = time.time() + args.hours * 3600 if args.hours else None
    if deadline:
        print("Scheduled end", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(deadline)), flush=True)
    if deadline and sys.platform == "win32":
        import ctypes
        # Prevent automatic idle sleep only while the timed experiment runs.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(train, (args.output, s, args.generations, args.crossover_rate,
                                    args.population, args.parents, deadline),
                            hidden=args.hidden, steps=args.steps, vnni=args.vnni,
                            checkpoints=(5, 10) if args.vnni else ()) for s in (41, 42, 43)]
        for job in jobs:
            job.result()
    print("All runs complete", flush=True)
