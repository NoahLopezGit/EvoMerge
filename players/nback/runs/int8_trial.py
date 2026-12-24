"""Reproduce the fixed-four-step native INT8 pilot in a fresh output directory."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from games.nback.game import Config, run_generations
from games.nback.depth import evaluate
from players.nback.drivers.depth import DepthDriver
from players.nback.drivers.int8_driver import Int8Driver, WEIGHT_UNIT


def trial(pool, cls, width, seed, generations, path=None, **driver_options):
    net, game = np.random.SeedSequence(seed).spawn(2)
    d = cls(hidden=width, seed=int(net.generate_state(1)[0]), steps=4, executor=pool, **driver_options)
    cfg = Config(delay=32, length=256, population=64, parents=12)
    rows = []
    def save(pid, name):
        h, o = d._matrices[pid]
        np.savez(path/name, hidden=h, output=o, rates=d.update_rates[pid],
                 steps=4, pid=pid, weight_unit=WEIGHT_UNIT if isinstance(d, Int8Driver) else 1)
    def report(g, ranked):
        pid, best = ranked[0]
        rows.append([g, pid, *best, np.mean([f.mastered for _, f in ranked]), perf_counter()-start])
        if path and (g==1 or g%50==0 or g==generations):
            if g==1:
                save(0, 'founder')
            save(pid, f'leader_{g:05d}')
            print(path.name, g, best.mastered, round(rows[-1][-1],2), flush=True)
    if path:
        path.mkdir()
        (path/'config.json').write_text(json.dumps(dict(seed=seed, hidden=width,
            generations=generations, driver=cls.__name__, steps=4, population=64, parents=12,
            crossover=.5, depth=32, length=256, mutation_rate=.001, mutation_scale=.3, **driver_options), indent=2))
    start = perf_counter()
    run_generations(d, cfg, generations, game, report, evaluator=evaluate, crossover_rate=.5)
    if path:
        with (path/'progress.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow('generation pid depth frontier mean population_depth seconds'.split())
            w.writerows(rows)
    return (rows[-1][-1]-rows[0][-1])/(generations-1)


def main(root, generations):
    root.mkdir(parents=True)
    with ThreadPoolExecutor(4) as pool:
        times = {c: [] for c in (DepthDriver, Int8Driver)}
        for i in range(5):
            for cls in list(times)[::(-1)**i]:
                times[cls].append(trial(pool, cls, 128, 501+i, 10))
        ratio = np.median(times[DepthDriver])/np.median(times[Int8Driver])
        width = max(136, 8*round(128*ratio/8))
        bench = dict(float64=times[DepthDriver], int8=times[Int8Driver], ratio=ratio, width=width)
        print(bench, flush=True)
        (root/'timing.json').write_text(json.dumps(bench, indent=2))
        for cls, n in [(Int8Driver,128), (Int8Driver,width), (DepthDriver,128)]:
            for seed in (41,42,43):
                trial(pool, cls, n, seed, generations, root/f'{cls.__name__}_{n}_{seed}')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--generations', type=int, default=300)
    parser.add_argument('--pooled-workers', '--vnni-workers', type=int,
                        help='Train aligned INT8 with this many workers')
    parser.add_argument('--hidden', type=int, help='Aligned width, a multiple of 32 (default 128)')
    args = parser.parse_args()
    if args.pooled_workers is None:
        if args.hidden is not None:
            parser.error('--hidden requires --vnni-workers')
        main(args.root, args.generations)
    else:
        from players.nback.drivers.int8_pool import VnniDriver, SUPPORTED, nb
        width = 128 if args.hidden is None else args.hidden
        if not 32 <= width <= 32000 or width % 32:
            parser.error('--hidden must be a multiple of 32 between 32 and 32000')
        if not 1 <= args.pooled_workers <= nb.config.NUMBA_NUM_THREADS:
            parser.error('Worker count exceeds available threads or is below 1')
        if not SUPPORTED:
            print('AVX-VNNI unavailable, using portable INT8 scoring')
        args.root.mkdir(parents=True)
        with ThreadPoolExecutor(args.pooled_workers) as pool:
            for seed in (41,42,43):
                trial(pool, VnniDriver, width, seed, args.generations,
                      args.root/f'VnniDriver_{width}_{seed}', capacity=64, workers=args.pooled_workers)
