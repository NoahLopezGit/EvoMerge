"""Quick paired full-generation benchmark for aligned networks."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from games.nback.depth import evaluate
from games.nback.game import Config, run_generations
from players.nback.drivers.int8_driver import Int8Driver
from players.nback.drivers.int8_fast import Fast128, SUPPORTED
from players.nback.drivers.int8_pool import VnniDriver


def run(pool, cls, width, seed):
    cfg = Config(delay=32, length=256, population=16, parents=4)
    extra = dict(workers=4,capacity=cfg.population) if cls is VnniDriver else {}
    driver = cls(hidden=width, steps=4, seed=seed, executor=pool, **extra)
    times, history = [], []
    def record(g, ranked):
        times.append(perf_counter())
        history.append(ranked)
    run_generations(driver,cfg,5,seed+1000,record,evaluator=evaluate,crossover_rate=.5)
    return history, (times[-1]-times[1])*1000/3


def main():
    if not SUPPORTED:
        raise SystemExit("Requires AVX-VNNI")
    dest = Path('data/nback/int8_native/aligned.csv')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as pool, dest.open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['width','seed','driver','ms_per_generation'])
        for n in (128,256,512,1024):
            classes = [Int8Driver,VnniDriver] + ([Fast128] if n==128 else [])
            samples = {cls:[] for cls in classes}
            for i in range(3):
                reference = None
                for cls in classes[i%len(classes):]+classes[:i%len(classes)]:
                    history,ms = run(pool,cls,n,41+i)
                    if reference is not None and history != reference:
                        raise AssertionError((cls,n,i))
                    reference = history
                    samples[cls].append(ms)
                    w.writerow([n,41+i,cls.__name__,ms])
                    f.flush()
            print(n,{c.__name__:round(float(np.median(v)),3) for c,v in samples.items()},flush=True)


if __name__=='__main__':
    main()
