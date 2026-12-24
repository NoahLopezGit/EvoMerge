"""Matched end-to-end throughput of the overnight INT8 drivers."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from pathlib import Path
import numba
import numpy as np

from games.nback.depth import evaluate
from games.nback.game import Config, run_generations
from players.nback.drivers.int8_pool import VnniDriver
from players.nback.drivers.sparse import SparseDriver


def measure(pool, width, k, steps, ngen, seed):
    cfg=Config(delay=32,length=256,population=200,parents=40)
    if k:
        d=SparseDriver(capacity=200,hidden=width,initial=k,min_steps=steps,max_steps=steps,seed=seed)
    else:
        d=VnniDriver(capacity=200,hidden=width,steps=steps,workers=4,executor=pool,seed=seed)
    times=[]
    def report(g,ranked):
        times.append(perf_counter())
    run_generations(d,cfg,ngen+2,seed,report,evaluator=evaluate,crossover_rate=.5)
    samples=np.diff(times)[1:]
    return np.median(samples),samples.mean()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--widths',type=int,nargs='+',default=[1024,2048,4096])
    parser.add_argument('--initial',type=int,default=16)
    parser.add_argument('--steps',type=int,nargs='+',default=[4])
    parser.add_argument('--generations',type=int,default=4)
    args=parser.parse_args()
    numba.set_num_threads(4)
    with ThreadPoolExecutor(4) as pool,args.output.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow('width initial steps median_seconds mean_seconds'.split())
        runs=[(1024,0,4)]+[(n,args.initial,t) for n in args.widths for t in args.steps]+[(1024,0,4)]
        for n,k,t in runs:
            med,avg=measure(pool,n,k,t,args.generations,41)
            w.writerow([n,k,t,med,avg])
            f.flush()
            print(n,k,t,med,avg,flush=True)
