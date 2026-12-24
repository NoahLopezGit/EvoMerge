"""Measure warmed population scoring at matched tick counts."""
import argparse
import csv
import sys
from time import perf_counter
import numba as nb
import numpy as np
from players.nback.runs.ternary_trial import Trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--widths',type=int,nargs='+',default=[128,1152])
    parser.add_argument('--steps',type=int,nargs='+',default=[1,3])
    parser.add_argument('--population',type=int,default=32)
    parser.add_argument('--length',type=int,default=256)
    parser.add_argument('--depth',type=int,default=32)
    parser.add_argument('--fanin',type=int,default=16)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--repeats',type=int,default=7)
    parser.add_argument('--seed',type=int,default=41)
    args = parser.parse_args()
    nb.set_num_threads(args.workers)
    x = np.random.default_rng(args.seed).integers(2,size=args.length)
    w = csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['hidden','mode','ticks','median_players_per_sec','pool_bytes_per_player'])
    for n in args.widths:
        for mode in ('int8','strict','accumulating'):
            c = Trial(hidden=n,initial=args.fanin,maximum=min(n,max(128,args.fanin)),
                      population=args.population,length=args.length,depth=args.depth,
                      workers=args.workers)
            d = c.driver(mode,args.seed)
            ids = list(range(args.population))
            for pid in ids:
                d.on_birth(pid,None)
            for ticks in args.steps:
                for pid in ids:
                    d.steps[pid] = ticks
                d.score_population(ids,x)
                times = []
                for _ in range(args.repeats):
                    start = perf_counter()
                    d.score_population(ids,x)
                    times.append(perf_counter()-start)
                w.writerow([n,mode,ticks,round(len(ids)/np.median(times),1),
                            sum(a.nbytes for a in d.pool)//len(ids)])


if __name__ == '__main__':
    main()
