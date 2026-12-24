"""Connectivity pilot. Example: python -m players.nback.runs.sparse_trial data/nback/sparse_pilot"""
from dataclasses import asdict
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numba as nb
import numpy as np
from games.nback.depth import accuracy, evaluate, fitness
from games.nback.game import Config, run_generations
from players.nback.drivers.int8_driver import Int8Driver, LUT, WEIGHT_UNIT, quant
from players.nback.drivers.sparse import SparseDriver, dense_hidden

ARMS = dict(A=(8,8,8),B=(16,16,16),C=(32,32,32),D=(64,64,64),
            E=(16,1,128),F=(32,1,128))


def verify(hidden=1024,initial=32):
    d = SparseDriver(capacity=8,seed=811,hidden=hidden,initial=initial)
    x = np.random.default_rng(900).integers(2,size=256)
    ref = Int8Driver(hidden=d.hidden)
    y = np.empty((8,len(x),32),bool)
    for i in range(8):
        d.on_birth(i,None if i<2 else i-1,mate=0 if i>=2 else None)
        d.steps[i] = i+1
        g = d.genome(i)
        quant(dense_hidden(g),g.output,g.rates,i+1,x,y[i],ref.mult,LUT)
    np.testing.assert_array_equal(d.predict(range(8),x),y)
    if d.score_population(range(8),x)!=[fitness(a) for a in accuracy(y,x)]:
        raise ValueError("Fused scoring disagrees with reference")
    print("Predictions and fitness verified at all eight budgets",flush=True)


def train(args, arm, seed):
    initial,lower,upper=ARMS[arm]
    path=args.root/f'{arm}_{seed}'
    path.mkdir()
    cfg=Config(delay=32,length=256,population=args.population,parents=args.parents)
    net,game=np.random.SeedSequence(seed).spawn(2)
    d=SparseDriver(initial=initial,minimum=lower,maximum=upper,hidden=args.hidden,
                   capacity=cfg.population,seed=int(net.generate_state(1)[0]),
                   max_steps=args.max_steps)
    settings=dict(seed=seed,initial=initial,minimum=lower,maximum=upper,hidden=d.hidden,
        min_steps=d.min_steps,max_steps=d.max_steps,mutation=asdict(d.mutation),
        crossover=.5,generations=args.generations,workers=nb.get_num_threads(),**asdict(cfg))
    (path/'config.json').write_text(json.dumps(settings,indent=2))
    with (path/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('generation rank pid parent mate depth frontier mean steps edges recurrent add remove rewire bias leak input output seconds'.split())
        started=perf_counter()
        def report(g,ranked):
            elapsed=perf_counter()-started
            for rank,(pid,score) in enumerate(ranked,1):
                s=d.slots[pid]
                w.writerow([g,rank,pid,*d.lineage[pid],*score,d.steps[pid],
                            d.pool.counts[s].sum(),*d.events[s],elapsed])
            if g==1 or g%20==0 or g==args.generations:
                pid,best=ranked[0]
                net=d.genome(pid)
                np.savez_compressed(path/f'leader_{g:05d}.npz',**net._asdict(),steps=d.steps[pid],
                                    pid=pid,weight_unit=WEIGHT_UNIT)
                f.flush()
                print(path.name,g,best.mastered,round(best.frontier,3),d.steps[pid],
                      round(net.counts.mean(),3),round(elapsed,1),flush=True)
        run_generations(d,cfg,args.generations,game,report,evaluator=evaluate,crossover_rate=.5)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--generations',type=int,default=80)
    parser.add_argument('--population',type=int,default=32)
    parser.add_argument('--parents',type=int,default=6)
    parser.add_argument('--hidden',type=int,default=1024)
    parser.add_argument('--max-steps',type=int,default=8)
    parser.add_argument('--workers',type=int,default=nb.get_num_threads())
    parser.add_argument('--arms',choices=ARMS,nargs='+',default=list(ARMS))
    parser.add_argument('--seeds',type=int,nargs='+',default=[41,42,43])
    args=parser.parse_args()
    nb.set_num_threads(args.workers)
    verify()
    args.root.mkdir(parents=True)
    for seed in args.seeds:
        for arm in args.arms:
            train(args,arm,seed)
