"""Run three independent sparse populations under a shared wall-clock deadline."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

import numba as nb
import numpy as np
from games.nback.game import Config, run_generations
from games.nback.depth import evaluate
from players.nback.drivers.sparse import Mutation, SparseDriver, WEIGHT_UNIT
from players.nback.runs.sparse_trial import verify


def train(args,seed,deadline):
    nb.set_num_threads(args.workers)
    path=args.root/str(seed)
    path.mkdir()
    cfg=Config(delay=32,length=256,population=200,parents=40)
    net,game=np.random.SeedSequence(seed).spawn(2)
    base=Mutation()
    fields=('recurrent','add','remove','rewire','bias','leak','input_weight','output')
    mutation=replace(base, **{key:getattr(base,key)*args.budget_multiplier for key in fields})
    d=SparseDriver(capacity=cfg.population,hidden=args.hidden,initial=args.initial,mutation=mutation,
                   seed=int(net.generate_state(1)[0]))
    config=dict(seed=seed,hidden=d.hidden,initial=d.initial,minimum=d.minimum,maximum=d.maximum,
                min_steps=d.min_steps,max_steps=d.max_steps,mutation=asdict(d.mutation),
                crossover=.5,workers=args.workers,deadline=deadline,driver='SparseDriver',**asdict(cfg))
    start=time.time()
    done=False
    with (path/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('generation rank pid parent mate depth frontier mean steps edges recurrent add remove rewire bias leak input output seconds'.split())
        def report(g,ranked):
            nonlocal done
            now=time.time()
            elapsed=now-start
            done=now>=deadline or g==1000000
            edge_counts=d.pool.counts.sum(1)
            for rank,(pid,score) in enumerate(ranked,1):
                s=d.slots[pid]
                w.writerow([g,rank,pid,*d.lineage[pid],*score,d.steps[pid],edge_counts[s],*d.events[s],elapsed])
            pid,best=ranked[0]
            if g in (1,5,10) or g%50==0 or done:
                outfile=path/f'leader_{g:05d}.npz'
                with (path/'pending.npz').open('wb') as pending:
                    np.savez_compressed(pending,**d.genome(pid)._asdict(),steps=d.steps[pid],
                                        pid=pid,weight_unit=WEIGHT_UNIT)
                (path/'pending.npz').replace(outfile)
                config.update(generations=g,complete=done)
                (path/'pending.json').write_text(json.dumps(config,indent=2))
                (path/'pending.json').replace(path/'config.json')
            if g in (1,5) or g%10==0 or done:
                f.flush()
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} seed={seed} generation={g} "
                      f"mastered={best.mastered} frontier={best.frontier:.4f} steps={d.steps[pid]} "
                      f"mean_fanin={edge_counts[d.slots[pid]]/d.hidden:.3f} gen_per_sec={g/elapsed:.3f} "
                      f"{'complete' if done else 'running'}",flush=True)
        run_generations(d,cfg,1000000,game,report,evaluator=evaluate,crossover_rate=.5,
                        should_stop=lambda:done)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--hidden',type=int,required=True)
    parser.add_argument('--initial',type=int,required=True)
    parser.add_argument('--hours',type=float,default=8)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--budget-multiplier',type=float,default=1.,
                        help='Scale all eight mutation event counts before network-size scaling')
    args=parser.parse_args()
    if not np.isfinite(args.budget_multiplier) or args.budget_multiplier<0:
        parser.error('Expected a finite nonnegative budget multiplier')
    if not np.isfinite(args.hours) or args.hours<=0:
        parser.error('Expected positive finite hours')
    nb.set_num_threads(args.workers)
    verify(args.hidden,args.initial)
    args.root.mkdir(parents=True)
    deadline=time.time()+args.hours*3600
    print("Scheduled end",time.strftime("%Y-%m-%d %H:%M:%S",time.localtime(deadline)),flush=True)
    if sys.platform=='win32':
        import ctypes
        if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
            print('Could not prevent idle sleep',flush=True)
    with ProcessPoolExecutor(3) as pool:
        jobs=[pool.submit(train,args,s,deadline) for s in (41,42,43)]
        for job in jobs:
            job.result()
    print('All runs complete',flush=True)
