"""Matched 128-neuron comparison. Run as a module from the repository root."""
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
from pathlib import Path
from dataclasses import asdict
import json, csv, time
import numpy as np
import numba as nb
from games.nback.game import Config,run_generations
from games.nback.depth import evaluate
from players.nback.drivers.depth import DepthDriver
from players.nback.drivers.int8_pool import VnniDriver
from players.nback.drivers.adaptive import AdaptiveVnni
from players.nback.runs.scales1024 import ScaleStrategy
from players.nback.drivers.sparse import SparseDriver, Mutation
from players.nback.drivers.ternary import TernaryDriver, Dynamics

root=Path('data/nback/matched_128')
cfg=Config(delay=32,length=256,population=25,parents=5)
arms=['float','int8','sparse','strict','accum','full_strict','full_accum','short','double','adaptive','scales']
seeds=list(range(7101,7106))
ticks=[1,4]
generations=200
def driver(name,k,seed,pool,threads=2):
    net,game=np.random.SeedSequence(seed).spawn(2)
    opts=dict(hidden=128,seed=int(net.generate_state(1)[0]))
    if name=='float':
        d=DepthDriver(steps=k,executor=pool,**opts)
    elif name in ('int8','adaptive','scales'):
        cls=dict(int8=VnniDriver,adaptive=AdaptiveVnni,scales=ScaleStrategy)[name]
        d=cls(steps=k,capacity=25,workers=threads,executor=pool,**opts)
    else:
        opts.update(initial=16,minimum=1,maximum=128,capacity=25,min_steps=k,max_steps=k)
        if name in ('sparse','double'):
            m=Mutation() if name=='sparse' else Mutation(20,1,1,2,1,1,1,20)
            d=SparseDriver(mutation=m,**opts)
        else:
            dyn=Dynamics(mode='strict' if 'strict' in name else 'accumulating')
            if name=='short':
                dyn=Dynamics(limit=7,decay_start=(3,6))
            d=TernaryDriver(dynamics=dyn,fully_connected=name.startswith('full'),**opts)
    return d,game

def train(job):
    name,k,seed=job
    p=root/f'{name}-{k}-{seed}'
    if (p/'done').exists():return p.name
    p.mkdir(exist_ok=True)
    nb.set_num_threads(2)
    with ThreadPoolExecutor(2) as pool,(p/'leaders.csv').open('w',newline='') as f:
        d,game=driver(name,k,seed,pool)
        w=csv.writer(f)
        w.writerow(['generation','depth','frontier','mean','population_depth','seconds'])
        start=time.perf_counter()
        def report(i,ranked):
            pid,s=ranked[0]
            assert d.steps[pid]==k
            w.writerow([i,*s,np.mean([r.mastered for _,r in ranked]),time.perf_counter()-start])
            if i in (1,50,100,generations):
                if hasattr(d,'genome'):
                    data=d.genome(pid)._asdict()
                else:
                    h,o=d._matrices[pid]
                    data=dict(hidden=h,output=o,rates=d.update_rates[pid])
                np.savez_compressed(p/f'{i}.npz',**data)
        run_generations(d,cfg,generations,game,report,evaluator=evaluate,crossover_rate=.5)
    (p/'done').touch()
    return p.name

if __name__=='__main__':
    root.mkdir(exist_ok=True)
    (root/'plan.json').write_text(json.dumps(dict(**asdict(cfg),arms=arms,steps=ticks,seeds=seeds,
        generations=generations,crossover=.5,width=128,threshold=.95),indent=2))
    jobs=[(a,k,s) for s in seeds for k in ticks for a in arms]
    np.random.default_rng(147).shuffle(jobs)
    jobs.sort(key=lambda j:j[2]!=seeds[0])
    with ProcessPoolExecutor(7) as pool:
        for i,t in enumerate(as_completed([pool.submit(train,j) for j in jobs]),1):
            if t.exception(): print('FAILED',repr(t.exception()),flush=True)
            else:print(i,t.result(),flush=True)
