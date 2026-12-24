"""Paired mutation budget experiments. Run with python -m players.nback.runs.budget_sweep ROOT."""
import json, sys, time, os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from dataclasses import asdict, replace
import numba as nb
import numpy as np
from games.nback.game import Config, run_generations
from games.nback.depth import accuracy, fitness, evaluate
from players.nback.drivers.sparse import Mutation, SparseDriver
from players.nback.analysis.sparse_analysis import replay, load, probe

source=Path("data/nback/sparse_h1152_k16_8h/results")
keys="recurrent add remove rewire bias leak input_weight output step_probability exponent".split()

def arms(large):
    yield "default",Mutation()
    for key in keys:
        if key=="exponent" and not large:
            continue
        for mult in (0,.8,1.2,10):
            value=getattr(Mutation(),key)*mult
            if key=="exponent":
                value=min(1,value)
            yield f"{key}_{mult if key!='exponent' else value}",replace(Mutation(),**{key:value})
    yield "step_probability_20",replace(Mutation(),step_probability=1.)

class Restart(SparseDriver):
    def on_birth(self,player_id,parent_id,**kwargs):
        super().on_birth(player_id,parent_id,**kwargs)
        if parent_id is None:
            for dst,src in zip(self.genome(player_id),self.start[0]):
                np.copyto(dst,src)
            self.steps[player_id]=self.start[1]

def run(root,seed,name,mutation):
    nb.set_num_threads(2)
    large=seed<100
    n,pop,gens=(1152,15,40) if large else (128,25,200)
    path=root/f"{seed}_{name}".replace(".","p")
    if path.with_suffix(".json").exists():
        return path.name
    net,game=np.random.SeedSequence(seed+10000).spawn(2)
    d=(Restart if large else SparseDriver)(capacity=pop,hidden=n,initial=16,
        mutation=mutation,seed=int(net.generate_state(1)[0]))
    if large:
        d.start=load(sorted((source/str(seed)).glob("leader_*.npz"))[-1])
    cfg=Config(delay=32,length=256,population=pop,parents=pop//5)
    hist=[]
    def report(g,ranked):
        pid,s=ranked[0]
        hist.append([g,*s,d.steps[pid],float(d.genome(pid).counts.mean())])
        if g==gens:
            np.savez_compressed(path.with_suffix(".npz"),**d.genome(pid)._asdict(),steps=d.steps[pid])
    run_generations(d,cfg,gens,game,report,evaluator=evaluate,crossover_rate=.5)
    model,k=load(path.with_suffix(".npz"))
    data=np.random.default_rng(429751).integers(2,size=(64,256))
    y,x=replay(model,k,data)
    a=np.mean([accuracy(u,v) for u,v in zip(y[32:],data[32:])],axis=0)
    # Use a fixed feature subset of samples for fitting, all hidden units.
    b=probe(x,data)
    result=dict(seed=seed,arm=name,mutation=asdict(mutation),budgets=d.budgets.tolist(),
                hidden=n,population=pop,generations=gens,history=hist,steps=k,
                depth=fitness(a).mastered,probe=fitness(b).mastered,
                scores=a.tolist(),decoded=b.tolist(),fanin=float(model.counts.mean()),
                fan_sd=float(model.counts.std()),rate=float(model.rates.mean()/127),
                saturation=float((np.abs(x[32:,32:])>=121).mean()))
    path.with_suffix(".tmp").write_text(json.dumps(result))
    path.with_suffix(".tmp").replace(path.with_suffix(".json"))
    return path.name

if __name__=="__main__":
    root=Path(sys.argv[1])
    root.mkdir(exist_ok=True,parents=True)
    seeds=[101,102,103,104,41,42,43]
    jobs=[(root,s,name,m) for s in seeds for name,m in arms(s<100)]
    np.random.default_rng(123).shuffle(jobs)
    jobs.sort(key=lambda j:j[2]!='default')
    start=time.time()
    print(len(jobs),'trials',flush=True)
    with ProcessPoolExecutor(7) as pool:
        tasks=[pool.submit(run,*job) for job in jobs]
        for i,t in enumerate(as_completed(tasks),1):
            print(i,t.result(),round(time.time()-start,1),flush=True)


