"""Measure one-generation fragility on equal streams without changing leaders."""
import csv,os
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from players.nback.analysis.checkpoint import final_leader
from players.nback.drivers.depth import DepthDriver
from games.nback.depth import accuracy, fitness

root=Path(os.environ['NBACK_ANALYSIS_ROOT'])
streams=np.random.default_rng(453821).integers(2,size=(8,256))
with (root/'mutation_stress.csv').open('w',newline='') as f, ThreadPoolExecutor(6) as pool:
    writer=csv.writer(f)
    writer.writerow(['seed','child','rate','changes','depth','d1','d2','d3','d4','fraction_B4'])
    for s in (41,42,43):
        with np.load(final_leader(root/str(s))) as m:
            h,o,r=[m[k] for k in ['hidden','output','rates']]
        driver=DepthDriver(hidden=256,seed=s,steps=4,executor=pool)
        def trial(i):
            rng=np.random.default_rng([85423,s,i])
            flat=np.r_[h.ravel(),o.ravel(),r]
            draws=rng.random(len(flat))
            idx=np.flatnonzero(draws<.001)
            delta=rng.normal(0,.3,len(idx))
            out=[]
            for rate in (.001,.00028,.0001) if i else (0.,):
                g=flat.copy()
                use=draws[idx]<rate
                g[idx[use]]+=delta[use]
                a=g[:h.size].reshape(h.shape)
                b=g[h.size:-len(r)].reshape(o.shape)
                c=g[-len(r):].clip(0,1)
                answers=np.empty((len(streams),256,4),bool)
                for stream,y in zip(streams,answers):
                    driver.kernel(a,b[:4],c,4,stream,y)
                score=np.mean([accuracy(y,x) for y,x in zip(answers,streams)],0)
                out.append([s,i,rate,use.sum(),fitness(score).mastered,*score,answers[:,4:,3].mean()])
            return out
        writer.writerows(trial(0))
        for rows in pool.map(trial,range(1,129)):
            writer.writerows(rows)
        f.flush()
