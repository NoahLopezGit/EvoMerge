"""One-generation controls on final champions without crossover."""
from players.nback.analysis.probe1024 import model_at, ROOT, final_leader
from players.nback.drivers.int8_pool import VnniDriver
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import csv
from games.nback.depth import accuracy

with (ROOT/'mutation.csv').open('w',newline='') as f, ThreadPoolExecutor(10) as pool:
    w=csv.writer(f)
    w.writerow('seed rate child changed d1 d2'.split())
    streams=np.random.default_rng(717832).integers(2,size=(8,256))
    for s in (41,42,43):
        base=model_at(final_leader(ROOT/str(s)))
        d=VnniDriver(capacity=65,hidden=1024,steps=4,workers=10,executor=pool,seed=s)
        d.on_birth(0,None)
        for a,b in zip((*d._matrices[0],d.update_rates[0]),base):
            a[:]=b
        for rate in (.001,.00007,.00002):
            d.mutation_rate=rate
            changes=[0]
            for pid in range(1,65):
                d.on_birth(pid,0)
                changes.append(sum(np.count_nonzero(a!=b) for a,b in zip((*d._matrices[pid],d.update_rates[pid]),base)))
            y=np.mean([accuracy(d.predict(range(65),x),x) for x in streams],axis=0)
            for i in range(65):
                w.writerow([s,rate,i,changes[i],*y[i,:2]])
                if i: d.on_death(i,None)
            print(s,rate,np.mean(changes[1:]),y[0,:2],(y[1:,0]>=.95).sum(),flush=True)
            f.flush()
