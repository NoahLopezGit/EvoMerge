"""Paired perturbations of final champions. Reuse masks and noises across knockouts."""
import csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from games.nback.depth import accuracy
from players.nback.drivers.int8_pool import VnniDriver
from players.nback.analysis.probe1024 import model_at, final_leader, ROOT as OVERNIGHT
from players.nback.runs.rates1024 import ROOT

def test(seed,pool,w):
    h,o,r=model_at(final_leader(OVERNIGHT/str(seed)))
    rng=np.random.default_rng(2468+seed)
    d=VnniDriver(capacity=33,steps=4,workers=6,hidden=1024,executor=pool,seed=seed)
    d.on_birth(0,None)
    d.h[d.slots[0]],d.o[d.slots[0]],d.r[d.slots[0]]=h,o,r
    for i in range(1,33):
        d.on_birth(i,0)
    streams=np.random.default_rng(717832).integers(2,size=(8,256))[:4]
    slots=[d.slots[i] for i in range(1,33)]
    mh,mo,mr=d.h[slots],d.o[slots],d.r[slots]
    # Scale the original integer deltas, after clipping, for a matched perturbation.
    small=np.clip(h.astype(np.int16)+np.rint((mh.astype(np.int16)-h)/16),-127,127).astype(np.int8)
    rec=mh.copy()
    rec[:,:,:3]=h[:,:3]
    rec[:,:,-1]=h[:,-1]
    for key,H,O,R in [('full',mh,mo,mr),('output_only',h,mo,r),('recurrent_only',rec,o,r),
                       ('small_hidden',small,o,r)]:
        d.h[slots],d.o[slots],d.r[slots]=H,O,R
        y=np.mean([accuracy(d.predict(range(33),x),x) for x in streams],axis=0)
        for i,(a,b) in enumerate(y[:,:2]):
            w.writerow([seed,key,i,a,b])
        print(seed,key,'base',round(y[0,0],4),'mean',round(y[1:,0].mean(),4),'pass',sum(y[1:,0]>=.95),flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool,(ROOT/'perturb.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('seed mode child d1 d2'.split())
        for s in (41,42,43):
            test(s,pool,w)
            f.flush()
