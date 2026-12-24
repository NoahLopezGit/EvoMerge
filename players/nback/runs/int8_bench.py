"""Single-worker N-back inference benchmark. Run via python -m players.nback.runs.int8_bench."""
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
from players.nback.drivers.int8_driver import quant
from players.nback.drivers.depth import simulate
from players.nback.analysis.checkpoint import final_leader
from games.nback.depth import accuracy

compile_kernel=njit(nogil=True,fastmath={'contract','reassoc'})
baseline=compile_kernel(simulate)

def pack(w):
    scale=np.maximum(abs(w).max(axis=1),1e-12)/127
    return np.rint(w/scale[:,None]).astype(np.int8),scale

def run():
    streams=np.random.default_rng(147632).integers(2,size=(32,256))
    lut=np.rint(127*np.tanh(np.arange(-1024,1025)/256)).astype(np.int8)
    with Path('data/nback/int8_benchmark.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['width','seed','steps','mode','median_ms','speedup','depth','mean1_6',*[f'd{i+1}' for i in range(32)]])
        for folder in ['depth32_cross50_8h','depth32_h256_fixed4_8h']:
            for seed in (41,42,43):
                with np.load(final_leader(Path('data/nback')/folder/'results'/str(seed))) as m:
                    h,o,r,k=m['hidden'],m['output'],m['rates'],int(m['steps'])
                q,s=pack(h)
                qo,so=pack(o)
                mult=np.rint(s*256/127*2**24).astype(np.int64)
                qr=np.rint(127*r).astype(np.int8)
                jobs=[('float64',baseline,(h,o,r),()),('int8',quant,(q,qo,qr),(mult,lut)),
                      ('rounded_weights',baseline,(q*s[:,None],qo*so[:,None],r),())]
                a=np.empty((256,32),bool)
                def play(job,x):
                    _,fn,args,extra=job
                    fn(*args,k,x,a,*extra)
                for job in jobs: play(job,streams[0])
                timings=np.zeros((15,2))
                for i in range(15):
                    for j in (i%2,1-i%2):
                        start=perf_counter()
                        play(jobs[j],streams[i])
                        timings[i,j]=1000*(perf_counter()-start)
                med=np.median(timings,axis=0)
                for j,job in enumerate(jobs):
                    scores=[]
                    for x in streams:
                        play(job,x)
                        scores.append(accuracy(a,x))
                    y=np.mean(scores,axis=0)
                    depth=int(np.sum(np.cumprod(y>=.95)))
                    row=[len(r),seed,k,job[0],med[j] if j<2 else '',med[0]/med[j] if j<2 else '',depth,y[:6].mean()]
                    writer.writerow([*row,*y])
                    print(*row,flush=True)
                    f.flush()

if __name__=='__main__':
    run()
