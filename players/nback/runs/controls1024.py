import csv
import numpy as np
from players.nback.runs.overnight1024 import ROOT
from players.nback.analysis.checkpoint import final_leader
from players.nback.analysis.int8_precision import replay
from players.nback.analysis.probe1024 import play,model_at
from games.nback.depth import accuracy
from concurrent.futures import ThreadPoolExecutor

def controls(s):
    p=final_leader(ROOT/str(s))
    data=np.random.default_rng(927461).integers(2,size=(24,256))
    m=dict(np.load(p))
    results=[]
    orig,_,ids,lo,hi=replay(m,data,True,True)
    value=np.where(lo[:,ids]>0,127,-127)
    print(s,ids,value.sum(0)/127,flush=True)
    for label,lookup,rounded,clamp in [('base',True,True,None),('no_state_round',True,False,None),('float',False,False,None),('force_sign',True,True,(ids,value)),('silence',True,True,(ids,0))]:
        y=orig if label=='base' else replay(m,data,lookup,rounded,clamp)[0]
        results.append([s,label,*y[:4]])
        print(s,label,y[:2],flush=True)
    return results

if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool, (ROOT/'controls.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('seed mode d1 d2 d3 d4'.split())
        for rows in pool.map(controls,(41,42,43)):
            w.writerows(rows)

