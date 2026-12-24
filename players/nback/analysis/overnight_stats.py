"""Summarize complete 200-player depth runs without loading all seeds into RAM."""
import csv
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(os.environ["NBACK_ANALYSIS_ROOT"])
with (ROOT/"generations.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["seed","generation","leader","updates","mastered","frontier","mean_depth","cross_births","selected_cross","selected_single"])
    for seed in (41,42,43):
        folder=ROOT/str(seed)
        cfg=json.loads((folder/"config.json").read_text())
        n, p = cfg["population"], cfg["parents"]
        with (folder/"scores.csv").open() as src:
            next(src)
            for start in range(1,cfg["generations"]+1,1000):
                count=min(1000,cfg["generations"]-start+1)
                x=np.loadtxt(src,delimiter=",",max_rows=n*count,usecols=(0,1,2,3,4,5,8),
                             converters={8:lambda s:float(s or -1)}).reshape(count,n,-1)
                assert (x[:,:,0]==np.arange(start,start+count)[:,None]).all()
                assert (x[:,:,1]==np.arange(1,n+1)).all()
                assert (np.diff(x[:,:,4],axis=1)<=0).all()
                assert (np.diff(np.sort(x[:,:,2],axis=1),axis=1)>0).all()
                new=(x[:,:,2]>=n+(n-p)*(x[:,:,0]-2)) & (x[:,:,0]>1)
                assert (new.sum(1)==(n-p)*(x[:,0,0]>1)).all()
                crossed=(x[:,:,6]>=0)&new
                for r in range(count):
                    w.writerow([seed,*x[r,0,[0,2,3,4]].astype(int),x[r,0,5],x[r,:,4].mean(),
                                crossed[r].sum(),crossed[r,:p].sum(),(new[r,:p]&~crossed[r,:p]).sum()])
                f.flush()
            assert not src.read().strip()
