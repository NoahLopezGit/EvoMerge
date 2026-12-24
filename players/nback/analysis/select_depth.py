"""Use the validation streams only for selection and separate streams for testing."""
from players.nback.analysis.validate_depth import replay
from pathlib import Path
import numpy as np
import os
import csv

root=Path(os.environ["NBACK_ANALYSIS_ROOT"])
v=np.loadtxt(root/'validation.csv',delimiter=',',skiprows=1)
assert len(v)==len(list(root.glob("*/leader_*.npz")))
streams=np.random.default_rng(354127).integers(2,size=(1000,256))
with (root/'selected.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['seed','generation','id','validation_depth','depth','accuracy','low95','high95'])
    for seed in [41,42,43]:
        a=v[v[:,0]==seed]
        depth=int(a[:,4].max())
        candidates=a[a[:,4]==depth]
        row=candidates[candidates[:,7:7+depth].min(1).argmax()]
        path=root/str(seed)/f"leader_{int(row[1]):05d}.npz"
        with np.load(path) as m:
            scores=np.vstack([replay(m,chunk) for chunk in np.split(streams,5)])
        avg=scores.mean(0)
        margin=1.96*scores.std(axis=0,ddof=1)/np.sqrt(len(scores))
        print(path,depth,avg[:11].round(4))
        for k,(value,delta) in enumerate(zip(avg,margin),1):
            writer.writerow([seed,int(row[1]),int(row[2]),depth,k,value,value-delta,value+delta])
