"""Retest leaders from the strongest 100-generation windows and confirm the INT8 repair."""
import csv
import numpy as np
from players.nback.analysis.probe1024 import ROOT, model_at, final_leader, play
from games.nback.depth import accuracy

with (ROOT/'retests.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['seed','generation','stage','d1','d2','d2_fitted','other_outputs_changed'])
    for s in (41,42,43):
        path=ROOT/str(s)
        a=np.loadtxt(path/'generations.csv',delimiter=',',skiprows=1)
        g=max((g for g in range(100,len(a)+1,50) if a[g-1,2]==1),key=lambda g:a[g-100:g,3].mean() if a[g-100:g,2].min()==1 else 0)
        data=np.random.default_rng(3874921).integers(2,size=(128,256))
        for stage,checkpoint in [('window',path/f'leader_{g:05d}.npz'),('final',final_leader(path))]:
            h,o,r=model_at(checkpoint)
            y,trace=play((h,o,r),data)
            del trace
            orig=np.mean([accuracy(a,b) for a,b in zip(y,data)],axis=0)
            row=[s,g if stage=='window' else len(a),stage,*orig[:2]]
            if stage=='final':
                o[1]=np.load(path/'diagnostic_output2.npy')
                changed,trace=play((h,o,r),data)
                del trace
                assert np.array_equal(y[:,:,0],changed[:,:,0]) and np.array_equal(y[:,:,2:],changed[:,:,2:])
                row.extend([np.mean(changed[:,2:,1]==data[:,:-2]),0])
            else:
                row.extend(['',''])
            print(row,flush=True)
            w.writerow(row)
