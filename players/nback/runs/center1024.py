"""Test escaping the constant answer on D41 by changing only the initial bias."""
import csv
import numpy as np
from players.nback.runs.rescue1024 import ROOT,states,model_at,final_leader,search

def main():
    m=model_at(final_leader(ROOT/'D_41'))
    train=np.random.default_rng(752431).integers(2,size=(400,256))
    test=np.random.default_rng(719421).integers(2,size=(128,256))
    x=states(m,train)
    z=states(m,test)
    row=m[1][1].copy()
    center=row.copy()
    center[-1]=np.clip(int(row[-1])-round(float((x[0]@row.astype(np.float32)).mean())/127),-127,127)
    x0=x[:64].reshape(-1,1025).astype(float)/127
    weights=np.linalg.solve(x0.T@x0+.001*np.eye(1025),x0.T@(2*train[:64,:-2].reshape(-1)-1))
    print('ridge',((z@weights>0)==test[:,:-2]).mean())
    print('bias',row[-1],center[-1],flush=True)
    with (ROOT/'centering.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('seed scheme expected_edits generation d2 half95 fraction_B changes_from_start'.split())
        for seed in (101,102,103):
            for mode,start in [('unchanged',row),('center',center),('reverse',-center),('zero',np.zeros_like(row))]:
                search(seed,start,mode,1.025,x,train[:,:-2],z,test[:,:-2],w)
                f.flush()

if __name__=='__main__':
    main()
