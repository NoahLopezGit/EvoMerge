"""Measure changes to prediction bits under exactly one output edit."""
from players.nback.runs.rates1024 import ROOT
from players.nback.analysis.probe1024 import play, model_at, final_leader, ROOT as OLD
import csv
import numpy as np


def analyze(s,p):
    m=model_at(final_leader(p))
    streams=np.random.default_rng(1927).integers(2,size=(24,256))
    a,v=play(m,streams)
    x=np.column_stack([(v[:,2:,-1].reshape(-1,1024).astype(np.float32)-128),np.full(24*254,127,np.float32)])
    y=streams[:,:-2].reshape(-1)
    row=m[1][1].astype(np.float32)
    z=x@row
    np.testing.assert_array_equal(z>0,a[:,2:,1].reshape(-1))
    rng=np.random.default_rng(976+s)
    idx=rng.integers(len(row),size=512)
    delta=np.clip(row[idx]+np.rint(rng.normal(0,19.2,len(idx))),-127,127)-row[idx]
    changed=z[:,None]+x[:,idx]*delta
    bits=changed>0
    flips=(bits!=(z[:,None]>0)).mean(0)
    acc=(bits==y[:,None]).mean(0)
    base=((z>0)==y).mean()
    return [p.name if p.parent==ROOT else 'overnight_'+p.name,base,(z>0).mean(),
            (flips>0).mean(),(acc>base).mean(),acc.max(),z.mean(),z.std()]


if __name__=='__main__':
    with (ROOT/'single.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('run baseline fraction_B changes_any improves best_accuracy mean_logit sd_logit'.split())
        for seed in (41,42,43):
            for p in [OLD/str(seed),*[ROOT/f'{k}_{seed}' for k in 'ABCD']]:
                if not (p/'config.json').exists() or not final_leader(p).exists():
                    continue
                row=analyze(seed,p)
                w.writerow(row)
                print(row[0],np.round(row[1:6],3),flush=True)
                f.flush()
