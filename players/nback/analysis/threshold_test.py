"""Test a bias-only rescue of the first failing output, without touching training."""
from players.nback.analysis.probe_depth import features
from players.nback.analysis.checkpoint import final_leader
from pathlib import Path
import os,csv
import numpy as np

root=Path(os.environ['NBACK_ANALYSIS_ROOT'])
with (root/'threshold.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['seed','output','fraction_B','mean_logit','sd_logit','original','threshold','calibrated','weight_norm','bias'])
    for s in (41,42,43):
        with np.load(final_leader(root/str(s))) as m:
            x,y=features(m,np.random.default_rng(79231).integers(2,size=(100,256)))
            z,u=features(m,np.random.default_rng(76382).integers(2,size=(100,256)))
            for k,weights in enumerate(m['output']):
                logits=x@weights
                order=logits.argsort()
                # Start with every prediction B, then move the threshold right.
                gain=np.r_[0,(1-2*y[order,k]).cumsum()]
                j=gain.argmax()
                cut=np.nextafter(logits.min(),-np.inf) if not j else logits[order[j-1]]
                test=z@weights
                w.writerow([s,k+1,(test>0).mean(),test.mean(),test.std(), ((test>0)==u[:,k]).mean(),
                            cut,((test>cut)==u[:,k]).mean(),np.linalg.norm(weights[:-1]),weights[-1]])
