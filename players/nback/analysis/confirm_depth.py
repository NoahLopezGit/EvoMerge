"""Confirm marginal depth results with independent streams and stream-level uncertainty."""
import csv
import os
from pathlib import Path

import numpy as np
from players.nback.analysis.checkpoint import final_leader
from players.nback.analysis.validate_depth import replay


def confirm(root):
    streams = np.random.default_rng(20261214).integers(2, size=(1000,256))
    with (root/'confirmation.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed','generation','depth','accuracy','lower95','upper95'])
        for seed in (41,42,43):
            folder = root / str(seed)
            last = final_leader(folder)
            for path in dict.fromkeys([folder/'leader_05000.npz', folder/'leader_22000.npz',last]):
                if path != last and not path.exists():
                    continue
                with np.load(path) as model:
                    scores = np.vstack([replay(model, chunk) for chunk in np.split(streams, 5)])
                g = int(path.stem.split('_')[1])
                np.save(folder/f'confirmation_{g}.npy',scores)
                margin = 1.96*scores.std(axis=0,ddof=1)/np.sqrt(len(scores))
                avg = scores.mean(0)
                for k,v in enumerate(avg):
                    w.writerow([seed,g,k+1,v,v-margin[k],v+margin[k]])
                f.flush()


if __name__ == "__main__":
    confirm(Path(os.environ['NBACK_ANALYSIS_ROOT']))
