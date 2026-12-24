"""Cross-check final leaders with the same Numba kernel used for training."""
from concurrent.futures import ThreadPoolExecutor
from players.nback.drivers.depth import DepthDriver
from players.nback.analysis.checkpoint import final_leader
from games.nback.depth import accuracy
import numpy as np
import os
from pathlib import Path

root=Path(os.environ["NBACK_ANALYSIS_ROOT"])
streams=np.random.default_rng(20261214).integers(2,size=(1000,256))
with ThreadPoolExecutor(6) as pool:
    driver=DepthDriver(executor=pool)
    for seed in [41,42,43]:
        path=final_leader(root/str(seed))
        with np.load(path) as m:
            h,o,r,steps=m['hidden'],m['output'],m['rates'],int(m['steps'])
        def test(x):
            y=np.empty((len(x),len(o)),dtype=bool)
            driver.kernel(h,o,r,steps,x,y)
            return accuracy(y,x)
        a=np.stack(list(pool.map(test,streams)))
        np.save(path.parent/'compiled_test.npy',a)
        print(seed,a.mean(0)[:11],flush=True)
