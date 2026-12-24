"""Independent verification of delay seven and the output sweep."""
import csv,sys
from pathlib import Path
import numpy as np
import numba as nb
from players.nback.analysis.sparse_analysis import load,replay,accuracy,fitness
nb.set_num_threads(3)
root=Path(sys.argv[1])
data=np.random.default_rng(386921).integers(2,size=(64,256))
with (root/'check.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['file','depth','ones7','sd7','margin7']+[f'd{i}' for i in range(1,9)])
    for path in sorted(root.glob('*.npz')):
        if not (path.stem.startswith('42_') or 'recurrent' in path.stem or 'output' in path.stem or 'default' in path.stem):
            continue
        g,k=load(path)
        y,x=replay(g,k,data)
        a=np.mean([accuracy(u,v) for u,v in zip(y,data)],axis=0)
        z=x[:,7:].astype(np.float32)@g.output[6,:-1].astype(np.float32)+127*int(g.output[6,-1])
        assert np.array_equal(z>0,y[:,7:,6])
        w.writerow([path.stem,fitness(a).mastered,y[:,7:,6].mean(),z.std(),z.mean(),*a[:8]])

