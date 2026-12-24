"""Isolate rounding in the INT8 dynamics on the same held-out streams."""
import csv
import sys
from pathlib import Path
import numpy as np
from games.nback.depth import accuracy, fitness
from players.nback.analysis.checkpoint import final_leader
from players.nback.drivers.int8_driver import LUT, Int8Driver


def replay(m, data, lookup, round_state, clamp=None):
    h = m['hidden'].astype(float)
    o = m['output'].astype(float)
    r = m['rates']/127
    mult = Int8Driver(hidden=len(r)).mult
    x = np.zeros((len(data), h.shape[1]))
    x[:,-1] = 127
    state = x[:,3:-1]
    predictions = np.empty((*data.shape,len(o)),bool)
    low = np.full_like(state,127)
    high = -low
    for t,b in enumerate(data.T):
        x[:,0] = (1-b)*127
        x[:,1] = b*127
        for j in range(int(m['steps'])):
            x[:,2] = 127*(j==0)
            total = x@h.T
            if lookup:
                idx = np.floor(total*mult/2**24+.5).clip(-1024,1024).astype(int)
                candidate = LUT[idx+1024].astype(float)
            else:
                candidate = 127*np.tanh(total*float(m['weight_unit'])/127)
            state[:] += r*(candidate-state)
            if round_state:
                np.rint(state,out=state)
            if t>=32:
                if clamp is not None:
                    ids, value = clamp
                    state[:,ids] = value
                np.minimum(low,state,out=low)
                np.maximum(high,state,out=high)
        predictions[:,t] = x[:,3:]@o.T>0
    scores = np.mean([accuracy(a,s) for a,s in zip(predictions,data)],axis=0)
    static = (np.maximum(low,-high)>=.95*127)
    return scores, static.sum(), np.flatnonzero(static.all(0)), low, high


if __name__=='__main__':
    root = Path(sys.argv[1])
    data = np.random.default_rng(927461).integers(2,size=(128,256))
    for path in sorted([*root.glob('VnniDriver*/delays.csv'), *root.glob('Int8*/delays.csv'), *root.glob('Pooled128*/delays.csv')]):
        if (path.parent/'precision.csv').exists():
            continue
        with np.load(final_leader(path.parent)) as m, path.open() as f:
            rows = [row for row in csv.DictReader(f) if row['stage']=='final']
            results = []
            for lookup, rounded in [(True,True),(True,False),(False,True),(False,False)]:
                y, pairs, units, low, high = replay(m,data,lookup,rounded)
                if lookup==rounded:
                    key = 'evolved' if lookup else 'continuous'
                    np.testing.assert_allclose(y,[float(row[key]) for row in rows])
                results.append([lookup,rounded,fitness(y).mastered,pairs,len(units),*y])
            y, _, ids, low, high = replay(m,data,True,True)
            if len(ids):
                signed = np.where(low[:,ids]>0,127,-127)
                print(ids,(signed>0).sum(0),flush=True)
                with (path.parent/'clamp.csv').open('w',newline='') as out:
                    w = csv.writer(out)
                    w.writerow(['ids','positive_streams','mode','depth','d1','d2','d3'])
                    for mode, value in [('original',None), ('sign',signed), ('silence',0)]:
                        score = y if value is None else replay(m,data,True,True,(ids,value))[0]
                        w.writerow([ids.tolist(),(signed>0).sum(0).tolist(),mode,fitness(score).mastered,*score[:3]])
            print(path.parent.name,[(r[2],int(r[3]),int(r[4]),round(float(r[5]),4)) for r in results], flush=True)
            with (path.parent/'precision.csv').open('w',newline='') as g:
                w = csv.writer(g)
                w.writerow(['lookup','round_state','depth','static_pairs','static_units',*[f'd{i+1}' for i in range(32)]])
                w.writerows(results)

