"""Compare selected networks with their unselected founder on independent streams."""
import argparse
import csv
from pathlib import Path
import numpy as np
from games.nback.depth import accuracy, fitness
from players.nback.drivers.int8_driver import Int8Driver, LUT, quant
from players.nback.analysis.checkpoint import final_leader
from players.nback.analysis.validate_depth import replay
from players.nback.analysis.probe_depth import features


def states(m, streams):
    h, o, r, k = m['hidden'], m['output'], m['rates'], int(m['steps'])
    if h.dtype != np.int8:
        return features(m, streams)[0], replay(m, streams)
    mult = Int8Driver(hidden=len(r)).mult
    x = np.empty((*streams.shape, len(r)), np.int8)
    answers = np.empty((*streams.shape, len(o)), bool)
    for i, stream in enumerate(streams):
        quant(h, o, r, k, stream, answers[i], mult, LUT, x[i])
    values = x[:,32:].reshape(-1,len(r)).astype(float)/127
    y = np.column_stack([values, np.ones(len(values))])
    return y, np.array([accuracy(a,s) for a,s in zip(answers,streams)])


def target(streams):
    return np.stack([streams[:,32-i:256-i] for i in range(1,33)],axis=-1).reshape(-1,32)


def analyze(path):
    train = np.random.default_rng(294872).integers(2,size=(64,256))
    test = np.random.default_rng(927461).integers(2,size=(128,256))
    summary, detail = [], []
    for name,file in [('founder',path/'founder.npz'),('final',final_leader(path))]:
        with np.load(file) as m:
            x,_ = states(m,train)
            z,scores = states(m,test)
            ridge = np.eye(x.shape[1])*.001
            ridge[-1,-1] = 0
            weights = np.linalg.solve(x.T@x+ridge,x.T@(2.*target(train)-1))
            probe = ((z@weights>0)==target(test)).mean(0)
            evolved = scores.mean(0)
            v = z[:,:-1]
            sat = (abs(v)>=.95)
            frozen = (v.max(0)==v.min(0))
            rates = m['rates'].astype(float)
            if m['hidden'].dtype==np.int8:
                rates /= 127
            # Measure the effect of running the same quantized parameters in float64.
            if name=='final' and m['hidden'].dtype==np.int8:
                alternate = dict(hidden=m['hidden']*float(m['weight_unit']),
                                 output=m['output']*float(m['weight_unit']), rates=rates,steps=m['steps'])
                alt = replay(alternate,test).mean(0)
            else:
                alt = evolved
            summary.append([path.name,name,fitness(evolved).mastered,fitness(probe).mastered,
                            *evolved[:5],evolved[:8].mean(),sat.mean(),sum(sat.mean(0)>=.8),
                            sum(frozen),sum(rates==0),rates.mean(),fitness(alt).mastered])
            for i in range(32):
                detail.append([path.name,name,i+1,evolved[i],1.96*scores[:,i].std(ddof=1)/np.sqrt(len(test)),probe[i],alt[i]])
    print(path.name,summary[0][3],np.round(summary[1][2:],4),flush=True)
    for filename,header,rows in [
        ('summary','run stage depth probe d1 d2 d3 d4 d5 mean8 saturated high constant zero_rate mean_rate continuous_depth',summary),
        ('delays','run stage delay evolved half95 probe continuous',detail)]:
        with (path/(filename+'.csv')).open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(header.split())
            w.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    for file in sorted(args.root.glob('*/progress.csv')):
        if not (file.parent/'delays.csv').exists():
            analyze(file.parent)
