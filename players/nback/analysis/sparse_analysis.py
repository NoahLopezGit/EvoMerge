"""Replay sparse leaders and measure topology and memory independently of training."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import numba as nb
from games.nback.depth import accuracy, fitness
from players.nback.drivers.sparse import Genome, _simulate, dense_hidden
from players.nback.drivers.int8_driver import quant, Int8Driver, LUT


@nb.njit(parallel=True,cache=True)
def replay(net,k,data):
    y=np.empty((len(data),data.shape[1],len(net.output)),np.bool_)
    states=np.empty((len(data),data.shape[1],len(net.rates)),np.int8)
    for i in nb.prange(len(data)):
        x=np.empty(len(net.rates),np.int8)
        tmp=np.empty_like(x)
        hits=np.empty(len(net.output),np.int32)
        trace=np.empty((data.shape[1],k,len(x)),np.int8)
        _simulate(net,k,data[i],x,tmp,hits,y[i],trace)
        states[i]=trace[:,-1,:]
    return y,states


def load(path):
    with np.load(path) as m:
        return Genome(*(m[k] for k in Genome._fields)),int(m['steps'])


def probe(state,data):
    x=state[:,32:].reshape(-1,state.shape[-1]).astype(float)/127
    x=np.column_stack((x,np.ones(len(x))))
    y=np.stack([data[:,32-j:256-j] for j in range(1,33)],axis=-1).reshape(-1,32)
    cut=32*224
    ridge=.001*np.eye(x.shape[1])
    ridge[-1,-1]=0
    weights=np.linalg.solve(x[:cut].T@x[:cut]+ridge,x[:cut].T@(2*y[:cut]-1))
    return ((x[cut:]@weights>0)==y[cut:]).mean(0)


def analyze(p):
    cfg=json.loads((p/'config.json').read_text())
    net,k=load(p/f"leader_{cfg['generations']:05d}.npz")
    data=np.random.default_rng(425619).integers(2,size=(96,256))
    y,state=replay(net,k,data)
    ref=np.empty_like(y[0])
    quant(dense_hidden(net),net.output,net.rates,k,data[0],ref,Int8Driver(hidden=len(net.rates)).mult,LUT)
    np.testing.assert_array_equal(y[0],ref)
    scores=np.array([accuracy(a,b) for a,b in zip(y[32:],data[32:])])
    mean=scores.mean(0)
    fitted=probe(state,data)
    np.savetxt(p/'delays.csv',np.column_stack((np.arange(1,33),mean,
        1.96*scores.std(0,ddof=1)/8,fitted)),delimiter=',',header='delay,accuracy,half95,probe',comments='')
    receivers=np.repeat(np.arange(len(net.counts)),net.counts)
    sources=net.sources[net.sources>=0]
    assert len(receivers)==len(sources)
    outgoing=np.bincount(sources,minlength=len(net.counts))
    edges=set(zip(sources,receivers))
    reciprocal=sum(i!=j and (j,i) in edges for i,j in edges)//2
    z=state[32:,32:].reshape(-1,len(net.rates)).astype(float)
    z-=z.mean(0)
    syms=np.stack([data[32:,32-j:256-j] for j in range(33)],axis=-1).reshape(-1,33).astype(float)
    syms-=syms.mean(0)
    corr=(z.T@syms)/np.maximum(1.e-10,np.outer(np.linalg.norm(z,axis=0),np.linalg.norm(syms,axis=0)))
    pref=np.abs(corr).argmax(1)
    np.savetxt(p/'neurons.csv',np.column_stack((np.arange(len(outgoing)),net.counts,outgoing,
        net.rates,pref,corr[np.arange(len(pref)),pref],(np.abs(state[32:,32:])>=121).mean((0,1)))),
        delimiter=',',header='neuron,incoming,outgoing,rate,preferred_delay,r,saturation',comments='')
    with (p/'scores.csv').open() as f:
        rows=list(csv.DictReader(f))
    def col(key):
        return np.array([float(row[key]) for row in rows]).reshape(-1,cfg['population'])
    newborn=col('pid')[1:]>=cfg['population']+np.arange(len(col('pid'))-1)[:,None]*(cfg['population']-cfg['parents'])
    selected=newborn.copy()
    selected[:,cfg['parents']:]=False
    ops=sum(col(key)[1:] for key in ('add','remove','rewire'))
    return [p.name,k,fitness(mean).mastered,*mean[:3],fitness(fitted).mastered,
            net.counts.mean(),net.counts.min(),net.counts.max(),sum(net.counts!=cfg['initial']),
            sum(sources==receivers),reciprocal,outgoing.max(),(len(net.rates)*fitness(mean).mastered)/net.counts.sum(),
            np.mean(np.diff(col('seconds')[:,0])[1:]),ops[newborn].mean(),ops[selected].mean() if selected.any() else 0,
            selected.sum()/newborn.sum()]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    with (args.root/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('run ticks depth d1 d2 d3 probe fanin min max altered_count self_edges reciprocal_pairs max_outgoing depth_per_1024_edges seconds_per_gen structural_events selected_structural_events newborn_selection'.split())
        for p in sorted(args.root.glob('*/config.json')):
            cfg=json.loads(p.read_text())
            if (p.parent/f"leader_{cfg['generations']:05d}.npz").exists():
                result=analyze(p.parent)
                w.writerow(result)
                f.flush()
                print(result[0],np.round(result[1:12],3),flush=True)
