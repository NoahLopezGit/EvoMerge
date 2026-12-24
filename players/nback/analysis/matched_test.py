"""One held-out suite for matched runs and historic overnight final leaders."""
from players.nback.runs.matched import *
from players.nback.drivers.ternary import Genome as TG, _simulate
from players.nback.analysis.sparse_analysis import load,replay
from players.nback.drivers.int8_driver import Int8Driver,quant,LUT

from players.nback.drivers.depth import simulate
from games.nback.depth import accuracy,fitness
import sys

nb.set_num_threads(5)
data=np.random.default_rng(91022613).integers(2,size=(160,256))
target=np.stack([data[:,32-i:256-i] for i in range(1,33)],-1).reshape(-1,32)
float_sim=nb.njit(cache=True,fastmath={'contract','reassoc'})(simulate)

@nb.njit(parallel=True,cache=True)
def dense(h,o,r,k,d,mult,lut):
    y=np.empty((len(d),256,32),np.bool_)
    x=np.empty((len(d),256,len(r)),np.int8)
    for i in nb.prange(len(d)):
        quant(h,o,r,k,d[i],y[i],mult,lut,x[i])
    return y,x

@nb.njit(parallel=True,cache=True)
def tern(g,k,strict,limit,d):
    y=np.empty((len(d),256,32),np.bool_)
    x=np.empty((len(d),256,1152 if len(g.bias)==1152 else 128),np.int8)
    for i in nb.prange(len(d)):
        trace=np.empty((256,k,len(g.bias)),np.int8)
        _simulate(g,k,d[i],strict,4,4,limit,np.empty((3,len(g.bias)),np.int8),
                  np.empty(32,np.int32),y[i],trace)
        x[i]=trace[:,-1]
    return y,x

@nb.njit(cache=True,fastmath={'contract','reassoc'})
def record(hidden, output, rates, steps, stream, answers,trace):
    state = np.zeros(hidden.shape[1])
    state[-1] = 1.
    scratch = np.empty(len(rates))
    for t, symbol in enumerate(stream):
        state[symbol] = 1.
        for tick in range(steps):
            state[2] = tick == 0
            for i in range(len(rates)):
                value = 0.
                for j in range(len(state)):
                    value += hidden[i, j] * state[j]
                scratch[i] = np.tanh(value)
            for i in range(len(rates)):
                state[3+i] = (1-rates[i])*state[3+i] + rates[i]*scratch[i]
        state[symbol] = 0.
        for d in range(output.shape[0]):
            value = 0.
            for j in range(output.shape[1]):
                value += output[d, j]*state[3+j]
            answers[t, d] = value > 0
        trace[t]=state[3:]

def test(path,name,k,seed):
    with np.load(path) as f:
        g=dict(f)
    if k is None:k=int(g['steps'])
    n=g['output'].shape[1]-1
    if name.startswith('float'):
        g['steps']=k
        x=np.empty((len(data),256,n+1))
        y=np.empty((len(data),256,32),bool)
        for i,s in enumerate(data):float_sim(g['hidden'],g['output'],g['rates'],k,s,y[i])
        check=np.empty_like(y)
        for i,s in enumerate(data):record(g['hidden'],g['output'],g['rates'],k,s,check[i],x[i])
        np.testing.assert_array_equal(check,y)
        x=x[:,32:].reshape(-1,n+1)
    else:
        if 'threshold' in g:
            y,z=tern(TG(*(g[t] for t in TG._fields)),k,'strict' in name,7 if name=='short' else 31,data)
            scale=1
        elif 'sources' in g:
            from players.nback.drivers.sparse import Genome
            y,z=replay(Genome(*(g[t] for t in Genome._fields)),k,data)
            scale=127
        elif n==1024:
            from players.nback.analysis.probe1024 import play
            y,trace=play((g['hidden'],g['output'],g['rates']),data)
            z=trace[:,:,-1].astype(np.int16)-128
            del trace
            scale=127
        else:
            y,z=dense(g['hidden'],g['output'],g['rates'],k,data,Int8Driver(hidden=n).mult,LUT)
            scale=127
        x=z[:,32:].reshape(-1,n).astype(float)/scale
        x=np.column_stack((x,np.ones(len(x))))
    cut=32*224
    reg=.001*np.eye(n+1)
    reg[-1,-1]=0
    w=np.linalg.solve(x[:cut].T@x[:cut]+reg,x[:cut].T@(2*target[:cut]-1))
    probe=((x[cut:]@w>0)==target[cut:]).mean(0)
    scores=np.array([accuracy(a,b) for a,b in zip(y[32:],data[32:])])
    mean=scores.mean(0)
    se=1.96*scores.std(0,ddof=1)/np.sqrt(len(scores))
    return [name,n,k,seed,fitness(mean).mastered,fitness(probe).mastered,mean[:3].mean(),mean[:8].mean(),*mean,*probe,*se]

def jobs(history):
    if history:
        for folder,name in [('depth32_cross50','float128'),('depth32_h256_fixed4','float256'),
            ('depth32_h1024_vnni_fixed4','int8'),('sparse_h1152_k16','sparse'),
            ('sparse_h1152_k16_budget2x','double'),('ternary_strict_h1152_k16','strict')]:
            for s in [41,42,43]:
                p=root.parent/(folder+'_8h')/'results'/('strict_'+str(s) if name=='strict' else str(s))
                yield sorted(p.glob('leader_*.npz'))[-1],name,None,s
    else:
        for s in seeds:
            for k in ticks:
                for a in arms:
                    p=root/f'{a}-{k}-{s}'
                    assert (p/'done').exists(),p
                    yield p/'200.npz',a,k,s

if __name__=='__main__':
    history='history' in sys.argv
    update='updates' in sys.argv
    with (root/('updates.csv' if update else 'historical.csv' if history else 'comparison.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('arm hidden ticks seed depth probe first3 first8'.split()+[f'{a}{i}' for a in ['d','probe','half95'] for i in range(1,33)])
        for j in jobs(history):
            if update:
                if j[2]!=4:continue
                j=(j[0].with_name('50.npz'),*j[1:])
            row=test(*j)
            w.writerow(row)
            f.flush()
            print(*row[:6],flush=True)


