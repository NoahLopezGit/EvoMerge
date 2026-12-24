"""Measure hidden history, static extremes, generalization and mutation robustness."""
from concurrent.futures import ThreadPoolExecutor
import csv
import numpy as np
from players.nback.runs.overnight1024 import ROOT
from players.nback.drivers.int8_blocks import simulate
from players.nback.drivers.int8_driver import LUT, Int8Driver, quant
from players.nback.analysis.int8_analysis import target
from players.nback.analysis.checkpoint import final_leader
from games.nback.depth import accuracy,fitness


def play(model, data):
    h,o,r=model
    n=len(r)
    d=Int8Driver(hidden=n)
    a=np.empty((*data.shape,32),bool)
    trace=np.empty((*data.shape,4,n),np.uint8)
    def one(i):
        simulate(h,o,r,4,data[i],a[i],d.mult,LUT,np.empty(32,np.int32),
                 np.empty(n,np.uint8),np.empty((4,n),np.int32),np.empty(32,np.int32),
                 np.empty(n,np.int32),np.empty((n//32+1,32*n),np.int8),trace[i])
    one(0)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one,range(1,len(data))))
    check=np.empty((256,n),np.int8)
    y=np.empty_like(a[0])
    quant(h,o,r,4,data[0],y,d.mult,LUT,check)
    np.testing.assert_array_equal(y,a[0])
    np.testing.assert_array_equal(check,trace[0,:,-1].astype(int)-128)
    return a,trace


def model_at(p):
    with np.load(p) as m:
        return m['hidden'],m['output'],m['rates']


if __name__=='__main__':
    train=np.random.default_rng(294872).integers(2,size=(64,256))
    test=np.random.default_rng(927461).integers(2,size=(128,256))
    with (ROOT/'readout.csv').open('w',newline='') as f,(ROOT/'neurons.csv').open('w',newline='') as g:
        writer=csv.writer(f)
        writer.writerow('seed stage delay evolved half95 fitted fraction_B fitted_int8'.split())
        units=csv.writer(g)
        units.writerow('seed stage neuron rate saturation static_streams min max'.split())
        for stage in ('final','founder'):
            for s in (41,42,43):
                p=ROOT/str(s)
                if stage=='final':
                    model=model_at(final_leader(p))
                else:
                    net=np.random.SeedSequence(s).spawn(2)[0]
                    d=Int8Driver(hidden=1024,steps=4,seed=int(net.generate_state(1)[0]))
                    d.on_birth(0,None)
                    model=(*d._matrices[0],d.update_rates[0])
                a,v=play(model,np.concatenate([train,test]))
                a=a[64:]
                z=v[:,32:,-1,:].reshape(-1,1024).astype(float)
                z=np.column_stack([(z-128)/127,np.ones(len(z))])
                x,z=np.split(z,[64*224])
                ridge=np.eye(1025)*.001
                ridge[-1,-1]=0
                weights=np.linalg.solve(x.T@x+ridge,x.T@(2.*target(train)-1))
                probe=((z@weights>0)==target(test)).mean(0)
                integer=np.rint(weights*127/abs(weights).max(0)).astype(np.int8)
                fitted_int8=((z@integer.astype(float)>0)==target(test)).mean(0)
                if stage=='final':
                    # Check replacing only the second output in the native integer engine.
                    altered=model[1].copy()
                    altered[1]=integer[:,1]
                    np.save(p/'diagnostic_output2.npy',integer[:,1])
                    check,_trace=play((model[0],altered,model[2]),test)
                    np.testing.assert_array_equal(a[:,:,0],check[:,:,0])
                    np.testing.assert_array_equal(a[:,:,2:],check[:,:,2:])
                    print(s,'integer output 2',np.mean(check[:,2:,1]==test[:,:-2]),flush=True)
                    del _trace
                scores=np.array([accuracy(y,b) for y,b in zip(a,test)])
                m=scores.mean(0)
                for i in range(32):
                    writer.writerow([s,stage,i+1,m[i],1.96*scores[:,i].std(ddof=1)/np.sqrt(len(test)),probe[i],a[:,i+1:,i].mean(),fitted_int8[i]])
                w=v[64:,32:]
                lo,hi=w.min((1,2)),w.max((1,2))
                sat=((w<=7)|(w>=249)).mean((0,1,2))
                frozen=((lo>=249)|(hi<=7)).sum(0)
                for j in range(1024):
                    units.writerow([s,stage,j,model[2][j],sat[j],frozen[j],lo[:,j].min(),hi[:,j].max()])
                print(s,stage,fitness(m),fitness(probe),m[:5].round(4),probe[:10].round(3),'sat',sat.mean(),'static',sum(frozen==128),'zero',sum(model[2]==0),flush=True)
                f.flush()
                g.flush()
                del w,v
