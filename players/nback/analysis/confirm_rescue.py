"""Original population size and crossover rules, descendants of the saved leader.
With only row 2 changing, ranking by correct count at delay 2 is equivalent to
lexicographic game fitness. All other delays are identical across each population.
"""
import csv
import numpy as np
from players.nback.runs.rescue1024 import ROOT, OVERNIGHT, model_at, final_leader, states, play
from games.nback.depth import accuracy


def evolve(initial,train,y,seed,rate):
    rng=np.random.default_rng(seed)
    mating=np.random.default_rng(seed+500)
    parents=initial[None].repeat(40,0).astype(np.float32)
    order=np.arange(40)
    i=np.arange(160)%40
    for g,(x,t) in enumerate(zip(train,y),1):
        # Sample two-parent crossover, then inherit the whole output row from one.
        crossover=mating.random(160)<.5
        mate=(i+mating.integers(1,40,160))%40
        src=np.where(crossover & (mating.random(160)<.5),mate,i)
        children=parents[order[src]]
        count=rng.binomial(children.size,rate)
        ids=rng.choice(children.size,count,replace=False)
        flat=children.reshape(-1)
        flat[ids]=np.clip(flat[ids]+np.rint(rng.normal(0,19.2,count)),-127,127)
        population=np.vstack([parents,children])
        # Integer-valued inputs and weights bound absolute sums below 2**24.
        correct=((x@population.T>0)==t[:,None]).sum(axis=0)
        ranked=np.argsort(-correct,kind='stable')
        parents=population[np.sort(ranked[:40])]
        order=ranked[:40].argsort().argsort()
        if g in (40,160,400,600):
            yield g,population[ranked[0]].astype(np.int8)


if __name__=='__main__':
    data=np.random.default_rng(862491).integers(2,size=(600,256))
    hold=np.random.default_rng(418730).integers(2,size=(192,256))
    with (ROOT/'confirm.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('seed rate generation d1 d2 half95'.split())
        for s in (41,42,43):
            m=model_at(final_leader(OVERNIGHT/str(s)))
            x=states(m,data)
            y,z=play(m,hold)
            test=np.empty((len(hold),254,1025),np.float32)
            test[:,:,:-1]=z[:,2:,-1].astype(float)-128
            test[:,:,-1]=127
            del z
            d1=(y[:,1:,0]==hold[:,:-1]).mean()
            for rate in (.001,20/1086496):
                for g,row in [(0,m[1][1]),*evolve(m[1][1],x,data[:,:-2],s,rate)]:
                    output=test@row.astype(np.float32)>0
                    a=(output==hold[:,:-2]).mean(1)
                    w.writerow([s,rate,g,d1,a.mean(),1.96*a.std(ddof=1)/np.sqrt(len(a))])
                    if g==600:
                        np.save(ROOT/f'confirmation_{s}_{rate}.npy',row)
                        print(s,rate,d1,a.mean(),flush=True)
                        if rate==.001:
                            new=m[1].copy()
                            new[1]=row
                            pred,trace=play((m[0],new,m[2]),hold[:16])
                            np.testing.assert_array_equal(pred[:,2:,1],output[:16])
                            np.testing.assert_array_equal(pred[:,:,0],y[:16,:,0])
                            np.testing.assert_array_equal(pred[:,:,2:],y[:16,:,2:])
                            del trace
                    f.flush()
            del x,test
