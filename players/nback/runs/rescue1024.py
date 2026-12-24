"""Output-only evolutionary rescue. Reuse exact integer states across treatments."""
import csv
import numpy as np
from players.nback.analysis.probe1024 import play,model_at,final_leader,ROOT as OVERNIGHT
from players.nback.runs.rates1024 import ROOT

G=400
def states(m,data):
    result=[]
    for batch in np.array_split(data,4):
        preds,v=play(m,batch)
        x=np.empty((len(batch),254,1025),np.int16)
        x[:,:,:-1]=v[:,2:,-1,:].astype(np.int16)-128
        x[:,:,-1]=127
        assert np.array_equal((x.astype(np.float32)@m[1][1].astype(np.float32)>0),preds[:,2:,1])
        result.append(x)
        del v
    return np.concatenate(result).astype(np.float32)


def search(seed,initial,scheme,n,train,y,test,truth,w):
    rng=np.random.default_rng(91040+seed)
    # Only the second output varies. Preserve parents, cycle parent assignment
    # and break ties by age. All other output scores are identical.
    population=np.broadcast_to(initial,(32,1025)).astype(np.float32).copy()
    for g in range(G+1):
        if g:
            child=population[6:]
            child[:]=population[np.arange(26)%6]
            mask=rng.random(child.shape)<n/1025
            child[mask]=np.clip(child[mask]+np.rint(rng.normal(0,19.2,mask.sum())),-127,127)
            logits=train[g-1]@population.T
            score=((logits>0)==y[g-1,:,None]).sum(axis=0)
            ranking=np.argsort(-score,kind='stable')
            population=population[ranking]
        if g in (0,40,80,160,240,400):
            logits=test@population[0]
            a=((logits>0)==truth).mean(1)
            w.writerow([seed,scheme,n,g,a.mean(),1.96*a.std(ddof=1)/np.sqrt(len(a)),
                        np.mean(logits>0),np.sum(population[0]!=initial)])
    print(seed,scheme,round(a.mean(),4),flush=True)
    return population[0].astype(np.int8)


def main():
    train=np.random.default_rng(682140).integers(2,size=(G,256))
    test=np.random.default_rng(591210).integers(2,size=(128,256))
    with (ROOT/'rescue.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('seed scheme expected_edits generation d2 half95 fraction_B changes_from_start'.split())
        for seed in (41,42,43):
            m=model_at(final_leader(OVERNIGHT/str(seed)))
            x=states(m,train)
            z=states(m,test)
            for name,n in [('global2',2*1025/1086496),('global20',20*1025/1086496),
                           ('split10',10/32),('original',1.025),('target5',5)]:
                row=search(seed,m[1][1],name,n,x,train[:,:-2],z,test[:,:-2],w)
                np.save(ROOT/f'row2_{seed}_{name}.npy',row)
                f.flush()
            del x,z


if __name__=='__main__':
    main()
