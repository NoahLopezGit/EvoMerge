"""Summarize the matched mutation arms on identical unseen streams."""
import csv
import numpy as np
from players.nback.runs.rates1024 import ROOT, ARMS
from players.nback.analysis.probe1024 import model_at,final_leader,play
from games.nback.depth import accuracy,fitness

def analyze(path):
    checkpoint=final_leader(path)
    output=path/'holdout.csv'
    if not output.exists():
        streams=np.random.default_rng(553291).integers(2,size=(128,256))
        answers,trace=play(model_at(checkpoint),streams)
        del trace
        scores=np.stack([accuracy(a,x) for a,x in zip(answers,streams)])
        np.savetxt(output,scores,delimiter=',',header=','.join(f'd{i+1}' for i in range(32)),comments='')
    scores=np.loadtxt(output,delimiter=',',skiprows=1)
    m=scores.mean(0)
    rows=list(csv.DictReader((path/'scores.csv').read_text().splitlines()))
    def col(k):
        return np.array([float(r[k]) for r in rows]).reshape(160,32)
    ids=col('pid')
    new=ids[1:]>=32+26*np.arange(159)[:,None]
    assert np.all(new.sum(1)==26)
    b,o=col('budget'),col('output_budget')
    changes=col('body_edits')+col('out_edits')
    depth=col('depth')
    frontier=col('second_edits')[1:]>0
    last=slice(-40,None)
    parent=new.copy()
    parent[:,6:]=False
    parents=(last,slice(0,6))
    first=np.flatnonzero(depth[:,0]>=1)
    g=np.column_stack([np.arange(1,161),np.median((b-o)[:,:6],1),np.median(o[:,:6],1),
        depth.mean(1),depth[:,0],np.r_[0,(new&frontier).sum(1)],np.r_[0,(new&frontier&parent).sum(1)]])
    np.savetxt(path/'curve.csv',g,delimiter=',',header='generation,body_budget,output_budget,mean_depth,best_depth,edits2,selected2',comments='')
    result=[path.name,int(first[0]+1) if len(first) else 0,int(depth.max()),fitness(m).mastered,
            *m[:3],depth[last].mean(),np.median((b-o)[parents]),np.median(o[parents]),
            np.mean(changes[last][new[last]]),int((new&frontier).sum()),int((parent&frontier).sum()),
            int((parent&frontier&(depth[1:]>0)).sum()),np.mean(depth[last][new[last]]>=1)]
    print(path.name,np.round(result[1:],3),flush=True)
    return result

if __name__=='__main__':
    with (ROOT/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('run first_pass peak depth d1 d2 d3 last40_mean_depth body_budget output_budget edits_per_birth edits2 selected2 selected2_pass1 last40_new_pass1'.split())
        for seed in (41,42,43):
            ref=None
            for arm in ('D','A','C','B','original'):
                path=ROOT/f'{arm}_{seed}'
                if not (path/'leader_00160.npz').exists():
                    continue
                model=model_at(path/'leader_00001.npz')
                if ref is not None:
                    for x,y in zip(ref,model):
                        np.testing.assert_array_equal(x,y)
                ref=model
                if arm=='B':
                    prior=ROOT.parent/'adaptive1024_pilot'/f'adaptive_{seed}'
                    for x,y in zip(model_at(final_leader(prior)),model_at(final_leader(path))):
                        np.testing.assert_array_equal(x,y)
                w.writerow(analyze(path))
                f.flush()
