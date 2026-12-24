"""Summarize matched adaptive and fixed runs, including a held-out memory probe."""
import csv
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from players.nback.analysis.probe1024 import play, model_at, target, final_leader
from games.nback.depth import accuracy, fitness


def analyze(p):
    rows=list(csv.DictReader((p/'scores.csv').read_text().splitlines()))
    def col(key):
        return np.array([float(r[key]) for r in rows]).reshape(-1,32)
    ids=col('pid')
    g=len(ids)
    assert g==int(final_leader(p).stem.split('_')[1])
    new=ids[1:] >= (32+26*np.arange(g-1))[:,None]
    assert (new.sum(1)==26).all()
    b=col('budget')
    edits=col('mutations')[1:][new].reshape(-1,26)
    depth=col('mastered')
    first=np.flatnonzero(depth[:,0]>0)
    curve=np.column_stack([np.arange(1,g+1),np.median(b[:,:6],1),np.quantile(b,.1,axis=1),
                         np.quantile(b,.9,axis=1),b[:,0],depth[:,0],depth.mean(1),
                         np.r_[0,edits.mean(1)],np.r_[0,(edits==0).mean(1)]])
    np.savetxt(p/'trajectory.csv',curve,delimiter=',',comments='',
               header='generation,parent_median,p10,p90,leader,depth,mean_depth,new_edits,zero_edit_fraction')
    train=np.random.default_rng(241991).integers(2,size=(64,256))
    test=np.random.default_rng(553291).integers(2,size=(128,256))
    a,v=play(model_at(final_leader(p)),np.vstack([train,test]))
    scores=np.array([accuracy(y,x) for y,x in zip(a[64:],test)])
    m=scores.mean(0)
    z=v[:,32:,-1,:].reshape(-1,1024).astype(float)
    x,z=np.split(np.column_stack([(z-128)/127,np.ones(len(z))]),[64*224])
    ridge=np.eye(1025)*.001
    ridge[-1,-1]=0
    weights=np.linalg.solve(x.T@x+ridge,x.T@(2.*target(train)-1))
    fitted=((z@weights>0)==target(test)).mean(0)
    np.savetxt(p/'heldout.csv',np.column_stack([np.arange(1,33),m,
        1.96*scores.std(0,ddof=1)/np.sqrt(len(test)),fitted]),delimiter=',',comments='',
        header='delay,accuracy,half95,linear_probe')
    summary=[p.name,first[0]+1 if len(first) else 0,int(depth.max()),fitness(m).mastered,
             m[0],m[1],fitness(fitted).mastered,b[-1,0],np.median(b[-1,:6]),
             np.median(b[-40:,:6]),edits[-40:].mean(),(edits[-40:]==0).mean(),
             depth[-40:].mean(),new[-40:,:6].mean(),np.mean(b[-40:,:6]==1)]
    print(p.name,np.round(summary[1:],4),flush=True)
    return summary


def main(root):
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    with (root/'results.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('run first1 maxdepth depth d1 d2 fitted champion_budget parents_final parents_last40 edits_last40 zero_last40 pop_depth_last40 parent_turnover_last40 at_floor_last40'.split())
        for seed,c in zip((41,42,43),('#006397','#b55312','#16846f')):
            paths=[root/f'{arm}_{seed}' for arm in ('adaptive','fixed')]
            with np.load(paths[0]/'leader_00001.npz') as a, np.load(paths[1]/'leader_00001.npz') as b:
                for k in a.files:
                    np.testing.assert_array_equal(a[k],b[k])
            for i,p in enumerate(paths):
                if not final_leader(p).exists():
                    raise ValueError(f'Incomplete trial: {p}')
                w.writerow(analyze(p))
                f.flush()
                v=np.loadtxt(p/'trajectory.csv',delimiter=',',skiprows=1)
                if i==0:
                    axes[0].plot(v[:,0],v[:,1],color=c,label=str(seed))
                axes[1].plot(v[9:,0],np.convolve(v[:,6],np.ones(10)/10,'valid'),color=c,ls='--' if i else '-')
    axes[0].axhline(20,ls='--',color='gray')
    axes[0].set(title='Median expected mutations among parents',yscale='log',ylabel='Expected mutations',xlabel='Generation')
    axes[0].legend(frameon=False,ncol=3)
    axes[1].set(title='Mean population depth · rolling 10 generations',ylabel='Consecutive delays passed',xlabel='Generation')
    for ax in axes:
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('1,024 neurons   /   solid = adaptive, dashed = fixed at 20',weight='bold')
    fig.savefig(root/'comparison.png',dpi=160)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
