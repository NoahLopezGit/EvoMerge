"""Audit hidden-state saturation in the three 128-unit overnight champions."""
from pathlib import Path
import csv
import numpy as np
from players.nback.analysis.checkpoint import final_leader
from players.nback.analysis.validate_depth import replay

root=Path('data/nback/depth32_cross50_8h/results')
out=root/'saturation'
out.mkdir(exist_ok=True)
def save(name,header,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)

units, periods, tests, runs = [], [], [], []
rng=np.random.default_rng(401223)
streams=rng.integers(2,size=(64,256))
test=rng.integers(2,size=(128,256))
for seed in (41,42,43):
    with np.load(final_leader(root/str(seed))) as m:
        h,o,r,k=m['hidden'],m['output'],m['rates'],int(m['steps'])
        ref=replay(m,test).mean(0)
    def simulate(data,mode='base',ids=None):
        x=np.zeros((len(data),132))
        x[:,-1]=1
        s=x[:,3:-1]
        y=[]
        for t,b in enumerate(data.T):
            x[:,0]=1-b
            x[:,1]=b
            for j in range(k):
                x[:,2]=j==0
                z=x@h.T
                s[:]=(1-r)*s+r*np.tanh(z)
                if mode=='observe':
                    yield t,s,z,x
                elif t>=32:
                    if mode=='zero': s[:,ids]=0
                    if mode=='sign': s[:,ids]=np.sign(s[:,ids])
                    if mode=='cap': s[:,ids]=s[:,ids].clip(-.95,.95)
                    if mode=='hold' and t==32 and j==0: held=s[:,ids].copy()
                    if mode=='hold': s[:,ids]=held
            if mode!='observe':
                y.append(x[:,3:]@o[:10].T>0)
        if y:
            y=np.stack(y,axis=1)
            yield np.array([(y[:,32:,i]==data[:,31-i:255-i]).mean(1) for i in range(10)]).T
            np.testing.assert_allclose([(y[:,i+1:,i]==data[:,:255-i]).mean() for i in range(10)],ref[:10]) if mode=='base' else None
    n=64*224*k
    stats=np.zeros((10,128))
    lo=np.ones((64,128))
    hi=-lo
    length=np.zeros_like(lo,int)
    longest=length.copy()
    prev=0
    counts=[]
    for t,s,z,x in simulate(streams,'observe'):
        e=abs(s)>=.95
        counts.append(e.sum(1))
        if t<32: continue
        drive=x[:,:3]@h[:,:3].T+h[:,-1]
        rec=z-drive
        sg=np.sign(s)
        length=np.where(e,1+length*(prev==sg),0)
        longest=np.maximum(longest,length)
        prev=sg
        lo=np.minimum(lo,s)
        hi=np.maximum(hi,s)
        for a,b in zip(stats,[e,s>=.95,s<=-.95,abs(s)>=.99,s,s*s,sg*rec*e,sg*drive*e,e*(abs(z)>1.832),e*(sg*rec>1.832)]):
            a+=b.sum(0)
    stats/=n
    ids=np.flatnonzero(stats[0]>=.8)
    for i in range(128):
        units.append([seed,i,r[i],*stats[:5,i],np.sqrt(max(0,stats[5,i]-stats[4,i]**2)),*(stats[6:,i]/max(stats[0,i],1e-12)),longest[:,i].max(),(lo[:,i]>=.95).sum()+(hi[:,i]<=-.95).sum()])
    for a,b in [(0,1),(1,8),(8,32),(32,64),(64,128),(128,192),(192,256)]:
        periods.append([seed,a+1,b,np.mean(counts[a*k:b*k]),np.mean(counts[(a+1)*k-1:b*k:k])])
    runs.append([seed,k,len(ids),sum(r==0),*[(np.maximum(lo,-hi)>=q).sum() for q in [.8,.95,.99]],*[(longest>=q*k).sum() for q in [4,8,16,32]],longest.max(),stats[0].sum(),stats[3].sum()])
    print(runs[-1],ids,flush=True)
    for mode in ['base','zero','hold','sign','cap']:
        it=simulate(test,mode,ids)
        scores,=it
        if mode=='base': base=scores
        diff=(base[:,:6]-scores[:,:6]).mean(1)*100
        tests.append([seed,mode,diff.mean(),1.96*diff.std(ddof=1)/np.sqrt(len(diff)),*scores.mean(0)])
        print(mode,round(diff.mean(),3),scores.mean(0)[:8].round(3),flush=True)
save('neurons','seed neuron rate extreme positive negative abs99 mean sd aligned_recurrent aligned_external_bias strong_z aligned_recurrent_above_1832 max_ticks static_streams',units)
save('progress','seed first_symbol last_symbol mean_extreme end_of_symbol',periods)
save('effects','seed mode loss_pp_1_6 half95 '+ ' '.join('d'+str(i+1) for i in range(10)),tests)
save('summary','seed steps high zero_rate static80 static95 static99 run4 run8 run16 run32 longest_ticks mean95 mean99',runs)
# Same eight sequences and scoring window at every sampled generation.
history=[]
for seed in (41,42,43):
    for path in sorted((root/str(seed)).glob('leader_*.npz')):
        gen=int(path.stem.split('_')[1])
        if gen!=1 and gen%1000 and path!=final_leader(root/str(seed)): continue
        with np.load(path) as m:
            h,r,k=m['hidden'],m['rates'],int(m['steps'])
        trace=np.stack([s.copy() for t,s,z,x in simulate(streams[:8],'observe') if t>=32])
        extreme=(abs(trace)>=.95).mean((0,1))
        history.append([seed,gen,k,extreme.sum(),sum(extreme>=.8),np.sum(np.maximum(trace.min(0),-trace.max(0))>=.95),sum(r==0)])
save('history','seed generation steps mean95 high static_pairs zero_rate',history)
import matplotlib.pyplot as plt
import json
fig,axes=plt.subplots(3,1,figsize=(10,8),layout='constrained')
for seed,color in zip((41,42,43),('#1d6996','#b64c13','#078572')):
    a=np.array([row for row in periods if row[0]==seed])
    b=np.array([row for row in history if row[0]==seed])
    print(seed,len(b),b[:,5].sum(),b[[0,1,-1],3],b[:,3].max())
    axes[0].plot(b[:,1],b[:,3],color=color,label=str(seed),marker='.')
    axes[1].plot(range(7),a[:,3],color=color,marker='o')
axes[0].set(title='Mean number of neurons near either extreme per tick across training',xlabel='Generation',ylim=(0,60))
axes[0].legend(ncol=3,frameon=False)
axes[1].set(title='Final champions across a sequence',xticks=range(7),xticklabels=['1','2–8','9–32','33–64','65–128','129–192','193–256'],xlabel='Symbol range',ylim=(0,60))
m=json.loads((root/'activity.json').read_text())['models'][0]
assert m['seed']==41
v=np.array(m['states'])[128:288,57]
axes[2].plot(np.arange(len(v))/4+33,v,color='#1d6996',lw=1.6)
axes[2].set(title='Seed 41, neuron 57 on the saved replay · each dot marks the last update of a symbol',xlabel='Symbol',ylabel='Activation',yticks=[-1,0,1])
axes[2].scatter(np.arange(40)+33.75,v[3::4],s=14,color='#1d6996')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.17)
fig.savefig(out/'saturation.png',dpi=150)
