"""Draw training progress, validation depth and the independent diagnostic."""
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import StrMethodFormatter

root=Path(os.environ["NBACK_ANALYSIS_ROOT"])
def load(name):
    return np.loadtxt(root/name,delimiter=',',skiprows=1)
x=load('generations.csv')
v=load('validation.csv')
assert len(v)==1777
test=load('confirmation.csv')
readout=load('readout.csv')
colors=['#006e80','#a95118','#7455a6']
fig,axes=plt.subplots(2,1,figsize=(11,8))
fig.subplots_adjust(top=.845,hspace=.54,bottom=.105,left=.095,right=.965)
fig.text(.06,.945,'Eight hours of simultaneous N-back',weight='bold',fontsize=21,color='#182c42')
fig.text(.06,.898,'200 players per seed    /    50% crossover    /    95% required at every consecutive depth',color='#415675',fontsize=12)
for seed,color in zip([41,42,43],colors):
    a=v[(v[:,0]==seed)&(v[:,1]%50==0)]
    t=test[test[:,0]==seed][-32:]
    ax=axes[0]
    ax.plot(a[9:,1],np.convolve(a[:,4],np.ones(10)/10,mode='valid'),lw=1.9,color=color,label=f'Seed {seed}')
    ax=axes[1]
    ax.plot(t[:13,2],100*t[:13,3],'.-',markersize=9,lw=1.9,color=color)
    b=x[x[:,0]==seed]
    print(seed,'first validation',[(k,int(a[a[:,4]>=k,1].min())) for k in range(5,int(a[:,4].max())+1)])
    print('last 1k validation',np.bincount(a[-20:,4].astype(int)), 'training',np.bincount(b[-1000:,4].astype(int)), 'last 5k',np.bincount(a[-100:,4].astype(int)))
    print('last 3 blocks',[(np.median(z[:,4]),z[:,12:17].mean(axis=0).round(3)) for z in np.split(a[-60:],3)])
axes[0].legend(frameon=False,ncol=3,loc='lower right')
axes[0].set(xlabel='Generation',ylabel='Depths passed',ylim=(0,10),xlim=(0,40000),yticks=range(0,11,2))
axes[0].xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
axes[0].set_title('Validation depth   /   trailing mean of 10 checkpoints, sampled every 50 generations',loc='left',fontsize=12)
axes[1].set(xlabel='Delay in symbols',ylabel='Accuracy (%)',xticks=range(1,14),ylim=(42,102),yticks=[50,60,70,80,90,95,100])
axes[1].set_title('Final leaders   /   1,000 independent streams per network',loc='left',fontsize=12)
for y in [95,50]:
    axes[1].axhline(y,linestyle=':',color='#34455b')
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',alpha=.25)
    ax.tick_params(length=0,pad=7)
fig.savefig(root/'overnight.png',dpi=165)
fig.savefig(root/'preview.png',dpi=70)


fig, axes = plt.subplots(1,3,figsize=(13,5))
fig.subplots_adjust(top=.75,bottom=.16,left=.06,right=.98,wspace=.21)
fig.text(.045,.91,'Does the signal move to the next delay?',weight='bold',fontsize=19,color='#182c42')
fig.text(.045,.83,'Signed response after one symbol. Teal supports the same symbol, orange opposes it. Boxes mark the predicted next delay.',fontsize=11)
from matplotlib.colors import LinearSegmentedColormap
palette = LinearSegmentedColormap.from_list('signal',['#dc6f35','#f4f7fb','#03746d'])
for ax,seed in zip(axes,[41,42,43]):
    with np.load(root/'structure'/f'{seed}.npz') as d:
        lag=d['lag']
        g=(lag[:,None]==np.arange(lag.max()+1)).astype(float)
        sign=np.sign(d['strength'])
        m=d['signed']*np.outer(sign,sign)
        np.fill_diagonal(m,0)
        counts=g.sum(0)
        denom=np.outer(counts,counts)-np.diag(counts)
        mat=np.divide(g.T@m@g,denom,where=denom>0,out=np.full_like(denom,np.nan))
    np.savetxt(root/'structure'/f'extended_transfer_{seed}.csv',mat,delimiter=',')
    n=len(mat)
    print(seed,np.nanargmax(mat[:-1],axis=1))
    ax.imshow(mat[:-1],aspect='auto',cmap=palette,vmin=-.032,vmax=.032)
    for i in range(n-1):
        ax.add_patch(plt.Rectangle((i+.52,i-.48),.96,.96,fill=False,ec='#1c3048',lw=1.2))
    ax.set(title=f'Seed {seed}',xticks=range(n),yticks=range(n-1),xlabel='Receiving delay')
    if seed==41:
        ax.set_ylabel('Starting delay')
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
fig.savefig(root/'extended_transfer.png',dpi=150)
