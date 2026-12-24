"""Figures and integrity checks for the 256-unit extended run."""
from pathlib import Path
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

root=Path(os.environ["NBACK_ANALYSIS_ROOT"])
def read(file):
    return np.loadtxt(root/file,delimiter=',',skiprows=1)
g=read('generations.csv')
v=read('validation.csv')
confirm=read('confirmation.csv')
probe=read('readout.csv')
stress=read('mutation_stress.csv')
assert len(g)==43349 and len(v)==871
colors=['#12658a','#b65314','#714b9d']
fig, (top, bottom) = plt.subplots(2,1,figsize=(11,8))
fig.subplots_adjust(left=.09,right=.96,top=.84,bottom=.09,hspace=.52)
fig.text(.065,.94,'Three delays recalled, eight or nine recoverable',weight='bold',fontsize=21,color='#1e354a')
fig.text(.065,.89,'256 hidden neurons   /   4 updates per symbol   /   3 seeds   /   95% accuracy required at every delay',color='#486378',fontsize=11)
for s,c in zip((41,42,43),colors):
    x=g[g[:,0]==s]
    a=v[(v[:,0]==s)&(v[:,1]%50==0)]
    assert np.array_equal(a[:,2],x[49::50,2])
    top.plot(a[9:,1],np.convolve(a[:,10],np.ones(10)/10,mode='valid')*100,color=c,label=f'Seed {s}',lw=2)
    b=a[a[:,4]==3]
    print(s, 'first 3',b[0,1], 'last100',np.bincount(a[-100:,4].astype(int)),
          'best d4 while holding 3', b[b[:,10].argmax(),[1,10]],'d4 last100',a[-100:,10].mean())
    print('constant?',sum(a[-100:,10]==a[-1,10]))
top.set(title='Fourth output on 32 validation streams   /   trailing mean of 10 checkpoints',
        xlabel='Generation',ylabel='Accuracy (%)',ylim=(38,75),xlim=(0,15000))
top.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
top.legend(frameon=False,loc='upper right',ncol=3)
for col,name,c in [(2,'Evolved outputs','#136080'),(3,'Fitted linear readout','#b75319')]:
    y=probe[:,col].reshape(3,32)[:,:14]*100
    x=np.arange(1,15)
    bottom.plot(x,y.mean(0),'o-',color=c,label=name,lw=2.3)
    bottom.fill_between(x,y.min(0),y.max(0),alpha=.15,color=c)
bottom.set(title='Final leaders on the same diagnostic streams   /   mean and range across seeds',
           xlabel='Delay in symbols',ylabel='Accuracy (%)',xticks=x,ylim=(40,104))
bottom.axhline(95,color='#758594',ls=':')
bottom.legend(frameon=False,loc='lower left',ncol=2)
for ax in (top,bottom):
    ax.axhline(50,color='#758594',ls=':')
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',alpha=.22)
    ax.tick_params(length=0)
fig.savefig(root/'capacity.png',dpi=165)
fig.savefig(root/'preview.png',dpi=80)

