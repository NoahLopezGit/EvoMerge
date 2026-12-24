"""Plot the completed matched trials and readout rescue."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from players.nback.runs.rates1024 import ROOT


def rows(name):
    with (ROOT/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


arms=['original','A','B','C','D']
labels=['Original','A · Fixed 2','B · Floor 1','C · Floor 5','D · Split']
colors=['#72768a','#007592','#b4501b','#775495','#00855a']
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for i,(key,title) in enumerate([('d1','First delay'),('d2','Second delay')]):
    ax=axes[0,i]
    for j,arm in enumerate(arms):
        y=np.array([float(r[key]) for r in rows('summary') if r['run'].startswith(arm+'_')])*100
        assert len(y)==3
        ax.scatter(np.arange(-1,2)*.09+j,y,c=colors[j],s=42)
        ax.hlines(y.mean(),j-.25,j+.25,color=colors[j],lw=2)
    ax.set(title=title+' · held-out final leaders',ylabel='Accuracy (%)',xticks=range(5),xticklabels=labels,
           ylim=(45 if i else 60,101))
    ax.axhline(95,ls=':',c='#666666')
ax=axes[1,0]
for s,c in zip((41,42,43),['#007592','#b4501b','#775495']):
    a=np.loadtxt(ROOT/f'D_{s}/curve.csv',delimiter=',',skiprows=1)
    ax.plot(a[:,0],a[:,1],color=c,label=f'{s} hidden')
    ax.plot(a[:,0],a[:,2],color=c,ls='--',label=f'{s} output')
ax.set(yscale='log',xlabel='Generation',ylabel='Expected edits per child',title='D · median inherited budgets among parents')
ax.legend(ncol=3,fontsize=8,frameon=False)
ax=axes[1,1]
for rate,c in [(0.001,'#00855a'),(20/1086496,'#72768a')]:
    a=[r for r in rows('confirm') if float(r['rate'])==rate]
    y=np.array([float(r['d2']) for r in a]).reshape(3,-1)*100
    x=[0,40,160,400,600]
    ax.plot(x,y.mean(0),'o-',color=c,label=f'{rate*1025:.3f} edits per row')
    ax.fill_between(x,y.min(0),y.max(0),color=c,alpha=.13)
ax.set(title='Overnight champions · evolving only output 2',xlabel='Additional generations',ylabel='2-back accuracy (%)',ylim=(45,101))
ax.axhline(95,ls=':',color='gray')
ax.legend(frameon=False,loc='lower right')
for ax in axes.flat:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.17)
fig.suptitle('1,024-neuron N-back  /  Three seeds per treatment',weight='bold')
fig.savefig(ROOT/'comparison.png',dpi=160)
fig.savefig(ROOT/'preview.png',dpi=75)
