"""Plot the three pilot arms using per-run CSV files."""
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
fig, axes = plt.subplots(1,3,figsize=(13,4.4))
groups = sorted({p.parent.name.rsplit('_',1)[0] for p in root.glob('*/progress.csv')})
for group,color in zip(groups,['#56657c','#007970','#c14e15']):
    paths = sorted(root.glob(group+'_*'))
    name = group.replace('VnniDriver_', 'AVX-VNNI / ').replace('Pooled128_', 'Pooled INT8 / ').replace('DepthDriver_', 'Float64 · ').replace('Int8Driver_', 'INT8 · ')
    progress = np.stack([np.loadtxt(p/'progress.csv',skiprows=1,delimiter=',') for p in paths])
    print(group,progress[:,-1,-1])
    y = progress[:,:,2].mean(0)
    axes[0].plot(np.arange(20,len(y)+1),np.convolve(y,np.ones(20)/20,mode='valid'),color=color,label=name)
    scores = []
    for p in paths:
        with (p/'delays.csv').open() as f:
            scores.append([[float(r[k]) for k in ('evolved','probe')] for r in csv.DictReader(f) if r['stage']=='final'])
    for i,ax in enumerate(axes[1:]):
        z = np.array(scores)[:,:10,i]*100
        ax.plot(range(1,11),z.mean(0),'.-',color=color)
        ax.axhline(95,color='#a3a3a3',lw=.6,ls=':')
        ax.set(ylim=(35,103),xlabel='Delay in symbols',ylabel='Accuracy (%)',xticks=[1,3,5,7,9])
axes[0].set(xlabel='Generation',ylabel='Consecutive delays passed',ylim=(0,4))
for a,title in zip(axes,['Training leader · 20-generation mean','Evolved outputs · held out','Fitted linear readout · held out']):
    a.set_title(title,fontsize=11)
    a.grid(axis='y',alpha=.18)
    a.spines[['top','right']].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.suptitle('N-back pilot   /   Mean across three seeds per configuration',fontweight='bold')
fig.tight_layout(rect=(0,.09,1,.99))
fig.savefig(root/'comparison.png',dpi=150)
