import csv
import numpy as np
import matplotlib.pyplot as plt
from players.nback.runs.overnight1024 import ROOT

fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
ax,read,mut,bar=axes.flat
colors=['#106588','#ad4b0e','#007964']
g=[]
with (ROOT/'readout.csv').open() as f:
    rows=list(csv.DictReader(f))
for i,s in enumerate((41,42,43)):
    a=np.loadtxt(ROOT/str(s)/'generations.csv',delimiter=',',skiprows=1)
    g.append(a)
    b=a[a[:,2]==1]
    ax.plot(b[99:,0],np.convolve(b[:,3],np.ones(100),mode='valid'),color=colors[i],label=str(s))
    v=[r for r in rows if r['stage']=='final' and r['seed']==str(s)]
    read.plot(range(1,11),[100*float(r['fitted']) for r in v[:10]],'.-',color=colors[i])
    print(s,'2back fitted int8 postwarmup',v[1]['fitted_int8'])
ax.axhline(50,color='gray',ls=':')
ax.set(title='Training leaders passing 1-back · rolling 100',xlabel='Generation',ylabel='2-back accuracy (%)')
ax.legend(frameon=False,ncol=3)
read.set(title='Linear readout on frozen hidden states',xlabel='Delay in symbols',ylabel='Accuracy (%)',ylim=(55,103))
read.axhline(95,color='gray',ls=':')
x=np.arange(3)
a=np.loadtxt(ROOT/'mutation.csv',delimiter=',',skiprows=1)
rates=(.001,.00007,.00002)
vals=[]
for r in rates:
    b=a[(a[:,1]==r)&(a[:,2]>0)]
    assert len(b)==192
    print(r,b[:,3].mean(),(b[:,4]>=.95).sum(),b[:,5].max())
    vals.append(100*(b[:,4]>=.95).mean())
mut.bar(x,vals,color='#106588',width=.55)
for i,v in enumerate(vals):
    mut.text(i,v+1,f'{v:.1f}%',ha='center')
mut.set(title='Mutated copies retaining 1-back',ylabel='Copies passing (%)',xlabel='Mutation probability',xticks=x,xticklabels=['0.001','0.00007','0.00002'],ylim=(0,55))
with (ROOT/'retests.csv').open() as f:
    confirmation=[r for r in csv.DictReader(f) if r['stage']=='final']
for j,(key,label) in enumerate([('d2','Evolved'),('d2_fitted','Fitted INT8')]):
    ys=[float(r[key])*100 for r in confirmation]
    bar.bar(x+(j-.5)*.34,ys,width=.34,label=label,color=['#ad4b0e','#007964'][j])
bar.set(title='Changing only output 2',xticks=x,xticklabels=['Seed 41','Seed 42','Seed 43'],ylabel='2-back accuracy (%)',ylim=(0,105))
bar.legend(loc='lower center',ncol=2)
for a in axes.flat:
    a.spines[['top','right']].set_visible(False)
    a.grid(axis='y',alpha=.15)
    a.set_axisbelow(True)
fig.suptitle('1,024-neuron INT8 N-back  /  Eight-hour results',weight='bold')
fig.savefig(ROOT/'overview.png',dpi=160)
fig.savefig(ROOT/'preview.png',dpi=75)
z=np.vstack(g).sum(0)
print(z[5:],z[6]/z[5],z[8]/z[7])
