"""Generate a static figure and an offline neuron inspector."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from players.nback.analysis.structure import OUT

data = json.loads((OUT / "explorer.json").read_text())
fig, axes = plt.subplots(2,3,figsize=(12,8))
fig.subplots_adjust(left=.09,right=.98,top=.825,bottom=.11,hspace=.64,wspace=.23)
ink = "#162941"
fig.text(.045,.937,"How the networks move a memory forward",fontsize=21,color=ink,weight='bold')
fig.text(.045,.897,"Final leaders    /    one row per hidden neuron    /    0 means the current input",fontsize=11,color='#475a71')
palette = LinearSegmentedColormap.from_list("strength",["#f6f8fa","#9ad8ce","#168a88","#12416a"])
signed = LinearSegmentedColormap.from_list("transfer",["#dd7045","#eff4f6","#198b8b","#123f69"])
for j,d in enumerate(data):
    lag = np.array(d['lag'])
    c = np.array(d['cluster'])
    order = np.lexsort((-np.array(d['verified']), np.where(c<0,9,c)))
    ax = axes[0,j]
    a = np.abs(np.array(d['profile'])[order,:11])
    ax.imshow(a,aspect="auto",cmap=palette,vmin=0,vmax=.9)
    for i in np.flatnonzero(np.diff(c[order])):
        ax.axhline(i+.5,color='white',lw=1)
    ax.set(title=f"Seed {d['seed']}   /   {len(d['phase'])} updates",xticks=range(11),yticks=[],xlabel="Delay in symbols")
    if not j:
        ax.set_ylabel("Neurons sorted by cluster")
    ax = axes[1,j]
    m = np.loadtxt(OUT / f"transfer_{d['seed']}.csv", delimiter=",", skiprows=1)[:5,1:]*1000
    ax.imshow(m,aspect='auto',vmin=-40,vmax=40,cmap=signed)
    ax.set(xticks=range(6),yticks=range(5),xlabel="Receiving group after one symbol")
    if not j:
        ax.set_ylabel("Starting group")
    for r in range(5):
        for t in range(6):
            ax.text(t,r,f'{m[r,t]:.1f}' if np.isfinite(m[r,t]) else '-',color='white' if m[r,t]>7 else ink,
                    weight='bold' if t==r+1 else 'normal',fontsize=10,ha='center',va='center')
    for ax in axes[:,j]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=ink)
fig.text(.045,.46,"Top    |    Absolute correlation with each input delay. Darker cells indicate stronger associations.",fontsize=11,color=ink)
fig.text(.045,.42,"Below    |    Mean signed response × 1,000. Bold cells mark transfer to the next delay. A dash means no eligible pair.",fontsize=11,color=ink)
fig.savefig(OUT/"handoff.png",dpi=170)
fig.savefig(OUT/"preview.png",dpi=82)
template = Path(__file__).with_name('structure.html')
if template.exists():
    (OUT/'explorer.html').write_text(template.read_text(encoding='utf-8-sig').replace('__DATA__',(OUT/'explorer.json').read_text()),encoding='utf8')
