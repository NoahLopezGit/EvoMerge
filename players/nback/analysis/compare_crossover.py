"""Compare the 50% crossover treatment with its matched mutation-only baseline."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE = Path("data/nback/depth32")
CROSS = Path("data/nback/depth32_cross50")
SEEDS = (41, 42, 43)


def load(path):
    return np.loadtxt(path, delimiter=",", skiprows=1)


def training(root, seed):
    path = root/str(seed)/"scores.csv"
    if root == CROSS:
        def parent_id(value):
            return int(value) if value else -1
        rows = np.loadtxt(path, skiprows=1, delimiter=',', encoding="utf8",
                          converters={7: parent_id, 8: parent_id})
    else:
        rows = load(path)
    x = rows.reshape(5000, 100, -1)
    assert (x[:,:,0] == np.arange(1,5001)[:,None]).all()
    assert (x[:,:,1] == np.arange(1,101)).all()
    assert (x[:,1:,4] <= x[:,:-1,4]).all()
    return x


def selection(x, seed):
    children = x[1:]
    new = children[:,:,2] >= 100 + 80*np.arange(len(children))[:,None]
    assert (new.sum(1)==80).all()
    births = children[new].reshape(-1,80,9)
    parents = x[:-1,:20,2]
    for j in [7,8]:
        valid = (births[:,:,j,None]==parents[:,None,:]).any(2)
        if j==8:
            valid |= births[:,:,8] == -1
        assert valid.all()
    assert (births[:,:,7]!=births[:,:,8]).all()
    crossed = births[:,:,8]>=0
    for start,end in [(2,5000),(2,100),(101,1000),(1001,5000)]:
        for flag in [False,True]:
            match = (crossed==flag) & (births[:,:,0]>=start) & (births[:,:,0]<=end)
            ranks = births[:,:,1][match]
            yield [seed,start,end,'cross' if flag else 'single',len(ranks),
                   (ranks<=20).sum(),(ranks<=20).mean(),(ranks==1).sum()]


def compare():
    summary, selection_rows = [], []
    fig, axes = plt.subplots(2, 3, figsize=(13,7.7))
    fig.subplots_adjust(top=.8, bottom=.11,left=.068,right=.975,hspace=.5,wspace=.15)
    fig.text(.065,.915,"Does crossover improve simultaneous recall?",weight='bold',fontsize=21,color='#162941')
    fig.text(.065,.86,"Mean validation depth over the last 10 checkpoints (top)     /     Final accuracy on 100 fresh streams (bottom)",fontsize=12)
    for col,s in enumerate(SEEDS):
        top, bottom = axes[:,col]
        top.set(title=f"Seed {s}", xlabel="Generation",xlim=(0,5000),ylim=(0,7))
        bottom.set(xlabel="Memory delay",xticks=range(1,10),ylim=(35,103))
        bottom.axhline(95,ls=":",color="gray")
        bottom.axhline(50,ls=":",color="gray")
        if col==0:
            top.set_ylabel("Consecutive depths passed")
            bottom.set_ylabel("Accuracy (%)")
        for root,label,color in [(BASE,"Mutation only","#126599"),(CROSS,"50% crossover","#c9501b")]:
            x = training(root,s)
            if root==CROSS:
                selection_rows.extend(selection(x,s))
            v = load(root/'validation.csv')
            v = v[(v[:,0]==s)&(v[:,1]>1)]
            assert np.array_equal(v[:,1], np.arange(50,5001,50))
            assert np.array_equal(x[49::50,0,2],v[:,2])
            t = load(root/'test.csv')
            t = t[t[:,0]==s][0]
            first = v[v[:,4]>=5,1]
            summary.append([s,label,x[:,0,4].max(),first.min() if len(first) else '',
                            v[:,4].mean(),v[-20:,4].mean(),(v[-20:,4]>=5).sum(),(v[-20:,4]>=6).sum(),
                            t[3],t[4],*t[7:15]])
            top.plot(v[9:,1],np.convolve(v[:,4],np.ones(10)/10,mode='valid'),color=color,lw=2,label=label)
            bottom.plot(range(1,10),t[7:16]*100,"o-",lw=2,ms=4,color=color,label=label)
        for ax in [top,bottom]:
            ax.grid(axis='y',alpha=.25)
            ax.spines[:].set_visible(False)
    axes[0,0].legend(frameon=False,loc='lower right')
    fig.savefig(CROSS/'comparison.png',dpi=155)
    fig.savefig(CROSS/'comparison_preview.png',dpi=75)
    for name,header,rows in [
        ('comparison',['seed','treatment','training_max','first_validation_5','mean_depth',
                       'last_1000_mean_depth','last_20_pass5','last_20_pass6','updates',
                       'final_test_depth',*[f'd{i}' for i in range(1,9)]],summary),
        ('selection',['seed','from','to','birth_type','births','top20','selection_rate','first_place'],selection_rows)]:
        with (CROSS/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(header)
            w.writerows(rows)


if __name__ == "__main__":
    compare()
