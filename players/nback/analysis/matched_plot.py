from players.nback.runs.matched import root,arms,ticks,seeds
import matplotlib.pyplot as plt
import numpy as np
import csv

names=['Dense Float64','Dense INT8','Sparse INT8','Strict ternary','Accumulating ternary','Dense strict ternary','Dense accumulating','Short accumulator','Sparse INT8 doubled','Adaptive INT8','Split rates + scales']
def read(file):
    with (root/file).open() as f:return list(csv.DictReader(f))
def values(rows,col):
    return np.array([float(r[col]) for r in rows])
def subset(rows,name,k):return [r for r in rows if r['arm']==name and int(r['ticks'])==k]
def mean(rows,col):return values(rows,col).mean()
a,b,c=map(read,['comparison.csv','updates.csv','speed.csv'])
assert len(a)==110 and len(b)==55 and len(c)==96 and len(read('historical.csv'))==18
fig,axes=plt.subplots(1,3,figsize=(14,6.7),layout='constrained',sharey=True)
colors=['#15627c','#ce601f']
with (root/'means.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('architecture ticks depth depth2_pass_count d1_pct d2_pct d3_pct first3_pct first8_pct probe ms_generation ms_score depth_by_seed'.split())
    for i,(key,name) in enumerate(zip(arms,names)):
        for j,k in enumerate(ticks):
            group=subset(a,key,k)
            times=subset(c,key,k)
            assert sorted(int(x['seed']) for x in group)==seeds and len(times)==4
            depth=values(group,'depth')
            row=[name,k,depth.mean(),sum(depth>=2),*[round(100*mean(group,m),2) for m in ('d1','d2','d3','first3','first8')],mean(group,'probe'),*[round(np.median(values(times,m)),2) for m in ('ms_per_gen','score_ms')],'/'.join(str(int(x)) for x in depth)]
            w.writerow(row)
            for ax,col in zip(axes,['depth','probe','ms_per_gen']):
                v=values(times if col=='ms_per_gen' else group,col)
                y=i+(.14 if j else -.14)
                ax.plot([min(v),max(v)],[y,y],lw=2,color=colors[j],alpha=.38)
                ax.scatter(np.median(v) if col=='ms_per_gen' else v.mean(),y,color=colors[j],s=38,label=f'{k} tick'+('s' if j else '') if i==0 else None)
        one=subset(a,key,1)
        four=subset(b,key,4)
        print(key,mean(one,'depth'),mean(four,'depth'),round(mean(four,'first3')*100,1),round(mean(one,'first3')*100,1))
axes[0].set_yticks(range(len(arms)),names)
axes[0].invert_yaxis()
axes[2].set_xscale('log')
axes[2].set_xticks([2,5,10,20,50,100],['2','5','10','20','50','100'])
for ax,label in zip(axes,['Evolved depth','Linearly decodable depth','Milliseconds / generation (log)']):
    ax.set_title(label,weight='bold',fontsize=12)
    ax.grid(axis='x',alpha=.23)
    ax.spines[['right','top','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
axes[0].legend(loc='lower center',ncol=2,bbox_to_anchor=(.5,-.15),frameon=False)
fig.suptitle('N-back after 200 generations   /   128 neurons, 25 players',weight='bold',fontsize=16)
fig.supxlabel('Depth shows mean and range over five seeds. Speed shows median and range over four separate timing runs. Lower times are faster.',fontsize=10)
fig.savefig(root/'overview.png',dpi=160)
