"""Summarize matched runs from budget_sweep."""
import csv,json,sys
from pathlib import Path
import numpy as np
from players.nback.runs.budget_sweep import arms, keys

root=Path(sys.argv[1])
records={}
for f in root.glob("*.json"):
    r=json.loads(f.read_text())
    s=r["seed"]
    assert (s,r["arm"]) not in records
    records[s,r["arm"]]=r
    a=r["scores"]
    r["early"]=100*np.mean(a[:3])
    r["front"]=100*a[{41:4,42:6,43:1}.get(s,1)]
    r["retention"]=100*np.mean(a[:{41:4,42:6,43:1}.get(s,1)])
    r["second"]=100*a[1]
    r["train"]=np.mean([x[1] for x in r["history"][len(r["history"])//2:]])
    r["sat_pct"]=100*r["saturation"]
    r["seventh_pct"]=100*a[6]
metrics="depth early second front retention probe steps fanin fan_sd rate sat_pct train seventh_pct".split()
def write(name,rows):
    with (root/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
write("individual.csv",[dict(seed=s,arm=a,**{m:r[m] for m in metrics},**{f"d{i+1}":x for i,x in enumerate(r["scores"])}) for (s,a),r in sorted(records.items())])
summary=[]
for large,seeds in [(False,range(101,105)),(True,range(41,44))]:
    for arm,mutation in arms(large):
        if any((s,arm) not in records for s in seeds):
            continue
        vals=np.array([[records[s,arm][m] for m in metrics] for s in seeds])
        if arm=="default":
            base=vals
        diff=vals-base
        row=dict(size=1152 if large else 128,arm=arm)
        for j,m in enumerate(metrics):
            row[m]=round(vals[:,j].mean(),5)
            row["delta_"+m]=round(diff[:,j].mean(),5)
            row["wins_"+m]=int(sum(diff[:,j]>0))
        summary.append(row)
write("paired.csv",summary)
print(len(records),len(summary))
if len(records)!=278:
    sys.exit()
assert len(summary)==80
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,4,figsize=(14,6),layout="constrained")
for ax,(size,m,title) in zip(axes,[(128,"early","New / 1–3 accuracy"),(128,"probe","New / decoded depth"),(1152,"retention","Restart / learned delays"),(1152,"front","Restart / first miss")]):
    mat=np.full((10,4),np.nan)
    for row in summary:
        if row["size"]!=size or row["arm"]=="default": continue
        key,value=row["arm"].rsplit("_",1)
        value=float(value)
        if value==20: continue
        col=([0,.4,.6,1] if key=="exponent" else [0,.8,1.2,10]).index(value)
        mat[keys.index(key),col]=row["delta_"+m]
    lim=np.nanmax(abs(mat))
    ax.imshow(mat,cmap="RdBu",vmin=-lim,vmax=lim,aspect="auto")
    for (i,j),v in np.ndenumerate(mat):
        if np.isfinite(v):
            ax.text(j,i,f"{v:+.2f}" if m=="probe" else f"{v:+.1f}",ha="center",va="center",fontsize=9,color="white" if abs(v)>.6*lim else "#18232f")
    ax.set_xticks(range(4),["Off","-20%","+20%","High"])
    ax.set_yticks(range(10),[k.replace("_"," ") for k in keys] if ax is axes[0] else [""]*10)
    ax.set_title(title,fontsize=11)
fig.suptitle("Change from matched defaults    /    Accuracy in percentage points, decoded depth in delays",weight="bold")
fig.supxlabel("High = 10x budget or exponent 1.0. Blue = increase. Each panel has its own color scale.",fontsize=10)
fig.savefig(root/"sensitivity.png",dpi=160)

