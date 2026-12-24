"""Make the depth training and recall figures after validation."""
from pathlib import Path
import os

import matplotlib.pyplot as plt
import numpy as np

root = Path(os.environ.get("NBACK_ANALYSIS_ROOT", "data/nback/depth32"))
val = np.loadtxt(root / "validation.csv", delimiter=",", skiprows=1)
test = np.loadtxt(root / "test.csv", delimiter=",", skiprows=1)
readout = np.loadtxt(root / "readout.csv", delimiter=",", skiprows=1)
assert len(val) == 303 and len(test) == 3 and len(readout) == 96
fig, axes = plt.subplots(2, 1, figsize=(11, 8))
fig.subplots_adjust(hspace=.53, left=.09, right=.96, bottom=.1, top=.88)
fig.text(.09,.945,"How many symbols can one network recall?",fontsize=19,weight="bold")
colors = ["#126b94","#bf5919","#008668"]
for seed, color in zip((41,42,43), colors):
    v = val[val[:, 0] == seed]
    a = axes[0]
    a.scatter(v[:,1],v[:,4],s=8,color=color,alpha=.23)
    a.plot(v[5:,1],np.convolve(v[:,4],np.ones(6)/6, mode="valid"),color=color,label=f"Seed {seed}",lw=2)
a.set(title="Consecutive depths at 95%   /   32 validation streams per checkpoint",
      xlabel="Generation",ylabel="Depths passed", xlim=(0,5000),ylim=(-.2, max(val[:,4])+1))
a.legend(loc="lower right", ncol=3, frameon=False)
a = axes[1]
for col, color, name in [(2,colors[0],"Evolved outputs"),(3,colors[1],"Fitted linear readout")]:
    values = 100*readout[:,col].reshape(3,32)
    x = np.arange(1,33)
    a.plot(x,values.mean(axis=0),".-",lw=2,label=name,color=color)
    a.fill_between(x,values.min(axis=0),values.max(axis=0),alpha=.13,color=color)
a.axhline(95,ls=":",color="gray")
a.axhline(50,ls=":",color="gray")
a.set(title="Final networks   /   same frozen hidden states, 100 fresh diagnostic streams",
      xlabel="Delay in symbols",ylabel="Accuracy (%)",xticks=[1,4,6,8,10,12,16,20,24,28,32],xlim=(1,32),ylim=(32,104))
a.legend(loc="center right",bbox_to_anchor=(1,.7),frameon=False)
for a in axes:
    a.spines[:].set_visible(False)
    a.grid(axis="y",alpha=.25)
fig.savefig(root/"depth.png",dpi=160)
fig.savefig(root/"preview.png",dpi=80)
