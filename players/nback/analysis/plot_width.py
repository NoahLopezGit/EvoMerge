"""Summarize depth, precision, and equivalent matrix computation across seeds."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from players.nback.runs.width_sweep import ROOT, WIDTHS, matched, macs, COMMON, SEEDS


def main():
    with (ROOT/'scores.csv').open() as f:
        results=list(csv.DictReader(f))
    with (ROOT/'untrained/control.csv').open() as f:
        controls=list(csv.DictReader(f))
    assert len(results)==72 and len(controls)==12
    fig,axes=plt.subplots(1,2,figsize=(12,5.8),sharey=True)
    fig.subplots_adjust(top=.75,bottom=.23,left=.08,right=.97,wspace=.11)
    fig.text(.065,.905,'How does network size affect recall?',weight='bold',fontsize=20,color='#1d3249')
    fig.text(.065,.831,'32 simultaneous delays   /   95% pass threshold   /   4 updates per symbol   /   3 independent seeds',fontsize=11,color='#43566c')
    with (ROOT/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['comparison','hidden','generations','method','seed41','seed42','seed43','mean_depth','accuracy_1_8','macs_per_player_stream_total'])
        for ax,mode in zip(axes,('equal_generations','equal_macs')):
            for k,(metric,name,color) in enumerate([('game','Evolved outputs','#106b87'),('ridge','Fitted on evolved states','#be5515'),('control','Fitted on random states','#757587')]):
                depths=[]
                for h in WIDTHS:
                    rows=[r for r in (controls if metric=='control' else results)
                          if int(r['hidden'])==h and (metric=='control' or (r['method']==metric and r['comparison']==mode))]
                    assert [int(r['seed']) for r in rows]==list(SEEDS)
                    g=0 if metric=='control' else COMMON if mode=='equal_generations' else matched(h)
                    values=[int(r['depth']) for r in rows]
                    w.writerow([mode,h,g,metric,*values,np.mean(values),np.mean([float(r['mean_1_8']) for r in rows]),g*256*macs(h)])
                    depths.append(values)
                x=np.arange(4)+(k-1)*.085
                y=np.array(depths)
                ax.plot(x,y.mean(1),marker='o',color=color,label=name,lw=2.4,ls='--' if k==2 else '-')
                ax.vlines(x,y.min(1),y.max(1),color=color,lw=2,alpha=.52)
            ax.set_xticks(range(4),[str(h) if mode=='equal_generations' else f'{h}\n{matched(h):,} gen' for h in WIDTHS])
            ax.set(xlabel='Hidden neurons',ylim=(0, max(9,1+max(int(r['depth']) for r in results))))
            ax.set_title('300 generations each' if mode=='equal_generations' else 'Matched matrix computation',loc='left',weight='bold')
            ax.grid(axis='y',alpha=.22)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0,pad=7)
    axes[0].set_ylabel('Consecutive delays passed')
    axes[1].legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(-.055,-.4))
    fig.savefig(ROOT/'comparison.png',dpi=160)
    fig.savefig(ROOT/'preview.png',dpi=80)


if __name__=='__main__':
    main()

