"""Compare the scale pilot against the existing matched D leaders."""
import csv
import numpy as np
from matplotlib import pyplot as plt
from players.nback.runs.scales1024 import ROOT
from players.nback.runs.rates1024 import ROOT as CONTROL
from players.nback.analysis.rates_analysis import analyze
from players.nback.analysis.probe1024 import model_at


def main():
    summary=[]
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    controls=list(csv.DictReader((CONTROL/'summary.csv').open()))
    for seed,color in zip((41,42,43),('#046f85','#bb5417','#7852a9')):
        p=ROOT/f'E_{seed}'
        d=CONTROL/f'D_{seed}'
        for x,y in zip(model_at(d/'leader_00001.npz'),model_at(p/'leader_00001.npz')):
            np.testing.assert_array_equal(x,y)
        rows=list(csv.DictReader((p/'scores.csv').read_text().splitlines()))
        old=list(csv.DictReader((d/'scores.csv').read_text().splitlines()))
        assert len(rows)==len(old)==5120
        assert [r['mate']!='' for r in rows[:32]]==[False]*32
        # Sort each birth cohort by ID to compare mating draws across treatments.
        def crossover(log):
            return {int(r['pid']):bool(r['mate']) for r in log}
        assert crossover(rows)==crossover(old)
        result=analyze(p)
        def field(k):
            return np.array([float(r[k]) for r in rows]).reshape(160,32)
        metrics=[field('hidden_scale'),field('output_scale'),
                 field('budget')-field('output_budget'),field('output_budget')]
        for ax,a in zip(axes.flat,metrics):
            med=np.median(a[:,:6],axis=1)
            ax.plot(np.arange(1,161),med,label=str(seed),color=color)
        late=[np.median(a[-40:,:6]) for a in metrics]
        record=next(r for r in controls if r['run']==f'D_{seed}')
        summary.append([seed,float(record['d1']),float(record['d2']),result[4],result[5],
                        result[2],result[3],*late,*[a[-1,0] for a in metrics],
                        float(record['last40_new_pass1']),result[-1],result[11],result[13]])
    with (ROOT/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('seed D_1 D_2 E_1 E_2 peak depth hidden_scale output_scale hidden_budget output_budget champion_hscale champion_oscale champion_hbudget champion_obudget D_new_pass1 E_new_pass1 edits2 selected2_pass1'.split())
        w.writerows(summary)
    print(np.round(np.mean(summary,axis=0),4))
    for i,(ax,title) in enumerate(zip(axes.flat,('Hidden mutation scale','Output mutation scale',
                                       'Hidden mutation budget','Output mutation budget'))):
        ax.set(title=title,xlabel='Generation')
        ax.axhline(.3 if i<2 else 10,ls=':',color='gray')
        ax.grid(axis='y',alpha=.16)
        ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(frameon=False,ncol=3)
    fig.suptitle('1,024 neurons   /   Median among six selected parents per seed',weight='bold')
    fig.savefig(ROOT/'trajectories.png',dpi=155)
    fig.savefig(ROOT/'preview.png',dpi=70)


if __name__=='__main__':
    main()
