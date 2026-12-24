"""Matched global and compartment-specific mutation experiments."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from games.nback.game import Config, run_generations
from games.nback.depth import evaluate
from players.nback.drivers.adaptive import AdaptiveVnni
from players.nback.drivers.int8_pool import VnniDriver, SUPPORTED
from players.nback.drivers.int8_driver import WEIGHT_UNIT

ROOT=Path('data/nback/rates1024')
ARMS={'A':(2,), 'B':(20,), 'C':(20,), 'D':(10,10), 'original':(1086.496,)}


class Strategy(AdaptiveVnni):
    def __init__(self,arm,**kwargs):
        super().__init__(**kwargs)
        self.arm=arm
        self.parts={}
        self.edits={}

    def on_birth(self,player_id,parent_id,*,mate=None,mutate=True):
        b=np.array(ARMS[self.arm],dtype=float)
        if parent_id is not None:
            b=self.parts[parent_id].copy()
            if mate is not None:
                b=np.sqrt(b*self.parts[mate])
            if mutate and self.arm in ('B','C','D'):
                b=np.clip(b*np.exp(self.strategy.normal(0,.2,len(b))),5 if self.arm=='C' else 1,500)
        self.active=b
        self.changed=0
        self.out_edits=self.second_edits=0
        VnniDriver.on_birth(self,player_id,parent_id,mate=mate,mutate=mutate)
        self.parts[player_id]=b
        self.edits[player_id]=(self.changed-self.out_edits,self.out_edits,self.second_edits)

    def _mutate(self,array,rate=False):
        output=array.shape==(self.outputs,self.hidden+1)
        size=self.outputs*(self.hidden+1)
        if self.arm=='D':
            self.mutation_rate=self.active[1]/size if output else self.active[0]/(self.size-size)
        else:
            self.mutation_rate=self.active[0]/self.size
        if output:
            before=array[1].copy()
            old=self.changed
        super()._mutate(array,rate)
        if output:
            self.out_edits=self.changed-old
            self.second_edits=np.count_nonzero(before!=array[1])

    def on_death(self,pid,performance):
        VnniDriver.on_death(self,pid,performance)
        del self.parts[pid], self.edits[pid]


def train(seed,arm,pool):
    p=ROOT/f'{arm}_{seed}'
    p.mkdir()
    net,game=np.random.SeedSequence(seed).spawn(2)
    cfg=Config(delay=32,length=256,population=32,parents=6)
    d=Strategy(arm,seed=int(net.generate_state(1)[0]),hidden=1024,steps=4,capacity=32,workers=16,executor=pool)
    (p/'config.json').write_text(json.dumps(dict(seed=seed,arm=arm,mutation_scale=.3,initial=ARMS[arm],
        population=32,parents=6,steps=4,hidden=1024,length=256,depth=32,crossover=.5,generations=160),indent=2))
    with (p/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('generation rank pid parent mate budget output_budget body_edits out_edits second_edits depth frontier mean'.split())
        def report(g,ranked):
            for rank,(pid,score) in enumerate(ranked,1):
                b=d.parts[pid]
                w.writerow([g,rank,pid,*d.lineage[pid],b.sum(),b[1] if len(b)==2 else b[0]*32800/d.size,*d.edits[pid],*score])
            if g==1 or g%40==0:
                pid,score=ranked[0]
                h,o=d._matrices[pid]
                np.savez(p/f'leader_{g:05d}.npz',hidden=h,output=o,rates=d.update_rates[pid],steps=4,
                         weight_unit=WEIGHT_UNIT,pid=pid,budgets=d.parts[pid])
                f.flush()
                print(p.name,g,score.mastered,round(score.frontier,3),d.parts[pid].round(2),flush=True)
        run_generations(d,cfg,160,game,report,evaluator=evaluate,crossover_rate=.5)


if __name__=='__main__':
    assert SUPPORTED
    ROOT.mkdir(parents=True)
    with ThreadPoolExecutor(16) as pool:
        for seed in (41,42,43):
            for arm in ('D','A','C','B','original'):
                train(seed,arm,pool)
