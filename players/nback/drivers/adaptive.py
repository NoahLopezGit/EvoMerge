"""Option B. Each individual inherits a global expected number of mutation draws."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from games.nback.game import Config, run_generations
from games.nback.depth import evaluate
from players.nback.drivers.int8_pool import VnniDriver, SUPPORTED
from players.nback.drivers.int8_driver import WEIGHT_UNIT


class AdaptiveVnni(VnniDriver):
    def __init__(self, *, seed, adaptive=True, **kwargs):
        super().__init__(seed=seed, **kwargs)
        self.size = self.hidden*(self.hidden+5)+self.outputs*(self.hidden+1)
        self.mutation_rate = 20/self.size
        self.adaptive = adaptive
        self.mutation_budgets = {}
        self.changes = {}
        self.strategy = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])

    def on_birth(self, player_id, parent_id, *, mutate=True, mate=None):
        budget = 20.
        if parent_id is not None:
            budget = self.mutation_budgets[parent_id]
            if mate is not None:
                budget = np.sqrt(budget*self.mutation_budgets[mate])
            if self.adaptive and mutate:
                budget = float(np.clip(budget*np.exp(self.strategy.normal(0,.2)),1,500))
        self.changed = 0
        # Birth is serial. Keep the default probability unchanged between births.
        old = self.mutation_rate
        try:
            self.mutation_rate = budget/self.size
            super().on_birth(player_id,parent_id,mutate=mutate,mate=mate)
        finally:
            self.mutation_rate = old
        self.mutation_budgets[player_id] = budget
        self.changes[player_id] = self.changed

    def _mutate(self, array, rate=False):
        flat = array.reshape(-1)
        count = self.rng.binomial(array.size,self.mutation_rate)
        if count:
            idx = self.rng.choice(array.size,count,replace=False)
            scale = self.mutation_scale*(127 if rate else 1/WEIGHT_UNIT)
            before = flat[idx]
            flat[idx] = np.clip(before+np.rint(self.rng.normal(0,scale,count)),0 if rate else -127,127)
            self.changed += int(np.count_nonzero(flat[idx]!=before))

    def on_death(self, player_id, player_performance):
        super().on_death(player_id,player_performance)
        del self.mutation_budgets[player_id], self.changes[player_id]


def train(root, pool, seed, adaptive, generations, workers):
    path=root/f'{"adaptive" if adaptive else "fixed"}_{seed}'
    path.mkdir()
    net,game=np.random.SeedSequence(seed).spawn(2)
    cfg=Config(delay=32,length=256,population=32,parents=6)
    d=AdaptiveVnni(seed=int(net.generate_state(1)[0]),hidden=1024,steps=4,adaptive=adaptive,
                   workers=workers,capacity=32,executor=pool)
    (path/'config.json').write_text(json.dumps(dict(seed=seed,adaptive=adaptive,generations=generations,
        population=32,parents=6,hidden=1024,steps=4,depth=32,length=256,crossover=.5,mutation_scale=.3,
        parameters=d.size,initial_rate=d.mutation_rate,bounds=[1,500],log_sigma=.2 if adaptive else 0),indent=2))
    with (path/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('generation rank pid parent mate budget rate mutations mastered frontier mean'.split())
        def report(g,ranked):
            for rank,(pid,score) in enumerate(ranked,1):
                b=d.mutation_budgets[pid]
                w.writerow([g,rank,pid,*d.lineage[pid],b,b/d.size,d.changes[pid],*score])
            if g==1 or g%40==0 or g==generations:
                pid,score=ranked[0]
                h,o=d._matrices[pid]
                np.savez(path/f'leader_{g:05d}.npz',hidden=h,output=o,rates=d.update_rates[pid],
                         steps=4,pid=pid,weight_unit=WEIGHT_UNIT,budget=d.mutation_budgets[pid])
                f.flush()
                print(path.name,g,score.mastered,round(score.frontier,3),round(d.mutation_budgets[pid],2),flush=True)
        run_generations(d,cfg,generations,game,report,evaluator=evaluate,crossover_rate=.5)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--generations',type=int,default=160)
    parser.add_argument('--workers',type=int,default=16)
    args=parser.parse_args()
    if not SUPPORTED:
        parser.error('AVX-VNNI required for this pilot')
    args.root.mkdir(parents=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for seed in (41,42,43):
            for adaptive in (True,False):
                train(args.root,pool,seed,adaptive,args.generations,args.workers)

