"""Option D plus two self-adaptive mutation scales, with unchanged reproduction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json

import numpy as np
from games.nback.depth import evaluate
from games.nback.game import Config, run_generations
from players.nback.runs.rates1024 import Strategy, SUPPORTED, WEIGHT_UNIT

ROOT = Path('data/nback/scales1024')
BOUNDS = (1/64, 1.)
SIGMA = .1


class ScaleStrategy(Strategy):
    """Groups follow D exactly. Hidden includes update rates and external inputs."""

    def __init__(self, *, seed, **kwargs):
        super().__init__('D', seed=seed, **kwargs)
        # Stream 0 belongs to the inherited budget strategy.
        self.scale_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
        self.scales = {}

    def on_birth(self, player_id, parent_id, *, mate=None, mutate=True):
        s = np.full(2, self.mutation_scale)
        if parent_id is not None:
            s = self.scales[parent_id].copy()
            if mate is not None:
                s = np.sqrt(s * self.scales[mate])
            if mutate:
                s = np.clip(s * np.exp(self.scale_rng.normal(0, SIGMA, 2)), *BOUNDS)
        self.active_scales = s
        super().on_birth(player_id, parent_id, mate=mate, mutate=mutate)
        self.scales[player_id] = s

    def _mutate(self, array, rate=False):
        output = array.shape == (self.outputs, self.hidden+1)
        default = self.mutation_scale
        try:
            self.mutation_scale = float(self.active_scales[int(output)])
            super()._mutate(array, rate)
        finally:
            self.mutation_scale = default

    def on_death(self, pid, performance):
        super().on_death(pid, performance)
        del self.scales[pid]


def train(seed, pool):
    path = ROOT / f'E_{seed}'
    path.mkdir()
    net, game = np.random.SeedSequence(seed).spawn(2)
    cfg = Config(delay=32, length=256, population=32, parents=6)
    d = ScaleStrategy(seed=int(net.generate_state(1)[0]), hidden=1024, steps=4,
                      capacity=32, workers=16, executor=pool)
    settings = dict(seed=seed, generations=160, hidden=1024, steps=4, depth=32, length=256,
                    population=32, parents=6, crossover=.5, initial_budgets=[10,10],
                    initial_scales=[.3,.3], budget_bounds=[1,500], budget_sigma=.2,
                    scale_bounds=BOUNDS, scale_sigma=SIGMA)
    (path/'config.json').write_text(json.dumps(settings,indent=2))
    with (path/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('generation rank pid parent mate budget output_budget body_edits out_edits second_edits depth frontier mean hidden_scale output_scale'.split())
        def report(g,ranked):
            for rank,(pid,score) in enumerate(ranked,1):
                b=d.parts[pid]
                w.writerow([g,rank,pid,*d.lineage[pid],b.sum(),b[1],*d.edits[pid],*score,*d.scales[pid]])
            if g==1 or g%40==0:
                pid,score=ranked[0]
                h,o=d._matrices[pid]
                np.savez(path/f'leader_{g:05d}.npz',hidden=h,output=o,rates=d.update_rates[pid],steps=4,
                         weight_unit=WEIGHT_UNIT,pid=pid,budgets=d.parts[pid],scales=d.scales[pid])
                f.flush()
                print(seed,g,score.mastered,round(score.frontier,3),d.parts[pid].round(2),
                      d.scales[pid].round(3),flush=True)
        run_generations(d,cfg,160,game,report,evaluator=evaluate,crossover_rate=.5)


if __name__=='__main__':
    if not SUPPORTED:
        raise SystemExit('AVX-VNNI required')
    ROOT.mkdir(parents=True)
    with ThreadPoolExecutor(16) as pool:
        for seed in (41,42,43):
            train(seed,pool)
