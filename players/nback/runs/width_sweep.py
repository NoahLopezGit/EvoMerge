"""Paired width sweep, comparing generations and estimated matrix operations."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import numpy as np

from games.nback.depth import fitness
from players.nback.analysis.probe_depth import probe
from players.nback.runs.train_depth import train
from players.nback.analysis.validate_depth import replay

ROOT = Path("data/nback/width_fixed4")
WIDTHS = (64, 128, 256, 512)
SEEDS = (41, 42, 43)
COMMON = 300


def macs(h):
    return 4*h*(h+4) + 32*(h+1)


def matched(h):
    return round(600*macs(128)/macs(h))


def run(job):
    h, seed = job
    root = ROOT / str(h)
    train((root, seed, max(COMMON, matched(h)), .5, 60, 12, None),
          hidden=h, steps=4, checkpoints=(COMMON, matched(h)))
    streams = np.random.default_rng(98374).integers(2, size=(100, 256))
    rows = []
    for condition, g in [('equal_generations',COMMON), ('equal_macs', matched(h))]:
        p = root / str(seed) / f'leader_{g:05d}.npz'
        with np.load(p) as m:
            assert m['hidden'].shape == (h, h+4) and m['steps'] == 4
            scores = replay(m,streams).mean(0)
        evolved, fitted = probe(p)
        for method, x in [('game',scores), ('common_warmup',evolved), ('ridge',fitted)]:
            rows.append([condition,h,seed,g,method,fitness(x).mastered,np.mean(x[:8]),*x])
    return rows


if __name__ == '__main__':
    ROOT.mkdir(parents=True)
    with ProcessPoolExecutor(3) as pool, (ROOT/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['comparison','hidden','seed','generation','method','depth','mean_1_8',
                    *[f'd{i}' for i in range(1,33)]])
        for rows in pool.map(run, [(h,s) for h in WIDTHS for s in SEEDS]):
            w.writerows(rows)
            f.flush()
            print('Scored',rows[0][1:3],flush=True)
