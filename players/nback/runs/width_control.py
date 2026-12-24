"""Unselected founder controls paired with the width sweep's initialization seeds."""
from players.nback.runs.width_sweep import WIDTHS, SEEDS, ROOT, probe, fitness
from players.nback.drivers.depth import DepthDriver
import numpy as np
import csv


def main():
    folder = ROOT / 'untrained'
    folder.mkdir(exist_ok=True)
    with (folder/'control.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['hidden','seed','depth','mean_1_8',*[f'd{i}' for i in range(1,33)]])
        for h in WIDTHS:
            for seed in SEEDS:
                net = np.random.SeedSequence(seed).spawn(2)[0]
                driver = DepthDriver(hidden=h,steps=4,seed=int(net.generate_state(1)[0]))
                driver.on_birth(0,None)
                a,b = driver._matrices[0]
                path = folder / f'{h}_{seed}.npz'
                np.savez(path,hidden=a,output=b,rates=driver.update_rates[0],steps=4,pid=0)
                _, scores = probe(path)
                w.writerow([h,seed,fitness(scores).mastered,scores[:8].mean(),*scores])
                f.flush()


if __name__ == '__main__':
    main()
