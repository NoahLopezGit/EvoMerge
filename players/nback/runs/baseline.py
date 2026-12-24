"""Paired short runs. Launch from the repository root with python -m players.nback.runs.baseline."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from players.nback.runs.train import train


def experiment(args):
    root, delay, seed, low, high, rate = args
    path = root / f"n{delay}_seed{seed}_steps{low}-{high}_rate{rate}"
    return train(path, delay=delay, seed=seed, min_steps=low, max_steps=high,
                 mutation_rate=rate, hidden=32, population=40, parents=8, generations=100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/nback/extended"))
    root = parser.parse_args().output
    root.mkdir(parents=True)
    jobs = [(root, delay, seed, low, high, rate)
            for delay in (1, 2, 3, 5, 8) for seed in (41, 42, 43)
            for low, high, rate in ((1, 1, .001), (4, 4, .001), (1, 8, .001),
                                    (1, 1, .01), (2, 2, .01), (4, 4, .01), (1, 8, .01))]
    with ProcessPoolExecutor(max_workers=8) as pool, (root / "summary.csv").open("w", newline="") as f:
        for i, row in enumerate(pool.map(experiment, jobs)):
            if not i:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
