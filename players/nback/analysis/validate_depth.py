"""Evaluate saved multi-output leaders independently of training, using NumPy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from games.nback.depth import accuracy, fitness


def replay(model, streams):
    """Batched independent streams, one shared immutable network."""
    h, o, rates = model["hidden"], model["output"], model["rates"]
    steps = int(model["steps"])
    inputs = np.zeros((len(streams), h.shape[1]))
    inputs[:, -1] = 1
    state = inputs[:, 3:-1]
    answers = np.empty((*streams.shape, len(o)), dtype=bool)
    rows = np.arange(len(inputs))
    for t, symbol in enumerate(streams.T):
        inputs[rows, symbol] = 1
        for tick in range(steps):
            inputs[:, 2] = tick == 0
            state[:] = (1-rates)*state + rates*np.tanh(inputs @ h.T)
        answers[:, t] = state @ o[:, :-1].T + o[:, -1] > 0
        inputs[rows, symbol] = 0
    return np.stack([accuracy(a, x) for a, x in zip(answers, streams)])


def validate(root, final=False):
    count = 100 if final else 32
    streams = np.random.default_rng(98374 if final else 56231).integers(2, size=(count, 256))
    name = "test" if final else "validation"
    with (root / (name + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed","generation","player","steps","mastered","frontier","mean"]
                        + [f"d{i}" for i in range(1, 33)])
        for path in sorted(root.glob("*/leader_*.npz")):
            g = int(path.stem.split("_")[1])
            if final and g != json.loads((path.parent / "config.json").read_text())["generations"]:
                continue
            with np.load(path) as model:
                trials = replay(model, streams)
                scores = trials.mean(axis=0)
                if final:
                    np.savetxt(path.parent / "test_streams.csv", trials, delimiter=",")
                writer.writerow([path.parent.name, g, int(model["pid"]), int(model["steps"]),
                                 *fitness(scores), *scores])
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/nback/depth32"))
    args = p.parse_args()
    validate(args.root)
    validate(args.root, final=True)
