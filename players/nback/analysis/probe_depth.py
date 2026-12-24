"""Diagnostic only: fit linear output weights on frozen final hidden states."""
from pathlib import Path
import os
import csv
import numpy as np
from players.nback.analysis.checkpoint import final_leader


def features(model, streams):
    h, rates = model["hidden"], model["rates"]
    x = np.zeros((len(streams), h.shape[1]))
    x[:, -1] = 1
    state = x[:, 3:-1]
    rows = np.arange(len(x))
    features = np.empty((len(streams), streams.shape[1]-32, len(rates)+1))
    for t, symbol in enumerate(streams.T):
        x[rows, symbol] = 1
        for tick in range(int(model["steps"])):
            x[:, 2] = tick == 0
            state[:] = (1-rates)*state + rates*np.tanh(x @ h.T)
        if t >= 32:
            features[:, t-32] = x[:, 3:]
        x[rows, symbol] = 0
    y = np.stack([streams[:, 32-k:256-k] for k in range(1, 33)], axis=-1)
    return features.reshape(-1, features.shape[2]), y.reshape(-1, 32)


def probe(path):
    with np.load(path) as model:
        x, y = features(model, np.random.default_rng(79231).integers(2, size=(100, 256)))
        ridge = np.eye(x.shape[1]) * .001
        ridge[-1, -1] = 0
        weights = np.linalg.solve(x.T @ x + ridge, x.T @ (2.*y-1))
        z, truth = features(model, np.random.default_rng(76382).integers(2, size=(100, 256)))
        evolved = ((z @ model["output"].T > 0) == truth).mean(axis=0)
        diagnostic = ((z @ weights > 0) == truth).mean(axis=0)
        return evolved, diagnostic


if __name__ == "__main__":
    root = Path(os.environ.get("NBACK_ANALYSIS_ROOT", "data/nback/depth32"))
    with (root / "readout.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed","depth","evolved","linear_probe"])
        for config in sorted(root.glob("*/config.json")):
            path = final_leader(config.parent)
            evolved, diagnostic = probe(path)
            writer.writerows((path.parent.name, i, a, b) for i, (a, b)
                             in enumerate(zip(evolved, diagnostic), 1))
