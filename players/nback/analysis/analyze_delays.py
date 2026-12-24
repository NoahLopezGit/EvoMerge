"""Verify long-delay leaders and compare prediction alignment at nearby lags."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from players.nback.drivers.driver import ThinkingDriver

ROOT = Path("data/nback/long_delay")


def inspect_run(path):
    b = json.loads((path / "leader.json").read_text())
    n, seed = b["delay"], b["seed"]
    scores = np.loadtxt(path / "scores.csv", delimiter=",", skiprows=1)
    scores = scores.reshape(1000, 100, 5)
    assert (scores[:, :, 0] == np.arange(1, 1001)[:, None]).all()
    assert (scores[:, :, 1] == np.arange(1, 101)).all()
    assert np.all(np.diff(scores[:, :, 3], axis=1) <= 0)
    assert scores[-1, 0, 2] == b["player_id"]
    driver = ThinkingDriver()
    driver.on_birth(0, None)
    driver.steps[0] = b["steps"]
    driver._matrices[0] = np.array(b["weights"][:-2]), np.array(b["weights"][-2:])
    driver.update_rates[0] = np.array(b["update_rates"])
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2])
    streams = rng.integers(2, size=(100, 200))
    answers = np.stack([driver.predict([0], stream)[0] for stream in streams])
    accuracy = (answers[:, n:] == streams[:, :-n]).mean(axis=1)
    np.testing.assert_array_equal(accuracy, b["test_scores"])
    # Use the same positions at all lags, excluding the first 24 ticks.
    lag = np.array([(answers[:, 24:] == streams[:, 24-i:200-i]).mean()
                    for i in range(25)])
    return dict(delay=n, seed=seed, held_out=accuracy.mean(), steps=b["steps"],
                first100_steps=scores[:100, :, 4].mean(), last100_steps=scores[-100:, :, 4].mean(),
                first100_mean=scores[:100, :, 3].mean(), last100_mean=scores[-100:, :, 3].mean(),
                peak_lag=int(lag.argmax()), target=lag[n], previous=lag[n-1], following=lag[n+1]), lag, scores[:, :, 3].mean(axis=1)


def main():
    results = [inspect_run(ROOT / f"n{n}_seed{s}") for n in (5, 8, 12, 16) for s in (41, 42, 43)]
    with (ROOT / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0][0])
        writer.writeheader()
        writer.writerows(r[0] for r in results)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for j, color in enumerate(["#117766", "#2464aa", "#a56510", "#aa4774"]):
        group = results[j*3:j*3+3]
        n = group[0][0]["delay"]
        acc = np.array([v["held_out"] for v, _, _ in group])
        steps = [v["steps"] for v, _, _ in group]
        print(n, acc, acc.mean(), steps)
        left.scatter([j]*3, acc*100, color=color, alpha=.65, s=38)
        left.plot([j-.23, j+.23], [100*acc.mean()]*2, lw=3, color=color)
        lag = np.mean([r[1] for r in group], axis=0)
        right.plot(lag*100, color=color, label=f"{n}-back")
        right.scatter(n, lag[n]*100, color=color, s=45, zorder=5)
    left.set(xticks=range(4), xticklabels=["5-back", "8-back", "12-back", "16-back"],
             ylabel="Accuracy (%)", title="Final leaders / dots are seeds, bars are means")
    right.set(xlabel="Symbols before the current input", title="Recall by lag / dots mark trained delays",
              xticks=[0, 5, 8, 12, 16, 20, 24])
    right.legend(frameon=False)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.axhline(50, color="gray", ls=":")
        ax.grid(axis="y", alpha=.2)
        ax.set_ylim(min(40, left.get_ylim()[0]), 103)
    fig.suptitle("N-back   /   128 neurons, 1,000 generations, 100 unseen streams per leader", fontsize=15)
    fig.tight_layout()
    fig.savefig(ROOT / "accuracy.png", dpi=160)


if __name__ == "__main__":
    main()
