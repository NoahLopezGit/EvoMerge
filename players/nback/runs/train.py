"""Train a fixed-delay N-back population and test the final leader."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from games.nback.game import Config, evaluate, run_generations
from players.nback.drivers.driver import ThinkingDriver


def train(output, delay=1, length=100, population=100, parents=20, hidden=128,
          mutation_rate=.001, mutation_scale=.3, min_steps=1, max_steps=8,
          step_mutation=.05, generations=100, seed=42, test_streams=20):
    settings = dict(locals())
    settings.pop("output")
    config = Config(delay, length, population, parents)
    if test_streams < 1 or generations < 1:
        raise ValueError("Need positive generation and test counts")
    network, training, testing = np.random.SeedSequence(seed).spawn(3)
    driver = ThinkingDriver(2, hidden, mutation_rate, mutation_scale,
                            int(network.generate_state(1)[0]), min_steps, max_steps, step_mutation)
    output = Path(output)
    output.mkdir(parents=True)
    (output / "config.json").write_text(json.dumps(settings, indent=2))
    summary = {}
    with (output / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "rank", "player_id", "accuracy", "steps"])

        def report(g, ranked):
            for rank, (pid, score) in enumerate(ranked, 1):
                writer.writerow([g, rank, pid, score, driver.steps[pid]])
            if g != generations:
                return
            pid, score = ranked[0]
            rng = np.random.default_rng(testing)
            tests = [evaluate(driver, [pid], rng.integers(2, size=length), delay)[0]
                     for _ in range(test_streams)]
            summary.update(settings, player_id=pid, train_accuracy=score,
                           test_accuracy=float(np.mean(tests)), steps=driver.steps[pid],
                           mean_steps=float(np.mean(list(driver.steps.values()))))
            snapshot = dict(summary, test_scores=tests, update_rates=driver.update_rates[pid].tolist(),
                            weights=[row.tolist() for row in driver.players[pid][0]])
            (output / "leader.json").write_text(json.dumps(snapshot, indent=2))

        run_generations(driver, config, generations, training, report)
    return summary


def main():
    import inspect
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    for name, param in inspect.signature(train).parameters.items():
        if name != "output":
            parser.add_argument("--" + name.replace("_", "-"), type=type(param.default),
                                default=param.default)
    print(json.dumps(train(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
