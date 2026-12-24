"""Long-delay sweep. Requires numba for the training-only accelerator."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from numba import njit
from players.nback.drivers.driver import ThinkingDriver
from players.nback.runs.train import train

ROOT = Path("data/nback/long_delay")
reference = ThinkingDriver.predict


@njit(cache=True, fastmath={'reassoc', 'contract'})
def simulate(h, o, rates, steps, stream, answers):
    state = np.zeros(h.shape[1])
    state[-1] = 1.
    scratch = np.empty(len(rates))
    for t, symbol in enumerate(stream):
        state[symbol] = 1.
        for tick in range(steps):
            state[2] = tick == 0
            for i in range(len(rates)):
                value = 0.
                for j in range(len(state)):
                    value += h[i, j] * state[j]
                scratch[i] = np.tanh(value)
            for i in range(len(rates)):
                state[3+i] = (1-rates[i])*state[3+i] + rates[i]*scratch[i]
        state[symbol] = 0.
        a, b = 0., 0.
        for j in range(o.shape[1]):
            a += o[0, j]*state[3+j]
            b += o[1, j]*state[3+j]
        answers[t] = b > a


def accelerated(self, players, stream):
    if len(players) == 1:
        return reference(self, players, stream)
    result = np.empty((len(players), len(stream)), dtype=np.int64)
    for pid, row in zip(players, result):
        simulate(*self._matrices[pid], self.update_rates[pid], self.steps[pid], stream, row)
    return result


def experiment(job):
    delay, seed = job
    path = ROOT / f"n{delay}_seed{seed}"
    ThinkingDriver.predict = accelerated
    return train(path, delay=delay, length=200, seed=seed, generations=1000,
                 test_streams=100)


if __name__ == "__main__":
    driver = ThinkingDriver(seed=42)
    for pid in range(100):
        driver.on_birth(pid, None)
    stream = np.random.default_rng(42).integers(2, size=200)
    np.testing.assert_array_equal(accelerated(driver, range(100), stream),
                                  reference(driver, range(100), stream))
    print("20,000 predictions match", flush=True)
    ROOT.mkdir(parents=True)
    jobs = [(d, s) for s in (41, 42, 43) for d in (5, 8, 12, 16)]
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(experiment, jobs))
    (ROOT / "summary.json").write_text(json.dumps(rows, indent=2))
