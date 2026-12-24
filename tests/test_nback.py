import unittest
import tempfile
from pathlib import Path

import numpy as np

from games.nback.game import Config, evaluate, run_generations
from players.nback.drivers.driver import ThinkingDriver
from players.nback.runs.train import train


class NBackTests(unittest.TestCase):
    def test_delay_and_warmup(self):
        class Script:
            def predict(self, players, stream):
                return [[1, 1, 0, 1, 1], [0, 0, 0, 0, 1]]
        np.testing.assert_allclose(evaluate(Script(), [1, 2], [0, 1, 1, 0, 1], 2), [1, 2/3])
        with self.assertRaises(ValueError):
            Config(delay=100)

    def test_mixed_budgets_match_individual_unroll(self):
        driver = ThinkingDriver(hidden=6, seed=13)
        stream = [1, 1, 0, 1, 0, 0]
        expected = []
        for pid, steps in enumerate([2, 8, 1, 5]):
            driver.on_birth(pid, None)
            driver.steps[pid] = steps
            h, o = driver._matrices[pid]
            rates = driver.update_rates[pid]
            state = np.zeros(6)
            outputs = []
            for symbol in stream:
                for tick in range(steps):
                    x = np.r_[1-symbol, symbol, int(tick == 0), state, 1]
                    state = (1-rates)*state + rates*np.tanh(h @ x)
                outputs.append(np.argmax(o @ np.r_[state, 1]))
            expected.append(outputs)
        for _ in range(2):
            np.testing.assert_array_equal(driver.predict(list(range(4)), stream), expected)

    def test_held_out_streams_do_not_affect_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "a", Path(tmp) / "b"
            for directory, tests in [(first, 1), (second, 3)]:
                train(directory, delay=2, length=12, population=6, parents=2,
                      hidden=8, generations=5, seed=42, test_streams=tests)
            self.assertEqual((first / "scores.csv").read_bytes(),
                             (second / "scores.csv").read_bytes())

    def test_gene_inheritance_and_bounds(self):
        driver = ThinkingDriver(seed=1, hidden=4, step_mutation=1)
        driver.on_birth(0, None)
        driver.steps[0] = 4
        driver.on_birth(1, 0, mutate=False)
        self.assertEqual(driver.steps[1], 4)
        driver.on_birth(2, 0)
        self.assertEqual(abs(driver.steps[2] - 4), 1)
        for i in range(3, 100):
            driver.on_birth(i, i-1)
            self.assertTrue(1 <= driver.steps[i] <= 8)

    def test_survival_ties_and_cleanup(self):
        driver = ThinkingDriver(hidden=4, seed=11, min_steps=4, max_steps=4)
        driver.predict = lambda players, stream: np.zeros((len(players), len(stream)))
        reports = []
        run_generations(driver, Config(population=4, parents=2), 2, 10,
                        lambda g, ranked: reports.append([pid for pid, _ in ranked]))
        self.assertEqual(reports, [[0, 1, 2, 3], [0, 1, 4, 5]])
        self.assertFalse(driver.steps)
        self.assertFalse(driver.players)
