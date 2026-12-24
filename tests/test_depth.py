import unittest

import numpy as np

from games.nback.depth import accuracy, evaluate, fitness
from games.nback.game import Config, run_generations
from players.nback.drivers.depth import DepthDriver, simulate


class DepthTests(unittest.TestCase):
    def test_each_output_has_its_own_warmup(self):
        stream = [1, 0, 0, 1, 0]
        answers = np.zeros((2, 5, 3), dtype=int)
        for k in (1, 2, 3):
            answers[:, k:, k-1] = stream[:-k]
        answers[1, 3] = 1 - answers[1, 3]
        np.testing.assert_allclose(accuracy(answers, stream), [[1, 1, 1], [.75, 2/3, .5]])

    def test_contiguous_mastery_and_tie_break(self):
        a = fitness(np.array([.95, .94, 1.]))
        self.assertEqual(a.mastered, 1)
        self.assertEqual(a.frontier, .94)
        self.assertGreater(a, fitness(np.array([.95, .94, .5])))
        self.assertLess(a, fitness(np.array([.95, .95, .1])))
        self.assertEqual(fitness(np.ones(32)).mastered, 32)

    def test_binary_readout_reset_and_causality(self):
        d = DepthDriver(depth=4, hidden=6, seed=42)
        d.on_birth(0, None)
        d.on_birth(1, 0, mutate=False)
        x = np.array([0, 0, 1, 0, 1, 0, 0, 1])
        y = d.predict([0, 1], x)
        self.assertEqual(y.shape, (2, 8, 4))
        np.testing.assert_array_equal(y[0], y[1])
        np.testing.assert_array_equal(y[:, :5], d.predict([0, 1], x[:5]))
        ref = np.empty_like(y[0])
        simulate(*d._matrices[0], d.update_rates[0], d.steps[0], x, ref)
        np.testing.assert_array_equal(ref, y[0])
        d._matrices[0][1][:] = 0
        self.assertFalse(d.predict([0], x).any())

    def test_fixed_updates_across_widths_and_crossover(self):
        for width in (64,128,256,512):
            driver = DepthDriver(hidden=width, steps=4, seed=42)
            driver.step_mutation = 1
            driver.on_birth(0, None)
            driver.on_birth(1, None)
            driver.on_birth(2, 0, mate=1)
            self.assertEqual(driver.steps, {0:4, 1:4, 2:4})
            h, o = driver._matrices[2]
            self.assertEqual(h.shape, (width, width+4))
            self.assertEqual(o.shape, (32, width+1))
            self.assertEqual(driver.predict([2], [0,1,0]).shape, (1,3,32))
        for invalid in (0, 9, 1.5):
            with self.assertRaises(ValueError):
                DepthDriver(steps=invalid)

    def test_survivors_and_ranking(self):
        d = DepthDriver(depth=3, hidden=4, seed=42)
        reports = []
        run_generations(d, Config(delay=3, length=10, population=6, parents=2), 3, 1,
                        lambda g, rows: reports.append(rows), evaluator=evaluate)
        for prev, cur in zip(reports, reports[1:]):
            self.assertEqual(set(dict(prev)) & set(dict(cur)), set(dict(prev[:2])))
            self.assertEqual(cur, sorted(cur, key=lambda r: r[1], reverse=True))
        self.assertFalse(d.players)
