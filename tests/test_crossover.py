import unittest
import numpy as np

from games.nback.game import Config, run_generations
from players.nback.drivers.depth import DepthDriver
from players.nback.drivers.driver import ThinkingDriver


class CrossoverTests(unittest.TestCase):
    def test_rows_and_rates_stay_together(self):
        d = DepthDriver(seed=123)
        for i in (0, 1):
            d.on_birth(i, None)
            d._genomes[i][:] = i
            d.update_rates[i][:] = i
            d.steps[i] = 1 + 7*i
        d.on_birth(2, 0, mate=1, mutate=False)
        h, o = d._matrices[2]
        self.assertEqual(set(h[:,0]), {0,1})
        self.assertEqual(set(o[:,0]), {0,1})
        self.assertTrue((h == d.update_rates[2][:,None]).all())
        self.assertTrue((o == o[:, :1]).all())
        self.assertIn(d.steps[2], (1,8))
        self.assertTrue(np.shares_memory(d._genomes[2], h))
        d._genomes[2][:] = 2
        for i in (0, 1):
            self.assertTrue((d._genomes[i] == i).all())
        with self.assertRaises(ValueError):
            d.on_birth(3, 1, mate=1)
        self.assertNotIn(3, d.players)

    def test_mutation_after_recombination(self):
        d = ThinkingDriver(seed=123, mutation_rate=1)
        for i in (0, 1):
            d.on_birth(i, None)
        d.on_birth(2, 0, mate=1)
        for i in (0,1):
            self.assertTrue((d._genomes[2] != d._genomes[i]).all())
        self.assertTrue(np.all((0<=d.update_rates[2]) & (d.update_rates[2]<=1)))

    def test_shared_stimuli_and_survivors(self):
        def trial(rate):
            d = ThinkingDriver(hidden=4, seed=41)
            streams = []
            def evaluate(driver, ids, stream, delay):
                streams.append(stream.tolist())
                return list(range(len(ids)))
            def report(g, ranked):
                if g > 1:
                    for pid, _ in ranked[:4]:
                        first, second = d.lineage[pid]
                        self.assertIn(first, survivors)
                        if rate:
                            self.assertIn(second, survivors - {first})
                        else:
                            self.assertIsNone(second)
                survivors.clear()
                survivors.update(pid for pid, _ in ranked[:2])
            survivors = set()
            run_generations(d, Config(population=6, parents=2), 4, 43, report,
                            evaluator=evaluate, crossover_rate=rate)
            self.assertFalse(d.lineage)
            return streams
        self.assertEqual(trial(0),trial(1))
