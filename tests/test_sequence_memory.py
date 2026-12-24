import random
import math
import unittest

from games.sequence_memory.game import Config, evaluate_player, play_trial, run_generations
from players.sequence_memory.drivers.driver import RecurrentDriver


class Scripted:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.observations = []
        self.resets = 0

    def on_trial_start(self, player_id):
        self.resets += 1

    def act(self, player_id, observation):
        self.observations.append(observation)
        return next(self.actions) if observation[-1] else [1, 1]


class Tests(unittest.TestCase):
    def test_numpy_driver_matches_scalar_network_and_inheritance(self):
        driver = RecurrentDriver(hidden=4, seed=42)
        driver.on_birth(0, None)
        driver.on_birth(1, 0)
        for player in (0, 1):
            weights, _ = driver.players[player]
            expected = [0.0] * 4
            for observation in ([1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1]):
                inputs = observation + expected + [1.0]
                candidate = [math.tanh(sum(w * x for w, x in zip(row, inputs)))
                            for row in weights[:4]]
                expected = [(1 - rate) * old + rate * new for rate, old, new in
                            zip(driver.update_rates[player], expected, candidate)]
                action = [int(sum(w * x for w, x in zip(row, expected + [1.0])) > 0)
                          for row in weights[4:]]
                self.assertEqual(driver.act(player, observation), action)
                for actual, value in zip(driver.players[player][1], expected):
                    self.assertAlmostEqual(actual, value, places=12)
            driver.on_trial_start(player)
            self.assertEqual(driver.players[player][1], [0.0] * 4)
            driver.on_death(player, None)
        self.assertFalse(driver._matrices)

    def test_batched_evaluation_matches_sequential_driver(self):
        class Sequential(RecurrentDriver):
            pass

        for count in (2, 3):
            config = Config(indicators=count, trials=5, passes=2)
            fast = RecurrentDriver(indicators=count, seed=42)
            slow = Sequential(indicators=count, seed=42)
            self.assertEqual(run_generations(fast, config, 10, 42),
                             run_generations(slow, config, 10, 42))
            fast.on_birth(0, None)
            slow.on_birth(0, None)
            self.assertEqual(evaluate_player(fast, 0, config, random.Random(1)),
                             evaluate_player(slow, 0, config, random.Random(1)))
            self.assertEqual(list(fast.players[0][1]), list(slow.players[0][1]))

    def test_scaled_weights_and_evolvable_rates(self):
        for vectorized in (False, True):
            driver = RecurrentDriver(hidden=128, mutation_rate=1, seed=42,
                                     vectorized=vectorized)
            driver.on_birth(0, None)
            hidden, output = driver._matrices[0]
            self.assertLessEqual(abs(hidden).max(), math.sqrt(3 / 131))
            self.assertLessEqual(abs(output).max(), math.sqrt(3 / 128))
            rates = driver.update_rates[0].copy()
            driver.on_birth(1, 0, mutate=False)
            driver.on_birth(2, 0)
            self.assertEqual(list(rates), list(driver.update_rates[0]))
            self.assertEqual(list(rates), list(driver.update_rates[1]))
            child = driver.update_rates[2]
            self.assertNotEqual(list(rates), list(child))
            self.assertTrue(all(0 <= x <= 1 for x in child))
            driver.update_rates[1][:] = 0
            driver.act(1, [1, 0, 0])
            self.assertFalse(driver.players[1][1].any())
            self.assertEqual(list(rates), list(driver.update_rates[0]))
            driver.on_death(1, None)
            self.assertNotIn(1, driver.update_rates)

    def test_vectorized_genomes(self):
        driver = RecurrentDriver(hidden=128, vectorized=True, seed=13, mutation_rate=1)
        driver.on_birth(0, None)
        original = driver._genomes[0].copy()
        driver.on_birth(1, 0, mutate=False)
        driver.on_birth(2, 0)
        self.assertTrue((original == driver._genomes[0]).all())
        self.assertTrue((original == driver._genomes[1]).all())
        self.assertTrue((original != driver._genomes[2]).all())
        self.assertEqual(driver.act(0, [1, 0, 0]), driver.act(1, [1, 0, 0]))
        for pid in range(3):
            driver.on_death(pid, None)
        self.assertFalse(driver._genomes)

    def test_repeat_and_finish_immediately(self):
        driver = Scripted([[1, 0], [0, 0], [1, 0], [0, 0]])
        self.assertTrue(play_trial(driver, 0, [0, 0], Config(timeout_factor=2)))
        self.assertEqual(driver.observations[:4], [[1, 0, 0], [0, 0, 0]] * 2)
        self.assertEqual(len(driver.observations), 8)

    def test_invalid_frames_preserve_pending(self):
        driver = Scripted([[1, 0], [1, 1], [0.0, 0], [0, 1], [0, 0]])
        self.assertTrue(play_trial(driver, 0, [0], Config(timeout_factor=5)))

    def test_wrong_and_timeout(self):
        self.assertFalse(play_trial(Scripted([[0, 1], [0, 0]]), 0, [0], Config(timeout_factor=2)))
        self.assertFalse(play_trial(Scripted([[1, 0], [1, 0]]), 0, [0], Config(timeout_factor=2)))

    def test_generation_cleanup_and_reproduction(self):
        class Driver(RecurrentDriver):
            def on_birth(self, player_id, parent_id, *, mutate=True):
                if parent_id is not None:
                    self.assert_parent = parent_id in self.players
                super().on_birth(player_id, parent_id, mutate=mutate)
            def act(self, player_id, observation):
                return [0, 0]
        driver = Driver(seed=1)
        config = Config(trials=1, passes=1, population=3, parents=1)
        history = run_generations(driver, config, 2, 1)
        self.assertTrue(driver.assert_parent)
        self.assertEqual(len(history), 2)
        self.assertEqual(driver.players, {})
        self.assertEqual([p.level for _, p in history[0]], [1, 1, 1])

    def test_selected_parents_survive_and_fill_vacancies(self):
        driver = RecurrentDriver(seed=42, mutation_rate=1)
        config = Config(trials=1, passes=1, population=5, parents=2)
        snapshots = []

        def report(number, ranked):
            snapshots.append(([pid for pid, _ in ranked], dict(driver.players)))

        run_generations(driver, config, 3, 42, on_generation=report)
        for (ranked, old), (_, new) in zip(snapshots, snapshots[1:]):
            self.assertEqual(len(new), config.population)
            self.assertEqual(old.keys() & new.keys(), set(ranked[:2]))
            for pid in ranked[:2]:
                self.assertIs(new[pid][0], old[pid][0])
            for pid in new.keys() - old.keys():
                self.assertNotIn(new[pid][0], [weights for weights, _ in old.values()])
        self.assertFalse(driver.players)
        self.assertFalse(driver._matrices)

    def test_all_selected_players_survive_without_births(self):
        driver = RecurrentDriver(seed=42)
        config = Config(trials=1, passes=1, population=2, parents=2)
        for ranked in run_generations(driver, config, 3, 42):
            self.assertEqual({pid for pid, _ in ranked}, {0, 1})
        self.assertFalse(driver.players)

    def test_generation_reported_before_next_generation(self):
        class Driver(RecurrentDriver):
            def act(self, player_id, observation):
                return [0, 0]
        driver = Driver(seed=1)
        config = Config(trials=1, passes=1, population=2, parents=1)
        reports = []
        def report(number, ranked):
            reports.append((number, [pid for pid, _ in ranked], set(driver.players)))
        history = run_generations(driver, config, 2, 1, on_generation=report)
        self.assertEqual(reports, [(1, [0, 1], {0, 1}), (2, [0, 2], {0, 2})])
        self.assertEqual(len(history), 2)

    def test_level_progression(self):
        class Recall:
            def on_trial_start(self, player_id):
                self.items = []
                self.response = []
            def act(self, player_id, observation):
                if not observation[-1]:
                    if any(observation[:-1]):
                        self.items.append(observation[:-1])
                    return [0, 0]
                if len(self.items) == 1:
                    if not self.response:
                        self.response = [self.items[0], [0, 0]]
                    return self.response.pop(0)
                return [0, 0]
        result = evaluate_player(Recall(), 0, Config(trials=2, passes=2, timeout_factor=2), random.Random(1))
        self.assertEqual((result.level, result.passes, result.total_passes, result.total_failures), (2, 0, 2, 2))


if __name__ == "__main__":
    unittest.main()
