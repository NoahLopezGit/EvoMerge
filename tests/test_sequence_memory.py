import random
import math
import unittest

from games.sequence_memory.game import Config, evaluate_player, play_trial, run_generations
from players.sequence_memory.driver import RecurrentDriver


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
                expected = [math.tanh(sum(w * x for w, x in zip(row, inputs)))
                            for row in weights[:4]]
                action = [int(sum(w * x for w, x in zip(row, expected + [1.0])) > 0)
                          for row in weights[4:]]
                self.assertEqual(driver.act(player, observation), action)
                for actual, value in zip(driver.players[player][1], expected):
                    self.assertAlmostEqual(actual, value, places=12)
            driver.on_trial_start(player)
            self.assertEqual(driver.players[player][1], [0.0] * 4)
            driver.on_death(player, None)
        self.assertFalse(driver._matrices)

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
            def on_birth(self, player_id, parent_id):
                if parent_id is not None:
                    self.assert_parent = parent_id in self.players
                super().on_birth(player_id, parent_id)
            def act(self, player_id, observation):
                return [0, 0]
        driver = Driver(seed=1)
        config = Config(trials=1, passes=1, population=3, parents=1)
        history = run_generations(driver, config, 2, 1)
        self.assertTrue(driver.assert_parent)
        self.assertEqual(len(history), 2)
        self.assertEqual(driver.players, {})
        self.assertEqual([p.level for _, p in history[0]], [1, 1, 1])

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
        self.assertEqual(reports, [(1, [0, 1], {0, 1}), (2, [2, 3], {2, 3})])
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
