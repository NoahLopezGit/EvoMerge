"""A small mutable recurrent network driver for sequence memory."""
import math
import random
import threading


class RecurrentDriver:
    def __init__(self, indicators=2, hidden=8, mutation_rate=0.1, mutation_scale=0.3, seed=None):
        if indicators < 2 or hidden < 1 or not 0 <= mutation_rate <= 1 or mutation_scale < 0:
            raise ValueError("Invalid network or mutation settings")
        self.indicators = indicators
        self.hidden = hidden
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale
        self.rng = random.Random(seed)
        self.players = {}
        self.lock = threading.RLock()

    def on_birth(self, player_id, parent_id):
        with self.lock:
            if player_id in self.players:
                raise ValueError("Duplicate player ID")
            # Hidden and output rows include a bias weight.
            sizes = [self.indicators + 1 + self.hidden + 1] * self.hidden
            sizes += [self.hidden + 1] * self.indicators
            if parent_id is None:
                weights = [[self.rng.uniform(-1, 1) for _ in range(size)] for size in sizes]
            else:
                parent = self.players[parent_id][0]
                weights = [[w + self.rng.gauss(0, self.mutation_scale)
                            if self.rng.random() < self.mutation_rate else w
                            for w in row] for row in parent]
            self.players[player_id] = (weights, [0.0] * self.hidden)

    def on_trial_start(self, player_id):
        with self.lock:
            weights, _ = self.players[player_id]
            self.players[player_id] = (weights, [0.0] * self.hidden)

    def act(self, player_id, observation):
        with self.lock:
            weights, state = self.players[player_id]
            inputs = list(observation) + state + [1.0]
            state = [math.tanh(sum(w * x for w, x in zip(row, inputs)))
                     for row in weights[:self.hidden]]
            output = [int(sum(w * x for w, x in zip(row, state + [1.0])) > 0)
                      for row in weights[self.hidden:]]
            self.players[player_id] = (weights, state)
            return output

    def on_death(self, player_id, player_performance):
        with self.lock:
            del self.players[player_id]
