"""A small mutable recurrent network driver for sequence memory."""
import random
import threading

import numpy as np


class RecurrentDriver:
    def __init__(self, indicators=2, hidden=8, mutation_rate=0.1, mutation_scale=0.3,
                 seed=None, *, vectorized=False, legacy=False):
        if indicators < 2 or hidden < 1 or not 0 <= mutation_rate <= 1 or mutation_scale < 0:
            raise ValueError("Invalid network or mutation settings")
        self.indicators = indicators
        self.outputs = indicators
        self.hidden = hidden
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale
        self.legacy = legacy
        self.update_rates = {}
        # Uniform bounds give variance 1/fan_in. Biases use their row's bound.
        self.hidden_bound = 1.0 if legacy else (3 / (hidden + indicators + 1)) ** 0.5
        self.output_bound = 1.0 if legacy else (3 / hidden) ** 0.5
        self.rng = random.Random(seed)
        self._genome_rng = np.random.default_rng(seed) if vectorized else None
        self._genomes = {}
        self.players = {}
        self._matrices = {}
        self.lock = threading.RLock()

    def _mutate_vector(self, values):
        rng = self._genome_rng
        selected = np.flatnonzero(rng.random(values.size) < self.mutation_rate)
        values[selected] += rng.normal(0, self.mutation_scale, selected.size)

    def _vectorized_birth(self, player_id, parent_id, mutate):
        rng = self._genome_rng
        split = self.hidden * (self.indicators + self.hidden + 2)
        if parent_id is None:
            size = split + self.outputs * (self.hidden + 1)
            genome = rng.uniform(-1, 1, size)
            genome[:split] *= self.hidden_bound
            genome[split:] *= self.output_bound
        else:
            genome = self._genomes[parent_id].copy()
            if mutate:
                self._mutate_vector(genome)
        # Both matrices are views into one contiguous genome.
        self._genomes[player_id] = genome
        hidden = genome[:split].reshape(self.hidden, -1)
        output = genome[split:].reshape(self.outputs, -1)
        self._matrices[player_id] = hidden, output
        self.players[player_id] = ([*hidden, *output], [0.0] * self.hidden)

    def _inherit_rates(self, parent_id, mutate):
        if self.legacy:
            return np.ones(self.hidden)
        rng = self._genome_rng
        if parent_id is None:
            if rng is not None:
                return rng.random(self.hidden)
            return np.array([self.rng.random() for _ in range(self.hidden)])
        rates = self.update_rates[parent_id].copy()
        if mutate:
            if rng is not None:
                self._mutate_vector(rates)
            else:
                for i in range(self.hidden):
                    if self.rng.random() < self.mutation_rate:
                        rates[i] += self.rng.gauss(0, self.mutation_scale)
            np.clip(rates, 0, 1, out=rates)
        return rates

    def on_birth(self, player_id, parent_id, *, mutate=True):
        with self.lock:
            if player_id in self.players:
                raise ValueError("Duplicate player ID")
            if self._genome_rng is not None:
                self._vectorized_birth(player_id, parent_id, mutate)
                self.update_rates[player_id] = self._inherit_rates(parent_id, mutate)
                return
            # Hidden and output rows include a bias weight.
            sizes = [self.indicators + 1 + self.hidden + 1] * self.hidden
            sizes += [self.hidden + 1] * self.indicators
            if parent_id is None:
                bounds = [self.hidden_bound] * self.hidden + [self.output_bound] * self.indicators
                weights = [[self.rng.uniform(-bound, bound) for _ in range(size)]
                           for size, bound in zip(sizes, bounds)]
            else:
                parent = self.players[parent_id][0]
                weights = [[w + self.rng.gauss(0, self.mutation_scale)
                            if mutate and self.rng.random() < self.mutation_rate else w
                            for w in row] for row in parent]
            self.update_rates[player_id] = self._inherit_rates(parent_id, mutate)
            self.players[player_id] = (weights, [0.0] * self.hidden)
            self._matrices[player_id] = (np.asarray(weights[:self.hidden]),
                                         np.asarray(weights[self.hidden:]))

    def on_trial_start(self, player_id):
        with self.lock:
            weights, _ = self.players[player_id]
            self.players[player_id] = (weights, [0.0] * self.hidden)

    def act(self, player_id, observation):
        with self.lock:
            weights, state = self.players[player_id]
            hidden_weights, output_weights = self._matrices[player_id]
            inputs = np.asarray(list(observation) + list(state) + [1.0])
            rates = self.update_rates[player_id]
            candidate = np.tanh(np.einsum('ij,j->i', hidden_weights, inputs))
            state = (1 - rates) * state + rates * candidate
            output = (np.einsum('ij,j->i', output_weights,
                                np.append(state, 1.0)) > 0).astype(int).tolist()
            self.players[player_id] = (weights, state)
            return output

    @property
    def supports_batch(self):
        # Subclasses may override act or trial resets.
        return type(self) is RecurrentDriver

    def batch_frames(self, player_id, sequences, timeout):
        """Run independent, freshly reset trials in parallel along the first axis."""
        with self.lock:
            hidden, output = self._matrices[player_id]
            rates = self.update_rates[player_id]
        retention = 1 - rates
        offset = self.indicators + 1
        inputs = np.zeros((len(sequences), hidden.shape[1]))
        inputs[:, -1] = 1
        state = inputs[:, offset:-1]
        rows = np.arange(len(sequences))
        def advance():
            candidate = np.tanh(np.einsum('ij,kj->ki', hidden, inputs))
            state[:] = retention * state + rates * candidate

        # Keep the scalar contraction order. Presentation outputs are discarded.
        for symbols in zip(*sequences):
            inputs[rows, symbols] = 1
            advance()
            inputs[rows, symbols] = 0
            advance()
        inputs[:, self.indicators] = 1
        for _ in range(timeout):
            advance()
            scores = np.einsum('ij,kj->ki', output, inputs[:, offset:])
            yield (scores > 0).tolist(), state[-1]

    def save_trial_state(self, player_id, state):
        with self.lock:
            self.players[player_id] = (self.players[player_id][0], state.copy())

    def on_death(self, player_id, player_performance):
        with self.lock:
            del self.players[player_id]
            del self.update_rates[player_id]
            self._matrices.pop(player_id, None)
            self._genomes.pop(player_id, None)
