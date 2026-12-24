"""Leaky recurrent networks with an inherited integer update budget."""
import numpy as np

from players.sequence_memory.drivers.driver import RecurrentDriver


class ThinkingDriver(RecurrentDriver):
    def __init__(self, indicators=2, hidden=128, mutation_rate=.001, mutation_scale=.3,
                 seed=None, min_steps=1, max_steps=8, step_mutation=.05):
        if not 1 <= min_steps <= max_steps or not 0 <= step_mutation <= 1:
            raise ValueError("Invalid thinking budget or mutation probability")
        super().__init__(indicators, hidden, mutation_rate, mutation_scale, seed, vectorized=True)
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.step_mutation = step_mutation
        self.steps = {}
        self.lineage = {}
        self.cross_rng = np.random.default_rng(seed).spawn(1)[0]

    def on_birth(self, player_id, parent_id, *, mutate=True, mate=None):
        if mate is not None and (parent_id is None or mate == parent_id or mate not in self.players):
            raise ValueError("Crossover requires two distinct living parents")
        super().on_birth(player_id, parent_id, mutate=mutate and mate is None)
        self.lineage[player_id] = (parent_id, mate)
        if mate is not None:
            # Preserve neuron indices and inherit the update rate with its input row.
            h, o = self._matrices[player_id]
            h2, o2 = self._matrices[mate]
            mask = self.cross_rng.random(self.hidden) < .5
            h[mask] = h2[mask]
            rates = self.update_rates[player_id]
            rates[mask] = self.update_rates[mate][mask]
            mask = self.cross_rng.random(self.outputs) < .5
            o[mask] = o2[mask]
            if self.cross_rng.random() < .5:
                parent_id = mate
            if mutate:
                self._mutate_vector(self._genomes[player_id])
                self._mutate_vector(rates)
                np.clip(rates, 0, 1, out=rates)
        if parent_id is None:
            steps = self.rng.randint(self.min_steps, self.max_steps)
        else:
            steps = self.steps[parent_id]
            if mutate and self.rng.random() < self.step_mutation:
                steps += self.rng.choice((-1, 1))
        self.steps[player_id] = min(self.max_steps, max(self.min_steps, steps))

    def on_death(self, player_id, player_performance):
        super().on_death(player_id, player_performance)
        del self.steps[player_id]
        del self.lineage[player_id]

    def predict(self, players, stream):
        """Reset state, then run all networks together on one stream."""
        # Sort longest first so each internal tick updates one contiguous prefix.
        order = sorted(range(len(players)), key=lambda i: -self.steps[players[i]])
        ids = [players[i] for i in order]
        budgets = np.array([self.steps[i] for i in ids])
        counts = [np.count_nonzero(budgets > t) for t in range(max(budgets))]
        hidden, output = map(np.stack, zip(*(self._matrices[i] for i in ids)))
        rates = np.stack([self.update_rates[i] for i in ids])
        retention = 1 - rates
        inputs = np.zeros((len(ids), hidden.shape[-1]))
        inputs[:, -1] = 1
        offset = self.indicators + 1
        state = inputs[:, offset:-1]
        answers = np.empty((len(ids), len(stream)), dtype=int)
        for pos, symbol in enumerate(stream):
            inputs[:, symbol] = 1
            for tick, n in enumerate(counts):
                inputs[:n, self.indicators] = tick == 0
                candidate = np.tanh(np.einsum("ijk,ik->ij", hidden[:n], inputs[:n]))
                state[:n] = retention[:n] * state[:n] + rates[:n] * candidate
            logits = np.einsum("ijk,ik->ij", output, inputs[:, offset:])
            answers[:, pos] = logits.argmax(axis=1)
            inputs[:, symbol] = 0
        return answers[np.argsort(order)]
