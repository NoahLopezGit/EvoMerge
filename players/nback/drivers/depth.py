"""One output per lag, shared leaky hidden state and inherited thinking budget."""
import numpy as np

from players.nback.drivers.driver import ThinkingDriver


def simulate(hidden, output, rates, steps, stream, answers):
    state = np.zeros(hidden.shape[1])
    state[-1] = 1.
    scratch = np.empty(len(rates))
    for t, symbol in enumerate(stream):
        state[symbol] = 1.
        for tick in range(steps):
            state[2] = tick == 0
            for i in range(len(rates)):
                value = 0.
                for j in range(len(state)):
                    value += hidden[i, j] * state[j]
                scratch[i] = np.tanh(value)
            for i in range(len(rates)):
                state[3+i] = (1-rates[i])*state[3+i] + rates[i]*scratch[i]
        state[symbol] = 0.
        for d in range(output.shape[0]):
            value = 0.
            for j in range(output.shape[1]):
                value += output[d, j]*state[3+j]
            answers[t, d] = value > 0


class DepthDriver(ThinkingDriver):
    def __init__(self, depth=32, *, hidden=128, seed=None, executor=None, steps=None):
        if steps is not None and (type(steps) is not int or not 1 <= steps <= 8):
            raise ValueError("Fixed steps must be an integer from 1 through 8")
        super().__init__(hidden=hidden, seed=seed, min_steps=steps or 1, max_steps=steps or 8)
        self.outputs = depth
        self.executor = executor
        if executor is not None:
            from numba import njit
            self.kernel = njit(cache=True, nogil=True, fastmath={'contract','reassoc'})(simulate)

    def predict(self, players, stream):
        answers = np.empty((len(players), len(stream), self.outputs), dtype=bool)
        if self.executor is not None:
            def run(pair):
                pid, row = pair
                self.kernel(*self._matrices[pid], self.update_rates[pid], self.steps[pid], stream, row)
            list(self.executor.map(run, zip(players, answers)))
        else:
            for pid, row in zip(players, answers):
                hidden, output = self._matrices[pid]
                rates = self.update_rates[pid]
                x = np.zeros(hidden.shape[1])
                x[-1] = 1
                state = x[3:-1]
                for t, symbol in enumerate(stream):
                    x[symbol] = 1
                    for tick in range(self.steps[pid]):
                        x[2] = tick == 0
                        state[:] = (1-rates)*state + rates*np.tanh(hidden @ x)
                    row[t] = output @ x[3:] > 0
                    x[symbol] = 0
        return answers
