"""Sparse or fully connected synchronous ternary N-back players."""
from dataclasses import dataclass, asdict
from typing import NamedTuple
import numpy as np
import numba as nb
from games.nback.depth import fitness


@dataclass(frozen=True)
class Budgets:
    recurrent: float = 4
    add: float = .5
    remove: float = .5
    rewire: float = .5
    bias: float = .5
    decay: float = .5
    threshold: float = .5
    input_weight: float = .5
    output: float = 10
    exponent: float = .5
    reference_size: int = 128
    step_probability: float = .05

    def means(self, n, strict):
        if (any(not np.isfinite(v) or v < 0 for v in asdict(self).values())
                or self.reference_size <= 0 or self.step_probability > 1):
            raise ValueError("Invalid mutation settings")
        hidden = np.array([self.recurrent, self.add, self.remove, self.rewire,
                           self.bias, 0 if strict else self.decay, self.threshold,
                           self.input_weight])
        return np.append(hidden * (n / self.reference_size)**self.exponent, self.output)


@dataclass(frozen=True)
class Dynamics:
    mode: str = "accumulating"
    gain: int = 4
    pulse_gain: int = 4
    limit: int = 31
    bias_limit: int = 8
    initial_bias: int = 0
    output_bias: int = 0
    threshold_min: int = 1
    threshold_max: int = 31
    threshold_start: tuple = (2, 5)
    decay_min: int = 0
    decay_max: int = 31
    decay_start: tuple = (1, 4)
    recurrent_zero: float = .2
    input_zero: float = 1/3
    output_zero: float = 1/3
    positive_probability: float = .5
    mate_probability: float = .5
    edit_size: int = 1
    step_size: int = 1

    def __post_init__(self):
        if self.mode not in ("strict", "accumulating"):
            raise ValueError("Unknown mode")
        for p in (self.recurrent_zero, self.input_zero, self.output_zero,
                  self.positive_probability, self.mate_probability):
            if not 0 <= p <= 1:
                raise ValueError("Invalid probability")
        lo, hi = self.threshold_start
        a, b = self.decay_start
        ints = (self.gain, self.pulse_gain, self.limit, self.bias_limit, self.initial_bias,
                self.output_bias, self.threshold_min, self.threshold_max, lo, hi,
                self.decay_min, self.decay_max, a, b, self.edit_size, self.step_size)
        if (any(type(x) is not int for x in ints)
                or not 1 <= self.threshold_min <= lo <= hi <= self.threshold_max <= 127
                or not 0 <= self.decay_min <= a <= b <= self.decay_max <= 127
                or not max(abs(self.initial_bias), abs(self.output_bias)) <= self.bias_limit <= 127
                or not 1 <= self.limit <= 127 or min(self.edit_size, self.step_size) < 1
                or min(self.gain, self.pulse_gain) < 0):
            raise ValueError("Invalid integer dynamics or initialization bounds")


class Genome(NamedTuple):
    sources: np.ndarray
    weights: np.ndarray
    counts: np.ndarray
    inputs: np.ndarray
    bias: np.ndarray
    decay: np.ndarray
    threshold: np.ndarray
    output: np.ndarray


@nb.njit(cache=True)
def _simulate(g, steps, stream, strict, gain, pulse, limit, work, hits, answers, trace):
    state, tmp, potential = work[0], work[1], work[2]
    state.fill(0)
    potential.fill(0)
    hits.fill(0)
    for t, symbol in enumerate(stream):
        for tick in range(steps):
            for i in range(len(state)):
                v = gain * g.inputs[i, symbol] + g.bias[i]
                if tick == 0:
                    v += pulse * g.inputs[i, 2]
                for j in range(g.counts[i]):
                    v += g.weights[i,j] * state[g.sources[i,j]]
                if not strict:
                    old = np.int32(potential[i])
                    d = np.int32(g.decay[i])
                    v += max(0, old-d) + min(0, old+d)
                    v = min(limit, max(-limit, v))
                    potential[i] = v
                h = g.threshold[i]
                tmp[i] = 1 if v >= h else (-1 if v <= -h else 0)
            state, tmp = tmp, state
            if trace is not None:
                trace[t,tick] = state
        for i in range(len(g.output)):
            if answers is None and t <= i:
                continue
            value = np.int32(g.output[i,-1])
            for j in range(len(state)):
                value += g.output[i,j] * state[j]
            if answers is None:
                hits[i] += (value > 0) == stream[t-i-1]
            else:
                answers[t,i] = value > 0


@nb.njit(parallel=True, cache=True, nogil=True)
def _batch(pool, slots, steps, stream, strict, gain, pulse, limit, work, hits, answers):
    for i in nb.prange(len(slots)):
        s = slots[i]
        g = Genome(pool.sources[s], pool.weights[s], pool.counts[s], pool.inputs[s],
                   pool.bias[s], pool.decay[s], pool.threshold[s], pool.output[s])
        if answers is None:
            _simulate(g, steps[i], stream, strict, gain, pulse, limit, work[i], hits[i], None, None)
        else:
            _simulate(g, steps[i], stream, strict, gain, pulse, limit, work[i], hits[i], answers[i], None)


def replay(g, steps, stream, dynamics):
    n = len(g.counts)
    out = np.empty((len(stream), len(g.output)), bool)
    trace = np.empty((len(stream), steps, n), np.int8)
    _simulate(g, steps, binary(stream), dynamics.mode == "strict", dynamics.gain,
              dynamics.pulse_gain, dynamics.limit, np.empty((3,n), np.int8),
              np.empty(len(g.output), np.int32), out, trace)
    return out, trace


def binary(stream):
    x = np.asarray(stream)
    if x.ndim != 1 or not np.isin(x, [0,1]).all():
        raise ValueError("Expected binary stream")
    return x.astype(np.int64, copy=False)


class TernaryDriver:
    def __init__(self, *, hidden=128, depth=32, capacity=32, initial=16, minimum=1,
                 maximum=None, min_steps=1, max_steps=8, dynamics=Dynamics(),
                 mutation=Budgets(), seed=None, fully_connected=False):
        if fully_connected:
            initial = minimum = maximum = hidden
        elif maximum is None:
            maximum = min(128, hidden)
        dims = hidden, depth, capacity, initial, minimum, maximum, min_steps, max_steps
        if (any(type(v) is not int or v < 1 for v in dims)
                or not minimum <= initial <= maximum <= hidden <= 32767 or min_steps > max_steps):
            raise ValueError("Invalid dimensions or limits")
        self.hidden, self.outputs = hidden, depth
        self.initial, self.minimum, self.maximum = initial, minimum, maximum
        self.min_steps, self.max_steps = min_steps, max_steps
        self.dynamics, self.mutation = dynamics, mutation
        self.strict = dynamics.mode == 'strict'
        self.budgets = mutation.means(hidden, self.strict)
        self.rng, self.time_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
        self.free = list(reversed(range(capacity)))
        self.slots, self.steps, self.lineage = {}, {}, {}
        def array(*size, dtype=np.int8):
            return np.empty((capacity, hidden, *size), dtype)
        self.pool = Genome(array(maximum,dtype=np.int16), array(maximum), array(dtype=np.int16),
                           array(3), array(), array(), array(),
                           np.empty((capacity,depth,hidden+1),np.int8))
        self.work = np.empty((capacity,3,hidden),np.int8)
        self.hits = np.empty((capacity,depth),np.int32)

    def genome(self, pid):
        return Genome(*(x[self.slots[pid]] for x in self.pool))

    def _founder(self, g):
        r, d, n, k = self.rng, self.dynamics, self.hidden, self.initial
        def weights(shape, zero):
            return r.choice([-1,0,1], size=shape, p=[(1-zero)*(1-d.positive_probability),
                            zero, (1-zero)*d.positive_probability])
        g.sources.fill(-1)
        g.weights.fill(0)
        g.counts.fill(k)
        if k == n:
            g.sources[:] = np.arange(n)
        else:
            for row in g.sources:
                row[:k] = r.choice(n,k,replace=False)
        g.weights[:,:k] = weights((n,k),d.recurrent_zero)
        g.inputs[:] = weights((n,3),d.input_zero)
        g.output[:,:n] = weights((self.outputs,n),d.output_zero)
        g.output[:,n] = d.output_bias
        g.bias.fill(d.initial_bias)
        g.threshold[:] = r.integers(*d.threshold_start,size=n,endpoint=True)
        g.decay[:] = r.integers(*d.decay_start,size=n,endpoint=True)
        if self.strict:
            g.decay.fill(0)

    def _mutate(self, g):
        r, d, n = self.rng, self.dynamics, self.hidden
        def sign():
            return 1 if r.random() < d.positive_probability else -1
        def edit(x):
            return 0 if x else sign()
        def shift(x, lo, hi):
            delta = d.edit_size if r.random() < .5 else -d.edit_size
            return max(lo,min(hi,int(x)+delta))
        for op, count in enumerate(r.poisson(self.budgets)):
            for _ in range(count):
                if op == 8:
                    row = g.output[r.integers(self.outputs)]
                    j = r.integers(n+1)
                    row[j] = edit(row[j]) if j<n else shift(row[j],-d.bias_limit,d.bias_limit)
                    continue
                i = r.integers(n)
                k = int(g.counts[i])
                if op == 0:
                    j = r.integers(k)
                    g.weights[i,j] = edit(g.weights[i,j])
                elif op in (1,3):
                    if k == n or (op == 1 and k == self.maximum):
                        continue
                    used = g.sources[i,:k]
                    if k > n//2:
                        src = r.choice(np.setdiff1d(np.arange(n),used,assume_unique=True))
                    else:
                        src = r.integers(n)
                        while src in used:
                            src = r.integers(n)
                    if op == 1:
                        g.sources[i,k], g.weights[i,k] = src, sign()
                        g.counts[i] += 1
                    else:
                        g.sources[i,r.integers(k)] = src
                elif op == 2 and k > self.minimum:
                    j = r.integers(k)
                    for row, empty in ((g.sources[i],-1),(g.weights[i],0)):
                        row[j], row[k-1] = row[k-1], empty
                    g.counts[i] -= 1
                elif op == 4:
                    g.bias[i] = shift(g.bias[i],-d.bias_limit,d.bias_limit)
                elif op == 5:
                    g.decay[i] = shift(g.decay[i],d.decay_min,d.decay_max)
                elif op == 6:
                    g.threshold[i] = shift(g.threshold[i],d.threshold_min,d.threshold_max)
                elif op == 7:
                    j = r.integers(3)
                    g.inputs[i,j] = edit(g.inputs[i,j])

    def on_birth(self, player_id, parent_id, *, mate=None, mutate=True):
        if (not self.free or player_id in self.slots or
                (parent_id is not None and parent_id not in self.slots) or
                (mate is not None and (parent_id is None or mate == parent_id or mate not in self.slots))):
            raise ValueError("Invalid birth or full pool")
        self.slots[player_id] = self.free.pop()
        g = self.genome(player_id)
        d = self.dynamics
        if parent_id is None:
            self._founder(g)
            k = self.time_rng.integers(self.min_steps,self.max_steps+1)
        else:
            for dst, src in zip(g,self.genome(parent_id)):
                dst[:] = src
            source = parent_id
            if mate is not None:
                other = self.genome(mate)
                mask = self.rng.random(self.hidden) < d.mate_probability
                for dst, src in zip(g[:-1],other[:-1]):
                    dst[mask] = src[mask]
                rows = self.rng.random(self.outputs) < d.mate_probability
                g.output[rows] = other.output[rows]
                if self.time_rng.random() < d.mate_probability:
                    source = mate
            k = self.steps[source]
            if mutate:
                self._mutate(g)
                if self.time_rng.random() < self.mutation.step_probability:
                    k += d.step_size if self.time_rng.random() < .5 else -d.step_size
        self.steps[player_id] = int(np.clip(k,self.min_steps,self.max_steps))
        self.lineage[player_id] = parent_id, mate

    def on_death(self, player_id, player_performance):
        self.free.append(self.slots.pop(player_id))
        del self.steps[player_id], self.lineage[player_id]

    def _run(self, players, stream, score):
        x = binary(stream)
        if len(players)>len(self.work) or (score and len(x)<=self.outputs):
            raise ValueError("Invalid population or stream length")
        slots = np.array([self.slots[i] for i in players],dtype=np.int64)
        steps = np.array([self.steps[i] for i in players],dtype=np.int64)
        ans = None if score else np.empty((len(players),len(x),self.outputs),bool)
        d = self.dynamics
        _batch(self.pool,slots,steps,x,self.strict,d.gain,d.pulse_gain,d.limit,self.work,self.hits,ans)
        if score:
            return [fitness(a) for a in self.hits[:len(slots)]/(len(x)-np.arange(1,self.outputs+1))]
        return ans

    def predict(self, players, stream):
        return self._run(players,stream,False)

    def score_population(self, players, stream):
        return self._run(players,stream,True)

