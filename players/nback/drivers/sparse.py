"""Sparse INT8 recurrent network for simultaneous binary N-back.

Rows store incoming connections. Only entries before count are active, including
any zero-weight connections. Slots and worker scratch are reused between games.
"""
from dataclasses import dataclass
from typing import NamedTuple

import numba as nb
import numpy as np

from games.nback.depth import fitness
from players.nback.drivers.int8_driver import LUT, WEIGHT_UNIT


@dataclass(frozen=True)
class Mutation:
    recurrent: float = 10
    add: float = .5
    remove: float = .5
    rewire: float = 1
    bias: float = .5
    leak: float = .5
    input_weight: float = .5
    output: float = 10
    exponent: float = .5
    hidden_scale: float = .5
    output_scale: float = .5
    bias_scale: float = .1
    leak_scale: float = .1
    step_probability: float = .05

    def budgets(self, n):
        if any(not np.isfinite(x) or x < 0 for x in vars(self).values()) or self.step_probability > 1:
            raise ValueError("Invalid mutation configuration")
        hidden = np.array([self.recurrent, self.add, self.remove, self.rewire,
                           self.bias, self.leak, self.input_weight])
        return np.append(hidden*(n/128)**self.exponent, self.output)


class Genome(NamedTuple):
    sources: np.ndarray
    weights: np.ndarray
    counts: np.ndarray
    inputs: np.ndarray
    rates: np.ndarray
    output: np.ndarray


@nb.njit(cache=True)
def _source(rng, row, k, n):
    # Pick an unused source, including the receiving neuron itself if available.
    while True:
        candidate = rng.integers(0,n)
        for j in range(k):
            if row[j] == candidate:
                break
        else:
            return candidate


@nb.njit(cache=True)
def _initial(rng, fan):
    return int(np.rint((2*rng.random()-1)*np.sqrt(3/fan)/WEIGHT_UNIT))


@nb.njit(cache=True)
def _founder(g, k, rng):
    n = len(g.counts)
    used = np.full(n, -1, np.int32)
    g.sources.fill(-1)
    g.weights.fill(0)
    for i in range(n):
        g.counts[i] = k
        for j in range(k):
            src = rng.integers(0,n)
            while used[src] == i:
                src = rng.integers(0,n)
            used[src] = i
            g.sources[i,j] = src
            g.weights[i,j] = _initial(rng,k+3)
        for j in range(4):
            g.inputs[i,j] = _initial(rng,k+3)
        g.rates[i] = rng.integers(0,128)
    for i in range(len(g.output)):
        for j in range(n+1):
            g.output[i,j] = _initial(rng,n)


@nb.njit(cache=True)
def _inherit(child, left, right, cross, rng):
    for i in range(len(child.counts)):
        src = right if cross and rng.random() < .5 else left
        child.counts[i] = src.counts[i]
        child.rates[i] = src.rates[i]
        child.inputs[i] = src.inputs[i]
        child.sources[i] = src.sources[i]
        child.weights[i] = src.weights[i]
    for i in range(len(child.output)):
        src = right if cross and rng.random() < .5 else left
        child.output[i] = src.output[i]


@nb.njit(cache=True)
def _edit(rng, value, sd, low=-127):
    return min(127,max(low,int(value)+int(np.rint(rng.standard_normal()*sd))))


@nb.njit(cache=True)
def _mutate(g, rng, budgets, lower, scales, events):
    n, upper = g.sources.shape
    for op in range(8):
        for _ in range(rng.poisson(budgets[op])):
            if op == 7:
                i = rng.integers(0,len(g.output))
                j = rng.integers(0,n+1)
                g.output[i,j] = _edit(rng,g.output[i,j],scales[1] if j<n else scales[2])
            else:
                i = rng.integers(0,n)
                k = int(g.counts[i])
                if op == 0 or op == 6:
                    sd = max(1.,scales[0]/np.sqrt(k+3))
                    row = g.weights[i] if op == 0 else g.inputs[i]
                    j = rng.integers(0,k if op == 0 else 3)
                    row[j] = _edit(rng,row[j],sd)
                elif op == 1:
                    if k == upper:
                        continue
                    g.sources[i,k] = _source(rng,g.sources[i],k,n)
                    g.weights[i,k] = _initial(rng,k+4)
                    g.counts[i] += 1
                elif op == 2:
                    if k == lower:
                        continue
                    j = rng.integers(0,k)
                    g.sources[i,j] = g.sources[i,k-1]
                    g.weights[i,j] = g.weights[i,k-1]
                    g.sources[i,k-1] = -1
                    g.weights[i,k-1] = 0
                    g.counts[i] -= 1
                elif op == 3:
                    if k == n:
                        continue
                    j = rng.integers(0,k)
                    g.sources[i,j] = _source(rng,g.sources[i],k,n)
                elif op == 4:
                    g.inputs[i,3] = _edit(rng,g.inputs[i,3],scales[2])
                else:
                    g.rates[i] = _edit(rng,g.rates[i],scales[3],0)
            events[op] += 1


@nb.njit(nogil=True,cache=True)
def _simulate(g, steps, stream, state, tmp, hits, answers, trace):
    state.fill(0)
    hits.fill(0)
    mult = round(WEIGHT_UNIT*256*2**24/127)
    for t,b in enumerate(stream):
        for tick in range(steps):
            for i in range(len(state)):
                drive = np.int32(g.inputs[i,b])+np.int32(g.inputs[i,3])
                if tick == 0:
                    drive += np.int32(g.inputs[i,2])
                total = np.int32(127*drive)
                for j in range(g.counts[i]):
                    src = g.sources[i,j]
                    total = np.int32(total+np.int32(state[src])*np.int32(g.weights[i,j]))
                idx = (np.int64(total)*mult+(1<<23))>>24
                candidate = LUT[1024+min(1024,max(-1024,idx))]
                rate = np.int32(g.rates[i])
                val = (127-rate)*np.int32(state[i])+rate*np.int32(candidate)
                tmp[i] = (val+16129+63)//127-127
            state,tmp = tmp,state
            if trace is not None:
                trace[t,tick] = state
        for i in range(len(g.output)):
            if answers is None and t <= i:
                break
            total = np.int32(127*g.output[i,-1])
            for j in range(len(state)):
                total = np.int32(total+np.int32(g.output[i,j])*np.int32(state[j]))
            if answers is None:
                hits[i] += (total>0) == stream[t-i-1]
            else:
                answers[t,i] = total>0


@nb.njit(cache=True)
def _player(pool, s, steps, stream, work, hits, answers, p):
    g = Genome(pool.sources[s],pool.weights[s],pool.counts[s],pool.inputs[s],
               pool.rates[s],pool.output[s])
    if answers is None:
        _simulate(g,steps,stream,work[0],work[1],hits,None,None)
    else:
        _simulate(g,steps,stream,work[0],work[1],hits,answers[p],None)


@nb.njit(parallel=True,nogil=True,cache=True)
def _batch(pool, slots, steps, stream, work, hits, answers):
    for p in nb.prange(len(slots)):
        _player(pool,slots[p],steps[p],stream,work[p],hits[p],answers,p)


class SparseDriver:
    """Use with games.nback.depth.evaluate. Genome views expire at death."""

    def __init__(self, *, hidden=1024, depth=32, capacity=32, initial=32,
                 minimum=1, maximum=128, min_steps=1, max_steps=8,
                 mutation=Mutation(), seed=None):
        dims = (hidden,depth,capacity,initial,minimum,maximum,min_steps,max_steps)
        if (any(type(i) is not int or i<1 for i in dims)
                or not minimum<=initial<=maximum<=hidden<=32000 or min_steps>max_steps):
            raise ValueError("Invalid sparse dimensions or thinking limits")
        self.hidden,self.outputs = hidden,depth
        self.initial,self.minimum,self.maximum = initial,minimum,maximum
        self.min_steps,self.max_steps = min_steps,max_steps
        self.mutation = mutation
        self.budgets = mutation.budgets(hidden)
        self.scales = np.array([mutation.hidden_scale/WEIGHT_UNIT,
            max(1.,mutation.output_scale/WEIGHT_UNIT/np.sqrt(hidden)),
            mutation.bias_scale/WEIGHT_UNIT,mutation.leak_scale*127])
        self.rng,self.time_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
        self.steps,self.lineage,self.slots = {},{},{}
        self.free = list(reversed(range(capacity)))
        shape = (capacity,hidden)
        self.pool = Genome(np.empty((*shape,maximum),np.int16),np.empty((*shape,maximum),np.int8),
            np.empty(shape,np.int16),np.empty((*shape,4),np.int8),np.empty(shape,np.int8),
            np.empty((capacity,depth,hidden+1),np.int8))
        self.events = np.zeros((capacity,8),np.int64)
        self.work = np.empty((capacity,2,hidden),np.int8)
        self.hits = np.empty((capacity,depth),np.int32)

    def _view(self,s):
        return Genome(*(a[s] for a in self.pool))

    def genome(self,pid):
        return self._view(self.slots[pid])

    def on_birth(self,player_id,parent_id,*,mate=None,mutate=True):
        if (not self.free or player_id in self.slots or
                (mate is not None and (parent_id is None or mate==parent_id or mate not in self.slots))):
            raise ValueError("Invalid birth or full pool")
        slot = self.free[-1]
        child = self._view(slot)
        self.events[slot].fill(0)
        if parent_id is None:
            _founder(child,self.initial,self.rng)
            k = self.time_rng.integers(self.min_steps,self.max_steps+1)
        else:
            left = self.genome(parent_id)
            right = left if mate is None else self.genome(mate)
            _inherit(child,left,right,mate is not None,self.rng)
            k = self.steps[mate if mate is not None and self.time_rng.random()<.5 else parent_id]
            if mutate:
                _mutate(child,self.rng,self.budgets,self.minimum,self.scales,self.events[slot])
                if self.time_rng.random()<self.mutation.step_probability:
                    k += 1 if self.time_rng.random()<.5 else -1
        self.steps[player_id] = int(min(self.max_steps,max(self.min_steps,k)))
        self.lineage[player_id] = parent_id,mate
        self.slots[player_id] = self.free.pop()

    def on_death(self,player_id,player_performance):
        self.free.append(self.slots.pop(player_id))
        del self.steps[player_id],self.lineage[player_id]

    def _run(self,players,stream,score):
        if (stream.ndim!=1 or stream.dtype.kind not in 'iu' or np.any((stream<0)|(stream>1))
                or len(players)>len(self.work) or (score and len(stream)<=self.outputs)):
            raise ValueError("Invalid population or binary stream")
        slots = np.array([self.slots[i] for i in players],np.int64)
        steps = np.array([self.steps[i] for i in players],np.int64)
        answers = None if score else np.empty((len(players),len(stream),self.outputs),bool)
        _batch(self.pool,slots,steps,stream,self.work,self.hits,answers)
        if score:
            scores = self.hits[:len(players)]/(len(stream)-np.arange(1,self.outputs+1))
            return [fitness(row) for row in scores]
        return answers

    def predict(self,players,stream):
        return self._run(players,stream,False)

    def score_population(self,players,stream):
        return self._run(players,stream,True)



def dense_hidden(g):
    """Reconstruct a reference INT8 hidden matrix and validate edge invariants."""
    n = len(g.counts)
    h = np.zeros((n,n+4),np.int8)
    h[:,:3],h[:,-1] = g.inputs[:,:3],g.inputs[:,3]
    for i,k in enumerate(g.counts):
        src = g.sources[i,:k]
        if (not 1<=k<=g.sources.shape[1] or np.any(src<0) or np.any(src>=n)
                or len(np.unique(src))!=k):
            raise ValueError("Invalid incoming connections")
        h[i,src.astype(np.int32)+3] = g.weights[i,:k]
    return h
