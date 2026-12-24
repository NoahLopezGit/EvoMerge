"""Pooled AVX-VNNI INT8 training with fused scoring and compiled population evaluation."""
import numpy as np
import numba as nb
from llvmlite import ir
from numba.extending import intrinsic
from games.nback.depth import Fitness, fitness, accuracy
from players.nback.drivers.int8_fast import Fast128, SUPPORTED
from players.nback.drivers.int8_blocks import simulate
from players.nback.drivers.int8_driver import LUT, WEIGHT_UNIT


@nb.njit
def _inherit(h, o, r, slot, parent, mate, hm, om):
    for i in range(len(h[slot])):
        src = mate if mate >= 0 and hm[i] else parent
        r[slot,i] = r[src,i]
        for j in range(h.shape[2]):
            h[slot,i,j] = h[src,i,j]
    for i in range(len(o[slot])):
        src = mate if mate >= 0 and om[i] else parent
        for j in range(o.shape[2]):
            o[slot,i,j] = o[src,i,j]


@nb.njit
def _apply(flat, idx, noise, low):
    for j in range(len(idx)):
        i = idx[j]
        delta = np.rint(noise[j])
        flat[i] = min(127, max(low, flat[i]+delta))


@intrinsic
def _claim(typingctx, counter):
    """One relaxed fetch-add per player for dynamic scheduling across unlike cores."""
    if counter != nb.types.int64[::1]:
        raise TypeError("Expected contiguous int64 counter")

    def generate(context, builder, sig, args):
        ptr = context.make_array(sig.args[0])(context, builder, value=args[0]).data
        return builder.atomic_rmw('add', ptr, ir.Constant(ir.IntType(64), 1), 'monotonic')
    return nb.types.int64(counter), generate


@nb.njit(parallel=True, nogil=True)
def _population(h, o, r, order, steps, stream, mult, lut, scores, depths,
                counter, counts, states, drives, biases, temps, packed):
    for worker in nb.prange(len(states)):
        _worker(worker,h,o,r,order,steps,stream,mult,lut,scores,depths,
                counter,counts,states,drives,biases,temps,packed)


@nb.njit(nogil=True)
def _worker(worker,h,o,r,order,steps,stream,mult,lut,scores,depths,
            counter,counts,states,drives,biases,temps,packed):
    # A 32-byte-wide state can have trailing cache-line padding in the
    # parent array. Each individual row is contiguous and needs no copy.
    state = np.ascontiguousarray(states[worker])
    while True:
        i = _claim(counter)
        if i >= len(order):
            break
        slot = order[i]
        hits = counts[worker]
        hits.fill(0)
        simulate(h[slot], o[slot], r[slot], steps[i], stream, None, mult, lut,
                     hits, state, drives[worker], biases[worker], temps[worker], packed[worker])
        depth = 0
        for j in range(len(hits)):
            value = hits[j] / (len(stream)-j-1)
            scores[i,j] = value
            if depth == j and value >= .95:
                depth += 1
        depths[i] = depth


class VnniDriver(Fast128):
    """Views of live genomes are valid only until that player's death."""

    def __init__(self, *, capacity, workers=None, **kwargs):
        super().__init__(**kwargs)
        n = self.hidden
        if n % 32 or capacity < 1:
            raise ValueError("Expected a multiple of 32 hidden units and positive capacity")
        self.workers = nb.get_num_threads() if workers is None else workers
        if not 1 <= self.workers <= nb.config.NUMBA_NUM_THREADS:
            raise ValueError("Invalid worker count")
        self.slots = {}
        self.free = list(reversed(range(capacity)))
        self.h = np.empty((capacity,n,n+4),np.int8)
        self.o = np.empty((capacity,self.outputs,n+1),np.int8)
        self.r = np.empty((capacity,n),np.int8)
        self.order = np.empty(capacity,np.int64)
        self.budgets = np.empty(capacity,np.int64)
        self.scores = np.empty((capacity,self.outputs))
        self.depths = np.empty(capacity,np.int64)
        self.counter = np.zeros(1,np.int64)
        # Keep per-worker writes on separate cache lines.
        def scratch(*shape, dtype=np.int32):
            size = int(np.prod(shape))*np.dtype(dtype).itemsize
            stride = (size+63)//64*64
            raw = np.empty(stride*self.workers+63,np.uint8)
            offset = -raw.ctypes.data % 64
            return np.ndarray((self.workers,*shape),dtype,buffer=raw,offset=offset,
                              strides=(stride,*raw[:size].view(dtype).reshape(shape).strides))

        self.work = (scratch(self.outputs),
                     scratch(n,dtype=np.uint8),
                     scratch(4,n),
                     scratch(self.outputs),
                     scratch(max(n,32*((self.outputs+31)//32))),
                     scratch(n//32+(self.outputs+31)//32,32*n,dtype=np.int8))
        self.work[-1].fill(0)
        self.empty = np.empty(0,bool)

    def _mutate(self, array, rate=False):
        # Keep NumPy's exact RNG calls and order for seeded replay.
        count = self.rng.binomial(array.size,self.mutation_rate)
        if count:
            idx = self.rng.choice(array.size,count,replace=False)
            scale = self.mutation_scale*(127 if rate else 1/WEIGHT_UNIT)
            noise = self.rng.normal(0,scale,count)
            _apply(array.reshape(-1),idx,noise,0 if rate else -127)

    def on_birth(self, player_id, parent_id, *, mutate=True, mate=None):
        if player_id in self.steps or (mate is not None and
                (parent_id is None or mate == parent_id or mate not in self.steps)):
            raise ValueError("Invalid player or mate")
        if not self.free:
            raise ValueError("Population pool full")
        s = self.free[-1]
        h,o,r = self.h[s],self.o[s],self.r[s]
        if parent_id is None:
            super().on_birth(player_id,None,mutate=mutate)
            h[:],o[:] = self._matrices[player_id]
            r[:] = self.update_rates[player_id]
        else:
            k = self.steps[parent_id]
            hm = om = self.empty
            if mate is not None:
                hm = self.rng.random(self.hidden)<.5
                om = self.rng.random(self.outputs)<.5
                if self.rng.random()<.5:
                    k = self.steps[mate]
            _inherit(self.h,self.o,self.r,s,self.slots[parent_id],self.slots.get(mate,-1),hm,om)
            if mutate:
                self._mutate(h)
                self._mutate(o)
                self._mutate(r,True)
                if self.fixed is None and self.rng.random()<.05:
                    k = max(1,min(8,k+int(self.rng.choice((-1,1)))))
            self.steps[player_id] = k
            self.lineage[player_id] = parent_id,mate
        self.slots[player_id] = self.free.pop()
        self._matrices[player_id] = h,o
        self.update_rates[player_id] = r

    def on_death(self, player_id, player_performance):
        super().on_death(player_id,player_performance)
        self.free.append(self.slots.pop(player_id))

    def score_population(self, players, stream):
        if not SUPPORTED:
            return [fitness(row) for row in accuracy(self.predict(players,stream),stream)]
        if (stream.ndim != 1 or stream.dtype.kind not in 'iu' or len(stream)<=self.outputs
                or np.any((stream<0)|(stream>1)) or len(players)>len(self.order)):
            raise ValueError("Invalid population or binary stream")
        n = len(players)
        ids = np.arange(n)
        if self.fixed is None and n:
            # Start expensive players first to minimize the tail of each generation.
            ids[:] = sorted(ids, key=lambda i:self.steps[players[i]], reverse=True)
        self.counter[0] = 0
        for j,i in enumerate(ids):
            self.order[j] = self.slots[players[i]]
            self.budgets[j] = self.steps[players[i]]
        args = (self.h,self.o,self.r,self.order[:n],self.budgets[:n],stream,
                self.mult,LUT,self.scores,self.depths,self.counter,*self.work)
        if self.executor is not None:
            # Submit once per worker. Each native call claims players until done.
            for _ in self.executor.map(lambda j: _worker(j,*args),range(self.workers)):
                pass
        else:
            previous = nb.get_num_threads()
            try:
                nb.set_num_threads(self.workers)
                _population(*args)
            finally:
                nb.set_num_threads(previous)
        # NumPy uses pairwise reduction here. Preserve its exact tie breaking.
        means = self.scores[:n].mean(axis=1)
        results = [None]*n
        for j,i in enumerate(ids):
            depth = int(self.depths[j])
            frontier = float(self.scores[j,depth]) if depth < self.outputs else 1.
            results[i] = Fitness(depth, frontier, float(means[j]))
        return results


    def predict(self, players, stream):
        if not SUPPORTED:
            return super().predict(players, stream)
        if stream.ndim != 1 or stream.dtype.kind not in 'iu' or np.any((stream<0)|(stream>1)):
            raise ValueError("Expected binary integer stream")
        answers = np.empty((len(players), len(stream), self.outputs), bool)

        def batch(worker):
            buffers = tuple(a[worker] for a in self.work)
            for i in range(worker, len(players), jobs):
                pid = players[i]
                simulate(*self._matrices[pid], self.update_rates[pid], self.steps[pid],
                         stream, answers[i], self.mult, LUT, *buffers)
        jobs = min(self.workers, len(players)) if self.executor is not None else 1
        for _ in (map if self.executor is None else self.executor.map)(batch, range(jobs)):
            pass
        return answers


class Pooled128(VnniDriver):
    """Compatibility name for earlier 128-unit training scripts."""
