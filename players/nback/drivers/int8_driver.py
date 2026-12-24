"""Native signed-byte genomes and recurrent state for simultaneous binary recall."""
import numpy as np
from numba import njit

@njit(nogil=True, cache=True)
def quant(h,o,r,k,stream,answers,mult,lut,trace=None):
    n=len(r)
    x=np.zeros(n+4,np.int8)
    x[-1]=127
    tmp=np.empty(n,np.int8)
    for t,b in enumerate(stream):
        x[b]=127
        for tick in range(k):
            x[2]=127 if tick==0 else 0
            for i in range(n):
                total=np.int32(0)
                for j in range(n+4):
                    total=np.int32(total+np.int32(x[j])*np.int32(h[i,j]))
                idx=(total*mult[i]+(1<<23))>>24
                tmp[i]=lut[1024+min(1024,max(-1024,idx))]
            for i in range(n):
                val=(127-np.int32(r[i]))*np.int32(x[i+3])+np.int32(r[i])*np.int32(tmp[i])
                x[i+3]=(val+16129+63)//127-127
        if trace is not None:
            trace[t] = x[3:-1]
        x[b]=0
        for i in range(len(o)):
            total=np.int32(0)
            for j in range(n+1):
                total=np.int32(total+np.int32(x[j+3])*np.int32(o[i,j]))
            answers[t,i]=total>0

LUT = np.rint(127*np.tanh(np.arange(-1024, 1025)/256)).astype(np.int8)
WEIGHT_UNIT = 1/64


class Int8Driver:
    """Weights in units of 1/64. States and rates in units of 1/127."""

    def __init__(self, depth=32, *, hidden=128, seed=None, executor=None, steps=None,
                 mutation_rate=.001, mutation_scale=.3):
        if not 1 <= hidden <= 32000 or depth < 1 or steps not in (None, *range(1, 9)):
            raise ValueError("Invalid network dimensions or steps")
        if not 0 <= mutation_rate <= 1 or mutation_scale < 0:
            raise ValueError("Invalid mutation parameters")
        self.hidden, self.outputs, self.executor = hidden, depth, executor
        self.fixed = steps
        self.rng = np.random.default_rng(seed)
        self.mutation_rate, self.mutation_scale = mutation_rate, mutation_scale
        self.mult = np.full(hidden, round(WEIGHT_UNIT*256*2**24/127), np.int64)
        self._matrices, self.update_rates, self.steps, self.lineage = {}, {}, {}, {}

    def _mutate(self, array, rate=False):
        flat = array.reshape(-1)
        # Binomial count and uniform subset give independent mutation masks.
        count = self.rng.binomial(flat.size, self.mutation_rate)
        if count:
            idx = self.rng.choice(flat.size, count, replace=False)
            scale = self.mutation_scale * (127 if rate else 1/WEIGHT_UNIT)
            delta = np.rint(self.rng.normal(0, scale, count))
            flat[idx] = np.clip(flat[idx] + delta, 0 if rate else -127, 127)

    def on_birth(self, player_id, parent_id, *, mutate=True, mate=None):
        if player_id in self.steps or (mate is not None and
                (parent_id is None or mate == parent_id or mate not in self.steps)):
            raise ValueError("Invalid player or mate")
        rng, n = self.rng, self.hidden
        if parent_id is None:
            def weights(rows, cols):
                bound = np.sqrt(3/(cols-1))/WEIGHT_UNIT
                return np.rint(rng.uniform(-bound, bound, (rows, cols))).astype(np.int8)
            h, o = weights(n, n+4), weights(self.outputs, n+1)
            r = rng.integers(0, 128, n, dtype=np.int8)
            k = self.fixed or int(rng.integers(1, 9))
        else:
            h, o = (a.copy() for a in self._matrices[parent_id])
            r, k = self.update_rates[parent_id].copy(), self.steps[parent_id]
            if mate is not None:
                mh, mo = self._matrices[mate]
                mask = rng.random(n) < .5
                h[mask], r[mask] = mh[mask], self.update_rates[mate][mask]
                mask = rng.random(self.outputs) < .5
                o[mask] = mo[mask]
                if rng.random() < .5:
                    k = self.steps[mate]
            if mutate:
                self._mutate(h)
                self._mutate(o)
                self._mutate(r, True)
                if self.fixed is None and rng.random() < .05:
                    k = max(1, min(8, k + int(rng.choice((-1, 1)))))
        self._matrices[player_id] = h, o
        self.update_rates[player_id], self.steps[player_id] = r, k
        self.lineage[player_id] = parent_id, mate

    def on_death(self, player_id, player_performance):
        for store in (self._matrices, self.steps, self.update_rates, self.lineage):
            del store[player_id]

    def predict(self, players, stream):
        if stream.ndim != 1 or stream.dtype.kind not in 'iu' or np.any((stream<0)|(stream>1)):
            raise ValueError("Expected binary integer stream")
        answers = np.empty((len(players), len(stream), self.outputs), bool)

        def run(pair):
            i, pid = pair
            quant(*self._matrices[pid], self.update_rates[pid], self.steps[pid],
                  stream, answers[i], self.mult, LUT)

        for _ in (map if self.executor is None else self.executor.map)(run, enumerate(players)):
            pass
        return answers
