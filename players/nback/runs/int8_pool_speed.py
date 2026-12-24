"""Paired 128-neuron timing, with identical ranking checks for all INT8 runs."""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from games.nback.depth import evaluate
from games.nback.game import Config, run_generations
from players.nback.drivers.depth import DepthDriver
from players.nback.drivers.int8_pool import Pooled128, Fast128, SUPPORTED, nb
from players.nback.drivers.int8_driver import Int8Driver


def measure(cls, workers, seed, generations, population=64):
    cfg = Config(delay=32, length=256, population=population, parents=12 if population==64 else 40)
    net, game = np.random.SeedSequence(seed).spawn(2)
    with ThreadPoolExecutor(workers) as pool:
        extra = dict(capacity=population,workers=workers) if cls is Pooled128 else {}
        d = cls(seed=int(net.generate_state(1)[0]), executor=pool, steps=4, **extra)
        rankings, stamps, evaluations = [], [], []
        def score(*args):
            t = perf_counter()
            value = evaluate(*args)
            evaluations.append(perf_counter()-t)
            return value
        def report(g, ranked):
            rankings.append(ranked)
            stamps.append(perf_counter())
        run_generations(d,cfg,generations+2,game,report,evaluator=score,crossover_rate=.5)
        # Ignore founders and first reproduction to exclude compilation.
        ms = 1000*(stamps[-1]-stamps[1])/generations
        return rankings, ms, 1000*np.mean(evaluations[2:])


def main():
    if not SUPPORTED:
        raise SystemExit("This benchmark needs AVX-VNNI")
    root = Path('data/nback/int8_native')
    root.mkdir(exist_ok=True,parents=True)
    with (root/'pool_threads.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('stage population driver workers seed generations total_ms evaluate_ms'.split())
        def bench(stage, configs, repeats, gens, pop):
            times = {key:[] for key in configs}
            for i in range(repeats):
                seed = (701 if stage=='sweep' else 811)+i
                reference = None
                rotate = configs[i%len(configs):]+configs[:i%len(configs)]
                for cls,w in rotate:
                    ranks,ms,ev = measure(cls,w,seed,gens,pop)
                    if cls is not DepthDriver:
                        if reference is None:
                            reference = ranks
                        assert ranks == reference, (stage,seed,cls,w)
                    times[cls,w].append(ms)
                    writer.writerow([stage,pop,cls.__name__,w,seed,gens,ms,ev])
                    f.flush()
            for (cls,w),v in times.items():
                print(stage,pop,cls.__name__,w,'median',round(np.median(v),3),flush=True)
            return min(times,key=lambda k:np.median(times[k]))
        options = [(Pooled128,w) for w in (4,6,8,12,16) if w<=nb.config.NUMBA_NUM_THREADS]
        best = bench('sweep',options,5,10,64)
        configs = list(dict.fromkeys([(DepthDriver,4),(Int8Driver,4),(Fast128,4),(Pooled128,4),
                                      best,(DepthDriver,best[1]),(Fast128,best[1])]))
        bench('paired',configs,len(configs),15,64)
        bench('large', [c for c in configs if c[0] is not Int8Driver], 4, 8, 200)


if __name__=='__main__':
    main()
