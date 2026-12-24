"""Time matched generations, excluding compilation and the founder generation."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from games.nback.depth import accuracy, fitness
from games.nback.game import Config, run_generations
from players.nback.drivers.depth import DepthDriver
from players.nback.drivers.int8_fast import Fast128, Int8Driver, SUPPORTED


def measure(pool, cls, seed):
    net, game = np.random.SeedSequence(seed).spawn(2)
    d = cls(hidden=128, seed=int(net.generate_state(1)[0]), steps=4, executor=pool)
    config = Config(delay=32, length=256, population=64, parents=12)
    timing, results = [], []
    def evaluate(driver, players, stream, delay):
        start = perf_counter()
        predictions = driver.predict(players, stream)
        mid = perf_counter()
        scores = [fitness(a) for a in accuracy(predictions, stream)]
        timing.append((mid-start,perf_counter()-mid))
        return scores
    def report(g, ranked):
        results.append((perf_counter(), ranked))
    run_generations(d,config,16,game,report,evaluator=evaluate,crossover_rate=.5)
    elapsed = (results[-1][0]-results[0][0])*1000/15
    predict, score = np.mean(timing[1:],axis=0)*1000
    return [elapsed,predict,score,elapsed-predict-score], [r for _,r in results]


if __name__=='__main__':
    if not SUPPORTED:
        raise SystemExit('This benchmark needs AVX-VNNI')
    path = Path('data/nback/int8_native/speed.csv')
    path.parent.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(4) as pool, path.open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow('seed driver total_ms predict_ms score_ms other_ms'.split())
        samples = {c:[] for c in (DepthDriver, Int8Driver, Fast128)}
        for i in range(6):
            classes = list(samples)
            classes = classes[i%3:]+classes[:i%3]
            ranks = {}
            for cls in classes[::(-1)**i]:
                values, ranks[cls] = measure(pool,cls,811+i)
                w.writerow([811+i,cls.__name__,*values])
                samples[cls].append(values)
            assert ranks[Int8Driver]==ranks[Fast128]
        for cls,values in samples.items():
            print(cls.__name__,np.mean(values,axis=0),np.median(values,axis=0))
