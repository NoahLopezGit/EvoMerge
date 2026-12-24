"""Run a JSON-configured experiment or pilot with python -m players.nback.runs.ternary_trial."""
import argparse
import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter, strftime
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import numba as nb
from games.nback.game import Config, run_generations
from games.nback.depth import accuracy, fitness, evaluate
from players.nback.drivers.ternary import Dynamics, Budgets, TernaryDriver, replay
from players.nback.drivers.sparse import SparseDriver, Mutation
from players.nback.analysis.sparse_analysis import replay as int8_replay


@dataclass
class Trial:
    hidden: int = 128
    initial: int = 16
    minimum: int = 1
    maximum: int = 128
    fully_connected: bool = False
    min_steps: int = 1
    max_steps: int = 8
    depth: int = 32
    length: int = 256
    population: int = 25
    parents: int = 5
    crossover: float = .5
    mastery: float = .95
    generations: int = 200
    hours: float = 0
    save_every: int = 50
    workers: int = 2
    fit_streams: int = 32
    test_streams: int = 64
    test_seed: int = 927106
    ridge: float = .001
    dynamics: dict = field(default_factory=dict)
    mutation: dict = field(default_factory=dict)
    int8_mutation: dict = field(default_factory=dict)

    def driver(self, mode, seed):
        if not (0 < self.mastery <= 1 and 0 <= self.crossover <= 1 and
                self.length > self.depth and self.save_every > 0 and self.ridge > 0 and
                min(self.fit_streams,self.test_streams,self.workers)>0 and self.hours >= 0):
            raise ValueError("Invalid trial settings")
        dims = dict(hidden=self.hidden, depth=self.depth, capacity=self.population,
                    initial=self.initial, minimum=self.minimum, maximum=self.maximum,
                    min_steps=self.min_steps, max_steps=self.max_steps, seed=seed)
        if mode == "int8":
            if self.fully_connected:
                dims.update(initial=self.hidden,minimum=self.hidden,maximum=self.hidden)
            return SparseDriver(**dims,mutation=Mutation(**self.int8_mutation))
        return TernaryDriver(**dims,fully_connected=self.fully_connected,
                             dynamics=Dynamics(mode=mode,**self.dynamics),mutation=Budgets(**self.mutation))


def analyze(c, d, g, k, path):
    streams = np.random.default_rng(c.test_seed).integers(2,size=(c.fit_streams+c.test_streams,c.length))
    ternary = isinstance(d,TernaryDriver)
    if ternary:
        pairs = [replay(g,k,s,d.dynamics) for s in streams]
        y = np.stack([u for u,v in pairs])
        states = np.stack([v[:,-1] for u,v in pairs])
    else:
        y, states = int8_replay(g,k,streams)
    scores = np.array([accuracy(u,v) for u,v in zip(y[c.fit_streams:],streams[c.fit_streams:])])
    mean = scores.mean(0)
    x = states[:,c.depth:].reshape(-1,c.hidden).astype(float)/(1 if ternary else 127)
    x = np.column_stack((x,np.ones(len(x))))
    b = np.stack([streams[:,c.depth-j:c.length-j] for j in range(1,c.depth+1)],-1).reshape(-1,c.depth)
    cut = c.fit_streams*(c.length-c.depth)
    penalty = c.ridge*np.eye(c.hidden+1)
    penalty[-1,-1] = 0
    w = np.linalg.solve(x[:cut].T@x[:cut]+penalty,x[:cut].T@(2*b[:cut]-1))
    decoded = ((x[cut:]@w>0)==b[cut:]).mean(0)
    np.savetxt(path/'delays.csv',np.column_stack((np.arange(1,c.depth+1),mean,decoded)),
               delimiter=',',header='delay,accuracy,decoded',comments='')
    z = states[c.fit_streams:,c.depth:]
    edges = g.weights[g.sources>=0]
    result = dict(depth=fitness(mean,c.mastery).mastered, one=mean[0],
                  two=mean[1] if c.depth>1 else None, decoded=fitness(decoded,c.mastery).mastered,
                  steps=k, fanin=g.counts.mean(), effective=np.count_nonzero(edges)/c.hidden,
                  positive=np.mean(edges>0), negative=np.mean(edges<0),
                  active=np.mean(z!=0), dormant=int(np.sum(~np.any(z,axis=(0,1)))),
                  threshold=g.threshold.mean() if ternary else None,
                  decay=g.decay.mean() if ternary and not d.strict else None)
    if ternary:
        # Shortest observed period of the transmitted state over the final three cycles.
        cycles = []
        from players.nback.drivers.ternary import _simulate
        for symbol in (0,1):
            stream = np.full(c.length,symbol,dtype=np.int64)
            trace = np.empty((c.length,k,c.hidden),np.int8)
            work = np.empty((3,c.hidden),np.int8)
            _simulate(g,k,stream,d.strict,d.dynamics.gain,d.dynamics.pulse_gain,d.dynamics.limit,
                      work,np.zeros(c.depth,np.int32),np.empty((c.length,c.depth),bool),trace)
            a = trace[:,-1]
            cycles.append(next((j for j in range(1,len(a)//3+1)
                                if np.array_equal(a[-3*j:-j],a[-2*j:])),0))
        result.update(period_zero=cycles[0],period_one=cycles[1])
    else:
        result.update(period_zero=None,period_one=None)
    return result


def train(job):
    path,mode,seed,c = job
    path.mkdir(parents=True)
    nb.set_num_threads(c.workers)
    net,game = np.random.SeedSequence(seed).spawn(2)
    d = c.driver(mode,int(net.generate_state(1)[0]))
    cfg = Config(delay=c.depth,length=c.length,population=c.population,parents=c.parents)
    settings = asdict(c)
    settings.update(mode=mode,seed=seed,actual_bounds=[d.minimum,d.initial,d.maximum],
                    budgets=d.budgets.tolist())
    if mode != "int8":
        settings.update(dynamics=asdict(d.dynamics),mutation=asdict(d.mutation))
    else:
        settings.update(int8_mutation=asdict(d.mutation))
    (path/'config.json').write_text(json.dumps(settings,indent=2))
    def evaluator(driver,players,stream,depth):
        if c.mastery == .95:
            return evaluate(driver,players,stream,depth)
        return [fitness(accuracy(y,stream),c.mastery) for y in driver.predict(players,stream)]
    done = False
    with (path/'leaders.csv').open('w',newline='') as f:
        log = csv.writer(f)
        log.writerow('generation depth frontier mean steps fanin seconds'.split())
        start = perf_counter()
        def report(i,ranked):
            nonlocal done, final, elapsed
            elapsed = perf_counter()-start
            done = i == c.generations or (c.hours>0 and elapsed>=3600*c.hours)
            pid,best = ranked[0]
            g,k = d.genome(pid),d.steps[pid]
            log.writerow([i,*best,k,g.counts.mean(),elapsed])
            if c.hours and (i in (1,5,10) or i%25 == 0 or done):
                f.flush()
                print(f"{strftime('%Y-%m-%d %H:%M:%S')} {path.name} generation={i} "
                      f"depth={best.mastered} frontier={best.frontier:.4f} steps={k} "
                      f"gen_per_sec={i/elapsed:.3f} remaining_hours={max(0,c.hours-elapsed/3600):.3f}",
                      flush=True)
            if i==1 or i%c.save_every==0 or done:
                np.savez_compressed(path/f'leader_{i:06}.npz',**g._asdict(),steps=k)
                f.flush()
            final = i, k
        final = elapsed = None
        run_generations(d,cfg,c.generations,game,report,evaluator=evaluator,
                        crossover_rate=c.crossover,should_stop=lambda:done)
    i,k = final
    with np.load(path/f"leader_{i:06}.npz") as saved:
        g = type(d.pool)(*(saved[key] for key in d.pool._fields))
    result = dict(run=path.name,mode=mode,seed=seed,generations=i,seconds=elapsed,
                  **analyze(c,d,g,k,path))
    (path/'summary.json').write_text(json.dumps(result,indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--processes',type=int,default=3)
    args = parser.parse_args()
    plan = json.loads(args.config.read_text(encoding='utf-8-sig')) if args.config else dict(
        seeds=[41,42,43],arms={'strict':{},'accumulating':{},'int8':{}})
    jobs = []
    for seed in plan['seeds']:
        for name,overrides in plan['arms'].items():
            settings = dict(plan.get('defaults',{}))
            for key,value in overrides.items():
                settings[key] = {**settings.get(key,{}),**value} if isinstance(value,dict) else value
            mode = settings.pop('mode',name)
            jobs.append((args.root/f'{name}_{seed}',mode,seed,Trial(**settings)))
    args.root.mkdir(parents=True)
    (args.root/'plan.json').write_text(json.dumps(plan,indent=2))
    if sys.platform == 'win32' and any(job[-1].hours for job in jobs):
        import ctypes
        if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
            print('Could not prevent idle sleep', flush=True)
    with ProcessPoolExecutor(args.processes) as pool, (args.root/'summary.csv').open('w',newline='') as f:
        for i,row in enumerate(pool.map(train,jobs)):
            if i==0:
                writer = csv.DictWriter(f,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row['run'],row['depth'],row['two'],row['decoded'],flush=True)


if __name__ == '__main__':
    main()

