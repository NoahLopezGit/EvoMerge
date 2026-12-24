from players.nback.runs.matched import *
from players.nback.drivers.driver import ThinkingDriver
from players.nback.analysis.matched_test import data
from players.nback.drivers.int8_driver import Int8Driver
from games.nback.depth import fitness,accuracy

def delayed():
    with (root/'single.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['delay','seed','steps','original','new'])
        for p in sorted((root.parent/'long_delay').glob('*/leader.json')):
            m=json.loads(p.read_text())
            d=ThinkingDriver(hidden=m['hidden'],seed=m['seed'])
            d.on_birth(0,None)
            n=d.hidden
            d._matrices[0]=(np.asarray(m['weights'][:n]),np.asarray(m['weights'][n:]))
            d.update_rates[0]=np.array(m['update_rates'])
            d.steps[0]=m['steps']
            # Replay independent streams as a batch.
            rates=d.update_rates[0]
            h,o=d._matrices[0]
            z=data[32:]
            x=np.zeros((len(z),n+4))
            x[:,-1]=1
            a=x[:,3:-1]
            y=np.empty_like(z)
            for i,s in enumerate(z.T):
                x[np.arange(len(z)),s]=1
                for j in range(m['steps']):
                    x[:,2]=j==0
                    a[:]=(1-rates)*a+rates*np.tanh(x@h.T)
                x[:,:2]=0
                y[:,i]=(x[:,3:]@o.T).argmax(axis=1)
            lag=m['delay']
            out.writerow([lag,m['seed'],m['steps'],m['test_accuracy'],(y[:,lag:]==z[:,:-lag]).mean()])

def bench():
    nb.set_num_threads(4)
    with ThreadPoolExecutor(4) as pool,(root/'speed.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['arm','ticks','repeat','ms_per_gen','score_ms'])
        for rep in range(4):
            jobs=[(a,k) for a in arms+['portable'] for k in ticks]
            np.random.default_rng(8201+rep).shuffle(jobs)
            for name,k in jobs:
                d,game=driver('int8' if name=='portable' else name,k,8100+rep,pool,4)
                if name=='portable':
                    d=Int8Driver(hidden=128,executor=pool,seed=int(np.random.SeedSequence(8100+rep).spawn(2)[0].generate_state(1)[0]),steps=k)
                times=[]
                def report(i,ranked):
                    if i==2:

                        ids=[p for p,s in ranked]
                        stream=data[0]
                        y=d.predict(ids,stream)
                        assert [fitness(accuracy(x,stream)) for x in y]==evaluate(d,ids,stream,32)
                        start=time.perf_counter()
                        for j in range(3):
                            evaluate(d,ids,data[j+1],32)
                        times.extend([(time.perf_counter()-start)/3,time.perf_counter()])
                run_generations(d,cfg,7,game,report,evaluator=evaluate,crossover_rate=.5)
                w.writerow([name,k,rep,1000*(time.perf_counter()-times[1])/5,1000*times[0]])
                f.flush()
            print('finished repeat',rep,flush=True)

if __name__=='__main__':
    delayed()
    bench()

