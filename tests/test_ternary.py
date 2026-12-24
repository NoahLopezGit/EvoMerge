import unittest
import numpy as np
try:
    import numba
except ImportError:
    numba = None

if numba:
    from players.nback.drivers.ternary import Dynamics, Budgets, TernaryDriver, replay
    from games.nback.depth import accuracy, fitness


def reference(g, stream, k, d):
    n = len(g.bias)
    w = np.zeros((n,n),int)
    for i,j in enumerate(g.counts):
        w[i,g.sources[i,:j]] = g.weights[i,:j]
    a = np.zeros(n,int)
    v = np.zeros(n,int)
    trace, out = [], []
    for b in stream:
        ticks = []
        for t in range(k):
            u = w@a + d.gain*g.inputs[:,b].astype(int) + g.bias
            if t == 0:
                u += d.pulse_gain*g.inputs[:,2].astype(int)
            if d.mode == 'accumulating':
                v = np.clip(np.sign(v)*np.maximum(0,np.abs(v)-g.decay)+u,-d.limit,d.limit)
                u = v
            a = np.sign(u)*(np.abs(u)>=g.threshold)
            ticks.append(a)
        trace.append(ticks)
        out.append(g.output[:,:-1]@a+g.output[:,-1]>0)
    return np.array(out),np.array(trace)


@unittest.skipUnless(numba, "Numba required")
class TestTernary(unittest.TestCase):
    def test_reference_and_reset(self):
        x = np.random.default_rng(7).integers(2,size=41)
        for mode in ('accumulating','strict'):
            for full in (False,True):
                d = Dynamics(mode=mode,limit=7,gain=3,pulse_gain=5)
                driver = TernaryDriver(hidden=17, initial=6, depth=4, capacity=8,
                                       fully_connected=full, seed=5, dynamics=d)
                for i in range(8):
                    driver.on_birth(i,None if i<2 else i-1,mate=0 if i>=2 else None)
                    driver.steps[i] = i+1
                pred = driver.predict(range(8),x)
                scores = driver.score_population(range(8),x)
                for i in range(8):
                    g = driver.genome(i)
                    y,z = reference(g,x,i+1,d)
                    actual,trace = replay(g,i+1,x,d)
                    np.testing.assert_array_equal(y,actual)
                    np.testing.assert_array_equal(z,trace)
                    np.testing.assert_array_equal(pred[i],y)
                    self.assertEqual(fitness(accuracy(y,x)),scores[i])
                    if full:
                        self.assertTrue(np.all(g.counts==17))
                np.testing.assert_array_equal(driver.predict(range(8),x),pred)

    def test_connectivity_and_survival(self):
        for n in (8,9):
            driver = TernaryDriver(hidden=n,initial=n,minimum=2,maximum=n,seed=4,
                capacity=3,mutation=Budgets(add=80,remove=80,rewire=80,exponent=0))
            driver.on_birth(0,None)
            driver.on_birth(1,None)
            frozen = [a.copy() for a in driver.genome(0)]
            for i in range(2,32):
                driver.on_birth(i,i-1,mate=0)
                driver.on_death(i-1,None)
                g = driver.genome(i)
                self.assertTrue(np.isin(g.weights,[-1,0,1]).all())
                for row,k in zip(g.sources,g.counts):
                    self.assertTrue(2<=k<=n)
                    self.assertEqual(len(set(row[:k])),k)
                    self.assertTrue(np.all((row[:k]>=0)&(row[:k]<n)))
                    self.assertTrue(np.all(row[k:]==-1))
            for a,b in zip(frozen,driver.genome(0)):
                np.testing.assert_array_equal(a,b)

    def test_inheritance_and_validation(self):
        driver = TernaryDriver(hidden=8,initial=3,seed=99,capacity=3)
        driver.on_birth(0,None)
        driver.on_birth(1,None)
        driver.on_birth(2,0,mate=1,mutate=False)
        for i in range(8):
            self.assertTrue(any(all(np.array_equal(a[i],b[i]) for a,b in
                zip(driver.genome(2)[:-1],driver.genome(p)[:-1])) for p in (0,1)))
        with self.assertRaises(ValueError):
            driver.predict([0],[2])
        with self.assertRaises(ValueError):
            Dynamics(threshold_start=(0,2))
        with self.assertRaises(ValueError):
            TernaryDriver(mutation=Budgets(output=-1))
