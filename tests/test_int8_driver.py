import unittest
from concurrent.futures import ThreadPoolExecutor
import numpy as np
try:
    import numba
except ImportError:
    numba = None


@unittest.skipUnless(numba, "INT8 driver requires Numba")
class IntegerTests(unittest.TestCase):
    def setUp(self):
        from players.nback.drivers.int8_driver import Int8Driver
        self.driver = Int8Driver(seed=42, hidden=128, steps=4)
        for pid in (0, 1):
            self.driver.on_birth(pid, None)

    def test_crossover(self):
        d = self.driver
        d.on_birth(2, 0, mate=1, mutate=False)
        rows = [np.column_stack([d._matrices[p][0],d.update_rates[p]]) for p in range(3)]
        for matrices in (rows, [d._matrices[p][1] for p in range(3)]):
            src = [np.all(m==matrices[2],axis=1) for m in matrices[:2]]
            self.assertTrue(np.all(src[0]|src[1]))
            self.assertTrue(all(m.any() for m in src))
        d.on_death(2, None)
        self.assertNotIn(2, d.steps)

    def test_mutations_do_not_wrap_or_change_parent(self):
        d = self.driver
        d.mutation_rate = 1.
        d._matrices[0][0].fill(127)
        d.on_birth(2, 0)
        self.assertTrue((d._matrices[0][0]==127).all())
        self.assertGreater(d._matrices[2][0].min(), 0)
        self.assertTrue((d.update_rates[2]>=0).all())
        self.assertEqual(d.steps[2],4)

    def test_reference_and_reset(self):
        d = self.driver
        stream = np.random.default_rng(34).integers(2,size=256)
        h, o = d._matrices[0]
        h[:2] = 127
        r = d.update_rates[0].astype(np.int64)
        r[:2] = [0,127]
        d.update_rates[0][:] = r
        states = np.zeros(128, np.int64)
        expected = []
        for b in stream:
            for j in range(4):
                x = np.r_[127*(1-b),127*b,127*(j==0),states,127]
                idx = np.floor((h@x)*d.mult/2**24+.5).clip(-1024,1024)
                candidate = np.rint(127*np.tanh(idx/256))
                states = np.rint(states + r/127*(candidate-states)).astype(np.int64)
            expected.append(o@np.r_[states,127]>0)
        np.testing.assert_array_equal(d.predict([0],stream)[0],expected)
        with ThreadPoolExecutor(2) as d.executor:
            np.testing.assert_array_equal(d.predict([1,0],stream)[1],expected)
        with self.assertRaises(ValueError):
            d.predict([0],np.array([-1]))

    def test_vnni_predictions(self):
        from players.nback.drivers.int8_fast import Fast128, Int8Driver, SUPPORTED
        if not SUPPORTED:
            self.skipTest("No AVX-VNNI")
        rng = np.random.default_rng(9)
        d = Fast128(seed=21)
        for pid in range(8):
            d.on_birth(pid,None)
            d.steps[pid] = pid+1
            if pid % 2:
                for w in d._matrices[pid]:
                    w[:] = rng.integers(-127,128,w.shape)
                d.update_rates[pid][:2] = [0,127]
        stream = rng.integers(2,size=256)
        np.testing.assert_array_equal(d.predict(range(8),stream),
                                      Int8Driver.predict(d,range(8),stream))
        other = Fast128(hidden=264,seed=21)
        other.on_birth(0,None)
        np.testing.assert_array_equal(other.predict([0],stream),
                                      Int8Driver.predict(other,[0],stream))
    def test_pooled_evolution(self):
        from players.nback.drivers.int8_pool import Pooled128
        from players.nback.drivers.int8_driver import Int8Driver
        from games.nback.depth import evaluate
        from games.nback.game import Config, run_generations

        def evolve(driver):
            history = []
            def capture(g, ranked):
                snapshots = []
                for pid,score in ranked:
                    snapshots.append((pid,score,driver.lineage[pid],driver.steps[pid],
                        *(a.tobytes() for a in (*driver._matrices[pid],driver.update_rates[pid]))))
                history.append(snapshots)
            run_generations(driver, Config(delay=7,length=45,population=13,parents=4),
                            8,17,capture,evaluator=evaluate,crossover_rate=.5)
            return history
        kwargs = dict(depth=7,seed=30,mutation_rate=.03)
        d = Pooled128(capacity=13,workers=min(2,numba.config.NUMBA_NUM_THREADS),**kwargs)
        old = numba.get_num_threads()
        self.assertEqual(evolve(Int8Driver(**kwargs)),evolve(d))
        self.assertEqual(len(d.free),13)
        self.assertEqual(old,numba.get_num_threads())
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(evolve(Int8Driver(**kwargs)),evolve(Pooled128(
                capacity=13,workers=min(2,numba.config.NUMBA_NUM_THREADS),executor=pool,**kwargs)))

    def test_pool_capacity_and_fused_scores(self):
        from players.nback.drivers.int8_pool import Pooled128
        from games.nback.depth import accuracy,fitness
        d = Pooled128(capacity=8,seed=42,workers=1)
        for i in range(8):
            d.on_birth(i,None)
            d.steps[i] = i+1
        with self.assertRaises(ValueError):
            d.on_birth(8,0)
        for x in (np.zeros(33,dtype=int), np.ones(256,dtype=int),
                  np.random.default_rng(34).integers(2,size=256)):
            expected = [fitness(row) for row in accuracy(d.predict(range(8),x),x)]
            self.assertEqual(expected,d.score_population(range(8),x))
        with self.assertRaises(ValueError):
            d.score_population([0],np.full(256,2))
        with self.assertRaises(ValueError):
            d.score_population([0],np.zeros(32,dtype=int))

    def test_aligned_widths(self):
        from players.nback.drivers.int8_pool import VnniDriver
        from players.nback.drivers.int8_driver import Int8Driver
        from games.nback.depth import accuracy, fitness
        rng = np.random.default_rng(19)
        stream = rng.integers(2, size=65)
        with self.assertRaises(ValueError):
            VnniDriver(capacity=3, hidden=264)
        with ThreadPoolExecutor(2) as pool:
            for width in (32, 96, 128, 256, 512, 1024, 2048):
                with self.subTest(width=width):
                    opts = dict(hidden=width, seed=18, depth=35, steps=2)
                    d = VnniDriver(capacity=3, workers=min(2, numba.config.NUMBA_NUM_THREADS),
                                   executor=pool, **opts)
                    ref = Int8Driver(**opts)
                    for net in (d,ref):
                        net.on_birth(0,None)
                        net.on_birth(1,None)
                        net.on_birth(2,0,mate=1)
                    ids = [2,0,1]
                    for arr in d.work:
                        self.assertEqual(arr.ctypes.data % 64,0)
                        self.assertEqual(arr.strides[0] % 64,0)
                    for a,b in zip(d._matrices[2],ref._matrices[2]):
                        np.testing.assert_array_equal(a,b)
                    y = ref.predict(ids,stream)
                    np.testing.assert_array_equal(d.predict(ids,stream),y)
                    self.assertEqual(d.score_population(ids,stream),
                                     [fitness(row) for row in accuracy(y,stream)])
    def test_adaptive_rate(self):
        from players.nback.drivers.adaptive import AdaptiveVnni
        d = AdaptiveVnni(seed=70, hidden=128, capacity=4, workers=1)
        d.on_birth(0,None)
        d.on_birth(1,None)
        self.assertEqual(d.size,21152)
        self.assertEqual(d.mutation_budgets[0],20.)
        d.mutation_budgets.update({0:5.,1:80.})
        d.on_birth(2,0,mate=1,mutate=False)
        self.assertEqual(d.mutation_budgets[2],20.)
        self.assertEqual(d.changes[2],0)
        z = np.random.default_rng(np.random.SeedSequence(70).spawn(1)[0]).normal(0,.2)
        d.on_birth(3,2)
        self.assertAlmostEqual(d.mutation_budgets[3],20*np.exp(z))
        actual = sum(np.count_nonzero(a!=b) for a,b in zip(
            (*d._matrices[3],d.update_rates[3]),(*d._matrices[2],d.update_rates[2])))
        self.assertEqual(actual,d.changes[3])
        d.on_death(3,None)
        self.assertNotIn(3,d.mutation_budgets)
        self.assertNotIn(3,d.changes)

    def test_fixed_control_matches_original(self):
        from players.nback.drivers.adaptive import AdaptiveVnni
        from players.nback.drivers.int8_pool import VnniDriver
        opts = dict(hidden=128,seed=51,capacity=8,workers=1)
        a = AdaptiveVnni(**opts,adaptive=False)
        b = VnniDriver(**opts,mutation_rate=20/21152)
        for d in (a,b):
            d.on_birth(0,None)
            d.on_birth(1,None)
            for i in range(2,8):
                d.on_birth(i,i-1,mate=0 if i%2 else None)
        for attr in ('h','o','r'):
            np.testing.assert_array_equal(getattr(a,attr),getattr(b,attr))
        self.assertEqual(a.steps,b.steps)
        self.assertEqual(set(a.mutation_budgets.values()),{20.})

    def test_independent_scale_inheritance(self):
        from players.nback.runs.scales1024 import ScaleStrategy, BOUNDS, SIGMA
        from players.nback.runs.rates1024 import Strategy
        options = dict(seed=127, hidden=128, capacity=5, workers=1, steps=4)
        d = ScaleStrategy(**options)
        control = Strategy('D', **options)
        for net in (d, control):
            net.on_birth(0, None)
            net.on_birth(1, None)
            net.on_birth(2, 0, mate=1)
        np.testing.assert_array_equal(d.parts[2],control.parts[2])
        np.testing.assert_array_equal(d.scales[0],[.3,.3])
        rng = np.random.default_rng(np.random.SeedSequence(127).spawn(2)[1])
        np.testing.assert_allclose(d.scales[2], .3*np.exp(rng.normal(0,SIGMA,2)))
        self.assertEqual(d.mutation_scale,.3)
        d.scales[0][:] = [.04,.64]
        d.scales[1][:] = [.16,.16]
        d.on_birth(3,0,mate=1,mutate=False)
        np.testing.assert_allclose(d.scales[3],[.08,.32])
        d.scales[3][:] = BOUNDS
        d.on_birth(4,3)
        np.testing.assert_allclose(d.scales[4],np.clip(
            np.array(BOUNDS)*np.exp(rng.normal(0,SIGMA,2)),*BOUNDS))
        d.on_death(4,None)
        self.assertNotIn(4,d.scales)

    def test_scale_routing(self):
        from unittest.mock import patch
        from players.nback.runs.scales1024 import ScaleStrategy
        from players.nback.drivers.adaptive import AdaptiveVnni
        d = ScaleStrategy(seed=28,hidden=128,capacity=2,workers=1)
        d.on_birth(0,None)
        seen=[]
        with patch.object(AdaptiveVnni,'_mutate',lambda net,*args: seen.append(net.mutation_scale)):
            d.on_birth(1,0)
        hidden, output = d.scales[1]
        self.assertEqual(seen,[hidden,output,hidden])
