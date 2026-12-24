import unittest
import numpy as np
try:
    import numba
except ImportError:
    numba = None

if numba:
    from games.nback.depth import accuracy, fitness
    from players.nback.drivers.sparse import SparseDriver, Mutation, dense_hidden
    from players.nback.drivers.int8_driver import Int8Driver, quant, LUT


@unittest.skipUnless(numba, "Numba required for sparse driver")
class SparseTests(unittest.TestCase):
    def make(self, **options):
        return SparseDriver(**dict(dict(hidden=32,depth=5,capacity=10,initial=7,minimum=1,
                                        maximum=12,seed=56),**options))

    def test_equivalence(self):
        d=self.make()
        data=np.random.default_rng(9).integers(2,size=60)
        ref=Int8Driver(hidden=32)
        answers=np.empty((8,60,5),bool)
        for i in range(8):
            d.on_birth(i,None if i<2 else i-1,mate=0 if i>=2 else None)
            d.steps[i]=i+1
            g=d.genome(i)
            g.rates[:2]=[0,127]
            quant(dense_hidden(g),g.output,g.rates,i+1,data,answers[i],ref.mult,LUT)
        np.testing.assert_array_equal(d.predict(range(8),data),answers)
        self.assertEqual(d.score_population(range(8),data),
                         [fitness(row) for row in accuracy(answers,data)])
        np.testing.assert_array_equal(d.predict([7,0],data),answers[[7,0]])
        with self.assertRaises(ValueError):
            d.predict([0],np.array([-1,0]))

    def test_structural_limits(self):
        m=Mutation(add=80,remove=80,rewire=80,step_probability=1)
        for start,lo,hi in ((4,1,8),(1,1,1),(32,32,32)):
            d=self.make(initial=start,minimum=lo,maximum=hi,mutation=m,capacity=2)
            d.on_birth(0,None)
            for i in range(1,30):
                d.on_birth(i,i-1)
                g=d.genome(i)
                dense_hidden(g)
                self.assertTrue(np.all((g.counts>=lo)&(g.counts<=hi)))
                self.assertIn(d.steps[i],range(1,9))
                self.assertLessEqual(abs(d.steps[i]-d.steps[i-1]),1)
                d.on_death(i-1,None)
            if lo==hi:
                self.assertTrue((g.counts==start).all())

    def test_crossover_and_clone(self):
        d=self.make()
        d.on_birth(0,None)
        d.on_birth(1,None)
        d.steps.update({0:1,1:8})
        before=[[v.copy() for v in d.genome(pid)] for pid in (0,1)]
        d.on_birth(2,0,mutate=False,mate=1)
        self.assertIn(d.steps[2],(1,8))
        child=d.genome(2)
        for i in range(32):
            self.assertTrue(any(all(np.array_equal(a[i],b[i])
                                for a,b in zip(child[:-1],p[:-1])) for p in before))
        for i,row in enumerate(child.output):
            self.assertTrue(any(np.array_equal(row,p[-1][i]) for p in before))
        d.on_birth(3,2,mutate=False)
        for x,y in zip(d.genome(3),child):
            np.testing.assert_array_equal(x,y)
            self.assertFalse(np.shares_memory(x,y))
        for pid in (0,1):
            for x,y in zip(before[pid],d.genome(pid)):
                np.testing.assert_array_equal(x,y)

    def test_budgets_and_limits(self):
        b=Mutation()
        np.testing.assert_allclose(b.budgets(512)[:-1],2*b.budgets(128)[:-1])
        self.assertEqual(b.budgets(512)[-1],10)
        for args in [dict(min_steps=0),dict(minimum=8),dict(maximum=33),
                     dict(mutation=Mutation(step_probability=1.1))]:
            with self.assertRaises(ValueError):
                self.make(**args)
        d=self.make(min_steps=3,max_steps=3,capacity=1)
        d.on_birth(0,None)
        self.assertEqual(d.steps[0],3)
        with self.assertRaises(ValueError):
            d.on_birth(1,0)
