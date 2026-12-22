import unittest
import numpy as np
from scipy.signal import fftconvolve
from scipy.optimize import linprog
from bokeh.footprint import oracle,constrain,dark_guard
from bokeh.matching import center
from bokeh.emitter import unit


class Guard(unittest.TestCase):
    def test_dual(self):
        rng=np.random.default_rng(753)
        for _ in range(18):
            a=rng.normal(size=98)
            v=rng.random(size=98)
            budget=rng.uniform(v.min(),v.max())
            low,vertices=oracle(a,v,budget)
            exact=linprog(a,A_ub=[v],b_ub=[budget],A_eq=[np.ones_like(v)],b_eq=[1.])
            self.assertAlmostEqual(exact.fun,low,places=8)
            self.assertAlmostEqual(sum(a[i]*w for i,w in vertices),low,places=9)
            self.assertLessEqual(sum(v[i]*w for i,w in vertices),budget+1.e-12)

    def test_lower_bound(self):
        rng=np.random.default_rng(790)
        for _ in range(14):
            p=unit(rng.random((5,5)))
            t=unit(rng.random((11,11)))
            x=unit(rng.random((7,7)))
            y=fftconvolve(x,p)
            y=np.minimum(y,rng.uniform(.09,1.)*y.max())
            b=center(unit(fftconvolve(y,t)),23)
            z=center(unit(fftconvolve(x,t)),23)
            g=constrain(y,b,p,t,fraction=.21)
            self.assertGreaterEqual(np.sum((b-z)**2-(g.image-z)**2),g.gain-1.e-11)
            self.assertAlmostEqual(g.image.sum(),1.)
            self.assertGreaterEqual(g.image.min(),0.)
