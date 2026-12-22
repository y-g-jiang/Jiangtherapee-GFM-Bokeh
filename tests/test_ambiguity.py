import unittest
import numpy as np
from scipy.signal import fftconvolve
from research.ambiguity import hidden_tone, indistinguishable
from bokeh.refocus import otf


class AmbiguityTests(unittest.TestCase):
    def test_interchange(self):
        rng = np.random.default_rng(8409)
        a, b = rng.random((2, 3, 5))
        t, u = rng.random((2, 7, 9))
        report, (x1, x2, y, z1, z2) = indistinguishable(a, b, t, u)
        self.assertLess(report['input_error'], 1e-12)
        self.assertGreater(report['worst_lower'], .01)
        self.assertAlmostEqual(np.max(np.abs(z1-z2)), 2*report['worst_lower'])
        for k, x in [(a, x1), (b, x2)]:
            self.assertGreaterEqual(x.min(), -1e-12)
            self.assertLessEqual(x.max(), 1.+1e-12)
            np.testing.assert_allclose(y, fftconvolve(k/k.sum(), x), atol=1e-12)
        report, _ = indistinguishable(a,b,a,b)
        self.assertAlmostEqual(report['target_gap'],0)

    def test_exact_hidden_tone(self):
        # [1,2,1]/4 is blind to alternating stripes on an even grid.
        p = np.array([[1.,2.,1.]])/4
        target = np.ones((1,1))
        z = hidden_tone(p, target, .001, 64)
        v, u = np.indices((64,64))
        x = z['amplitude']*np.cos(2*np.pi*(u*z['fx']+v*z['fy']))
        y = np.fft.ifft2(np.fft.fft2(x)*otf(p,x.shape)).real
        self.assertLessEqual(abs(y).max(), .001+1e-10)
        self.assertAlmostEqual(z['worst_lower'], .5)
        self.assertAlmostEqual(abs(x[0,0]), z['worst_lower'])
