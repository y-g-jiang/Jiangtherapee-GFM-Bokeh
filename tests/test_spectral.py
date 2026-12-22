import unittest
import numpy as np
from scipy.signal import fftconvolve
from bokeh.spectral import bridge, spectrum
from bokeh.matching import center,phone
from bokeh.emitter import unit


class SpectralTests(unittest.TestCase):
    def test_exact_lattice_zero(self):
        # Horizontal three-tap PSF, exact zeros at +/- 1/3.
        p=np.zeros((3,3))
        p[1]=1/3
        L=np.array([[0.,0.,0.],[0.,.7,.3],[0.,0.,0.]])
        y=fftconvolve(p,L).clip(0)
        target=np.ones((1,1))
        B=center(y,33)
        truth=center(L,33)
        result=bridge(y,B,p,target,0.)
        self.assertGreater(result.near_null,0)
        self.assertGreater(result.cross,0)
        self.assertGreater(result.gain,.99*np.sum((truth-B)**2))
        self.assertGreaterEqual(np.sum((truth-B)**2-(truth-result.image)**2)+1.e-11,result.gain)

    def test_randomized_envelope(self):
        rng=np.random.default_rng(85)
        fam=np.stack([phone(r,c,.24,half=9) for r,c in [(4.8,.1),(5.,.07),(5.5,.14)]])
        target=phone(12,.25,1.2)
        for it in range(25):
            L=unit(rng.random((11,11))**7)
            p=np.einsum('i,ijk->jk',rng.dirichlet(np.ones(3)),fam)
            obs=fftconvolve(p,L).clip(0)
            observed=unit(obs+rng.uniform(0.,1.e-5,obs.shape))
            bound=abs(obs-observed).sum()
            truth=center(fftconvolve(L,target),65)
            B=unit(center(fftconvolve(observed,target),65))
            X=spectrum(center(L,65))
            def check(label,c,r):
                self.assertLessEqual(np.max(abs(X-c)-r),1.e-10,label)
            result=bridge(observed,B,fam,target,bound,diagnose=check)
            self.assertGreaterEqual(np.sum((truth-B)**2-(truth-result.image)**2)+1.e-12,result.gain)
            self.assertGreaterEqual(result.image.min(),0.)
            self.assertAlmostEqual(result.image.sum(),1.,places=9)

    def test_incompatible_data(self):
        o=np.ones((1,1))
        b=center(o,21)
        p=phone(4.,.1,.2)
        r=bridge(o,b,p,p,0.)
        self.assertEqual(r.status,'outside envelope')
        np.testing.assert_allclose(r.image,b)

    def test_identity(self):
        p=phone(4.,0.,0.)
        b=center(p,25)
        r=bridge(p,b,p,p,0.)
        np.testing.assert_allclose(r.image,b,atol=1.e-10)


if __name__=='__main__':unittest.main()
