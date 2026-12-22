import unittest
import numpy as np
from scipy.signal import fftconvolve
from bokeh.matching import phone
from bokeh.censor import protect,missing_bound,support_disk


class CensorTest(unittest.TestCase):
    def test_open_cone(self):
        rng=np.random.default_rng(65)
        t=phone(10,.2,.44,4096)
        mask=support_disk(53,5)
        for hi in (1.2,5.,np.inf):
            for j in range(4):
                b=fftconvolve(mask*rng.random(mask.shape),phone(6,.1,1.),mode='same')
                b*=.96/b.sum()
                z=protect(b,t,mask,1.,hi)
                self.assertEqual(z.status,'improved')
                G=fftconvolve(z.image-b,t[::-1,::-1],mode='same')[mask]
                if not np.isfinite(hi):self.assertGreaterEqual(G.min(),-1.e-12)
                drop=2*G.min()*(1. if G.min()>=0 else hi)+(b*b-z.image*z.image).sum()
                self.assertGreaterEqual(drop+1.e-11,z.gain)
                self.assertGreaterEqual(z.upper+1.e-10,z.gain)

    def test_blind(self):
        x=support_disk(31,2)
        p=phone(5,.1,.78)
        self.assertTrue(np.isinf(missing_bound(x,support_disk(31,9),p,.2)))
        self.assertTrue(np.isfinite(missing_bound(x,support_disk(31,3),p,.2)))
        self.assertAlmostEqual(missing_bound(x,np.zeros_like(x),p,1.),1.)


if __name__=='__main__':unittest.main()
