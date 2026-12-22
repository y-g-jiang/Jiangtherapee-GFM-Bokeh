import unittest
import numpy as np
from bokeh.matching import phone,center
from bokeh.relative import relative_kernel,Fourier


class RelativeTests(unittest.TestCase):
    def test_correlated_hull(self):
        rng=np.random.default_rng(5)
        for i in range(7):
            theta=rng.uniform(-np.pi,np.pi)
            ps=np.array([phone(5+k,.085,theta,count=4096,half=10) for k in (-.35,0,.35)])
            ts=np.array([phone(9+k,.10,theta,count=4096,half=14) for k in (-.15,0,.15)])
            seed=center(phone(8.,.05,theta),43)
            for mode in ('capsule','pairs'):
                out=relative_kernel(ps,ts,seed,noise=.003,negative=.15,method=mode)
                self.assertLess(out.negative,.1500001)
                self.assertGreater(out.lower.max(),.001)
                self.assertLess(out.residual,1.e-11)
                self.assertAlmostEqual(out.kernel.sum(),1.)
                A=Fourier(out.kernel)
                B=Fourier(seed)
                for _ in range(12):
                    w=rng.dirichlet(np.ones(len(ps)))
                    p=Fourier(center(np.einsum('i,ijk->jk',w,ps),43))
                    t=Fourier(center(np.einsum('i,ijk->jk',w,ts),43))
                    gain=abs(t-p*B)**2-abs(t-p*A)**2
                    for nu in [0.,.003,rng.uniform(0.,.003)]:
                        actual=gain+nu*(abs(B)**2-abs(A)**2)
                        self.assertGreaterEqual(np.min(actual-out.lower),-1.e-11)

    def test_blind_band(self):
        p=np.zeros((3,3))
        p[1,:]=1/3
        seed=center(np.ones((1,1)),39)
        output=relative_kernel(p[None],np.ones((1,1)),seed)
        np.testing.assert_allclose(Fourier(output.kernel)[:,13],1.,atol=1.e-13)

    def test_same_optics(self):
        p=phone(5.,.2,1.)
        seed=center(np.ones((1,1)),35)
        out=relative_kernel(p[None],p,seed)
        np.testing.assert_allclose(out.kernel,seed,atol=1.e-12)


if __name__=='__main__':unittest.main()
