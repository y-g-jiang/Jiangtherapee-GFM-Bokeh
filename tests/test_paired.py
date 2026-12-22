import unittest
import numpy as np
from scipy.signal import fftconvolve
from bokeh.paired import joint
from bokeh.matching import center
from bokeh.emitter import unit
from bokeh.optics import Settings,DEFAULT_LENS
from bokeh.render import render


class TestJoint(unittest.TestCase):
    def test_unknown_clip(self):
        rng=np.random.default_rng(495)
        gains=[]
        for _ in range(36):
            p=np.stack([unit(rng.random((7,7))) for k in range(3)])
            t=unit(rng.random((13,13)))
            x=unit(rng.random((5,5)))
            m=rng.dirichlet(np.ones(3))
            y=fftconvolve(x,np.einsum('i,ijk->jk',m,p))
            cap=rng.uniform(.15,1.15)*np.max(y)
            clipped=y>=cap
            obs=np.minimum(y,cap)
            b=center(unit(fftconvolve(obs,t)),25)
            truth=center(unit(fftconvolve(x,t)),25)
            z=joint(obs,b,p,t,clipped,scale=.055,steps=20,tolerance=.0005)
            self.assertNotEqual(z.status,'inconsistent source')
            self.assertGreaterEqual(np.sum((b-truth)**2-(z.image-truth)**2),z.gain-1.e-11)
            gains.append(z.gain)
        self.assertGreater(sum(gains),.00001)

    def test_unchanged(self):
        rgb=np.random.default_rng(12).random((40,48,3)).astype('f')
        for f in (2.,2.8,4.):
            s=Settings(source_lens=DEFAULT_LENS,fnumber=f,aperture=f,focal=35.)
            z,_=render(rgb,None,s,camera=True)
            np.testing.assert_array_equal(z,rgb)
