"""Refocus regression tests on synthetic optical observations."""
from types import SimpleNamespace
import unittest
import numpy as np
import cv2
from bokeh.matching import phone
from bokeh.refocus import local_step
from bokeh.render import _restore_tiles
from bokeh.visibility import blur


class RefocusLocalTests(unittest.TestCase):
    def setUp(self):
        self.psfs=np.stack([phone(r,.06,.42,4096,half=4) for r in (2.18,2.4,2.62)])
        self.goal=phone(.25,0.,0.,4096)
        i,j=np.indices((160,160))
        self.rad=np.hypot(i-80,j-80)
        self.signal=(.32+.08*np.sin(.7*j)+.07*np.sin(.55*i)).astype('f')

    def test_flat_surround_no_sidelobes(self):
        for power in (1.,50.):
            point=(.01+power*(self.rad<1.25)).astype('f')
            y=np.minimum(blur(point,self.psfs[1]),1.1)
            step,_=local_step(y,y<.965,self.psfs,self.goal,0.)
            np.testing.assert_allclose(step[self.rad>7],0.,atol=2.e-6)
            self.assertTrue(np.all(y+step>=0.))

    def test_censored_pixel_cannot_leak(self):
        valid=self.rad>3
        a=blur(self.signal,self.psfs[1])
        b=a.copy()
        b[~valid]=32000
        first,guard=local_step(a,valid,self.psfs,self.goal,.002)
        second,_=local_step(b,valid,self.psfs,self.goal,.002)
        np.testing.assert_array_equal(first,second)
        np.testing.assert_array_equal(second[guard==0],0.)
        self.assertFalse(guard[80,87])
        self.assertGreater(abs(first).max(),.001)

    def test_restores_texture_within_observed_neighbourhood(self):
        y=blur(self.signal,self.psfs[1])
        target=blur(self.signal,self.goal)
        step,_=local_step(y,y<1,self.psfs,self.goal,.003)
        out=y+step
        self.assertLess(np.mean((out-target)**2),np.mean((y-target)**2))
        self.assertTrue((out<=cv2.dilate(y,None)+1.e-6).all())
        self.assertTrue((out>=cv2.erode(y,None)-1.e-6).all())
        quiet,_=local_step(y,y<1,self.psfs,self.goal,10.)
        np.testing.assert_array_equal(quiet,0.)

    def test_capture_grid_limit_and_chromaticity(self):
        # Same 10.2 native pixel radius viewed at two resolutions.
        bank=SimpleNamespace(s=SimpleNamespace(focus=0.),render_scale=.235,
                    coords=lambda x,y:(.15,.42),stats=SimpleNamespace(refocused=0),
                    source=lambda *args:np.stack([self.psfs]*3),
                    target=lambda *args:(np.stack([self.goal]*3),None))
        image=blur(self.signal,self.psfs[1])[...,None]*np.array([.5,1.,.8],'f')
        q=np.zeros_like(image[...,0])
        opacity=np.ones_like(q)
        for scale,radius in ((.235,2.4),(1.,10.21)):
            bank.render_scale=scale
            bank.pair=lambda q:(radius,.1)
            np.testing.assert_array_equal(_restore_tiles(image,opacity,q,bank),image)
        self.assertEqual(bank.stats.refocused,0)
        bank.pair=lambda q:(2.4,.1)
        result=_restore_tiles(image,opacity,q,bank)
        self.assertGreater(bank.stats.refocused,0)
        self.assertGreater(abs(result-image).max(),.001)
        np.testing.assert_allclose(result[...,0],.5*result[...,1],atol=1.e-6)
        np.testing.assert_allclose(result[...,2],.8*result[...,1],atol=1.e-6)
        np.testing.assert_array_equal(_restore_tiles(image,opacity*.7,q,bank),image)
