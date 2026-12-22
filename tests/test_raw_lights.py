import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bokeh.highlights import camera_range, lift
from bokeh.lights import inverse, rear_sheet
from bokeh.matching import phone
from bokeh.render import _weight
from bokeh.sharp_scene import _stream


class RawLightTests(unittest.TestCase):
    def setUp(self):
        y,x = np.indices((180,180))
        self.r = np.hypot(x-90,y-90)
        self.c = np.array([.53,1.,.4], 'f')

    def test_recover_partial_clip_and_preserve_measurements(self):
        z = np.maximum(1.8-self.r/10,0.).astype('f')[...,None]*self.c
        x = np.minimum(z,1.)
        out = lift(x)
        np.testing.assert_allclose(out, z, atol=5.e-4)
        np.testing.assert_array_equal(out[x < .96], x[x < .96])
        self.assertTrue(np.all(out >= x))

    def test_fully_censored_only_with_an_observed_shoulder(self):
        for c in (self.c, np.array([.38,1.,.63]), np.array([.79,.4,1.])):
            x = np.minimum(np.maximum(3.-self.r/8,0.)[...,None]*c,1.).astype('f')
            out = lift(x)
            np.testing.assert_allclose(out[90,90], c/c.min(), atol=.002)
            np.testing.assert_allclose(camera_range(out)[90,90], c, atol=.002)
        isolated = np.repeat((self.r<14).astype('f')[...,None],3,2)
        np.testing.assert_array_equal(lift(isolated),isolated)

    def test_mixed_and_unsupported_cases(self):
        x = np.maximum(3.-self.r/8,0.)[...,None]*self.c
        x[:,90:] = x[:,90:,::-1].copy()
        x[:,90:,2] *= 2.
        x = np.minimum(x,1.).astype('f')
        out = lift(x)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_array_equal(out[x<.994],x[x<.994])
        for v in (np.zeros_like(x),np.ones_like(x),np.full_like(x,.85)):
            np.testing.assert_array_equal(lift(v),v)

    def test_many_separated_highlights_not_ranked_or_truncated(self):
        # 323 independent saturated centres share the same measured colour.
        pattern = np.maximum(1.5-self.r[82:99,82:99]/4.,0.)[...,None]*self.c
        raw = np.minimum(1.,np.tile(pattern,(17,19,1))).astype('f')
        out = lift(raw)
        self.assertEqual(np.count_nonzero(out[8::17,8::17,1]>1.49),323)
        np.testing.assert_array_equal(out[raw<.994],raw[raw<.994])

    def test_uniform_and_black(self):
        pupil = phone(4,.12,.25)[None,...]
        x = np.empty((94,113,3),'f')
        x[:] = [.38,0.,.82]
        np.testing.assert_allclose(inverse(x,pupil,20),x,atol=5.e-5)

    def test_conservation_and_channel_permutation(self):
        pupil = phone(5.,.21,.79)[None,...]
        y = np.zeros((117,128,3),'f')
        y[42:75,40:82] = np.random.default_rng(10).random((33,42,3))
        z = inverse(y,pupil,20)
        self.assertTrue((z>=0.).all())
        np.testing.assert_allclose(z.sum((0,1)),y.sum((0,1)),rtol=2.e-5)
        np.testing.assert_allclose(inverse(y[...,::-1],pupil,20),z[...,::-1],atol=2.e-5)

    def test_uniform_depth_ramp(self):
        class Bank:
            preview = True
            limit = 40
            src = None
            def coords(self,x,y):
                return 0.,0.
            def pair(self,q):
                return 3.+q,9.+q
            def source(self,q,f,a):
                return np.stack([phone(3.+q,0.,0.)]*3)[:,None]
            def target(self,q,f,a):
                return np.stack([phone(9.+q,0.,0.)]*3),None
        img = np.zeros((149,263,3),'f') + self.c
        q = np.linspace(0.,1.,img.shape[1],dtype='f')[None,:].repeat(img.shape[0],0)
        restored = rear_sheet(img,q,Bank(),lambda _:None,[(0.,(None,1.)),(1.,(0.,None))],_weight)
        np.testing.assert_allclose(restored,img,atol=5.e-5)

    def test_sequential_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'example.pt'
            data = b'01234567'*(1<<20)+b'last'
            path.write_bytes(data)
            messages = []
            with io.BytesIO() as buf:
                _stream(path,buf,messages.append)
                self.assertEqual(buf.read(),data)
            self.assertGreaterEqual(len(messages),2)
            path.write_bytes(b'')
            with self.assertRaises(ValueError):
                _stream(path,io.BytesIO(),messages.append)
