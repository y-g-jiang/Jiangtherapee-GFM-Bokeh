"""An already blurred, uniform point light must not become a set of rings."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from bokeh.matching import design, phone
from bokeh.optics import Settings
from bokeh.render import render
from bokeh.scene import Scene
from bokeh.transport import Stats, Transport


class DiscTransport(Transport):
    """Isolate transfer from aberrations, lens files and depth estimation."""
    def __init__(self, settings, wh, preview=False, *, native_wh=None):
        self.s, self.preview = settings, preview
        self.src, self.limit, self.render_scale = None, 70, 1.
        self.stats, self._fits = Stats(), {}

    def pair(self, q):
        return 11., 35.

    def coords(self, x, y):
        return 0., 0.

    def source(self, q, field, theta):
        return np.stack([design(11., 0., 0., .12, 0.)] * 3)

    def target(self, q, field, theta, seed=True):
        def rgb(r):
            return np.stack([phone(r, 0., 0., 45011, half=39)] * 3)
        return rgb(35.), rgb(np.sqrt(35**2 - 11**2)) if seed else None


class TestLightProfile(unittest.TestCase):
    @patch.dict(os.environ, BOKEH_GPU='0')
    @patch('bokeh.render.Transport', DiscTransport)
    @patch('bokeh.render.lift', side_effect=AssertionError('RAW recovery on RGB'))
    def profile(self, front, radius, preview, lift):
        # Independent quadrature and deliberate mismatch with the assumed lens.
        light = phone(radius, 0., 0., count=40021, half=96)
        image = np.stack([.007 + .84 * light / light.max()] * 3, -1).astype('f')
        layers = np.zeros((2, 193, 193, 5), 'f')
        layers[int(not front), :, :, 3:] = (.03, 1.)
        scene = Scene(layers, .5, (.5, .5), 35.)
        out, _ = render(image, scene, Settings(), limit=193 if preview else 0)
        self.assertTrue(np.isfinite(out).all())
        y, x = np.indices(light.shape) - 96
        r = np.hypot(y, x).astype(int).ravel()
        p = np.bincount(r, out[..., 1].ravel()) / np.bincount(r)
        p -= .007
        self.assertGreater(p[0], .025)
        return p / p[:30].max()

    def test_no_secondary_rise(self):
        for front in (False, True):
            for preview in (False, True):
                for radius in (8.8, 11., 13.2):
                    with self.subTest(front=front, preview=preview, radius=radius):
                        p = self.profile(front, radius, preview)
                        core = p[:30]
                        self.assertLess(np.max(core - np.minimum.accumulate(core)), .04)
                        if not front and radius == 11.:
                            # A wide Gaussian or a second full blur hides the
                            # artifact at the expense of the intended rim.
                            self.assertGreater(p[30], .80)
                            self.assertLess(p[41], .10)
