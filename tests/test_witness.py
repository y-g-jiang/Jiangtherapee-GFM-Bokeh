import unittest

import numpy as np
from scipy.signal import fftconvolve

from bokeh.concentration import conflict, directional_tv, disc_tv, max_disc
from bokeh.witness import exclude


class ExclusionTests(unittest.TestCase):
    def test_disc_intersection_and_inverse(self):
        # A straight black/white edge normal to the displacement attains TV.
        self.assertAlmostEqual(disc_tv(1., 1.), 1/3 + np.sqrt(3)/(2*np.pi))
        np.testing.assert_allclose(disc_tv([0., 1., 1.], [1., 0., 3.]), [1., 0., 1.])
        a = float(disc_tv(7., 1.5))
        bound = float(max_disc([0., a], spacing=1.5))
        self.assertGreaterEqual(bound, 7.-1e-10)
        self.assertAlmostEqual(bound, 7., places=5)
        self.assertTrue(np.isinf(max_disc([0., a], eps=a/2)))
        self.assertLess(max_disc([0., 1.1]), 0)

    def test_off_axis_translation(self):
        k = np.array([[0., 1., 3.], [6., 2., 1.]])
        a = np.pad(k/k.sum(), 5)
        for dx, dy in ((0,0), (-1,1), (1,1), (-1,-1), (2,-1), (0,4)):
            target = .5*np.abs(a-np.roll(a, (dy,dx), (0,1))).sum()
            self.assertAlmostEqual(directional_tv(k, dx, dy), target)

    def test_unobserved_halo_and_noise(self):
        rng = np.random.default_rng(321)
        for shape in ((3, 5), (6, 4), (1, 1)):
            k = rng.uniform(size=shape)
            k /= k.sum()
            x = rng.uniform(0., .85, (19, 24))
            y = fftconvolve(x, k, mode='valid')
            eps = .003
            y += rng.uniform(-eps, eps, y.shape)
            self.assertLessEqual(conflict(y, k, span=.85, eps=eps), 1e-12)
            for steps in (1, 16, 48):
                self.assertLessEqual(exclude(y, k, eps, cap=.85, steps=steps)[0], eps+1e-10)

    def test_reject_family_only_if_all_fail(self):
        y = np.indices((17, 21)).sum(0) % 2
        p = np.ones((3, 3))/9.
        q = np.zeros_like(p)
        q[1, 1] = 1.
        lower = exclude(y, [p, q], .01)
        self.assertGreater(lower[0], .01)
        self.assertEqual(lower[1], 0)
        self.assertLess(lower.min(), .01)
        self.assertGreater(exclude(y, [p, .8*p+.2*q], .01).min(), .01)

    def test_invalid_observations(self):
        k = np.ones((1, 1))
        for bad in (k*2, -k, k*np.nan, np.empty((0, 1, 1))):
            with self.assertRaises(ValueError):
                exclude(k, bad, 0.)
        for eps in (-1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                max_disc([0., 1.], eps=eps)
            with self.assertRaises(ValueError):
                exclude(k, k, eps)
