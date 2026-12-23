"""CPU and CUDA consistency for Bokeh Lab, without a private image or model."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from bokeh import accelerate as gpu, apo, plates, lights, cuda_edges, transport
from bokeh.clipping import Clipping, measured
from bokeh.jtl import Look
from bokeh.render import _sheet, _weight
from bokeh.matching import phone
from bokeh.visibility import mobile_pair


class Options(unittest.TestCase):
    def test_invalid_lens_inputs(self):
        with self.assertRaises(ValueError):apo.bundle(np.zeros((1,2,3,3,5)),.5,32)
        x=np.zeros(2)
        with self.assertRaises(ValueError):apo.raster(x,np.array([1.,np.nan]),x,4)
        with self.assertRaises(ValueError):apo.raster(x,x,x[:1],4)

    def test_default_grade(self):
        self.assertEqual((Look().strength,Look().shoulder,Look().chroma),(100,50,30))

    def test_opt_out(self):
        with patch.dict(os.environ, BOKEH_GPU='0'):
            self.assertFalse(gpu.available((4096,3072)))

    def test_stage_fallback_and_cancel(self):
        import torch
        bank=SimpleNamespace(gpu=True,stats=transport.Stats(backend='CUDA'))
        def fail(x):
            bank.stats.matched+=1
            raise RuntimeError('failed GPU operation')
        def cancel(x):raise InterruptedError()
        with patch.dict(os.environ,BOKEH_GPU='auto'),patch.object(torch.cuda,'empty_cache'), \
                redirect_stderr(io.StringIO()),redirect_stdout(io.StringIO()):
            with self.assertRaises(InterruptedError):gpu.dispatch(bank,cancel,abs,-2)
            self.assertTrue(bank.gpu)
            self.assertEqual(gpu.dispatch(bank,fail,abs,-2),2)
            self.assertFalse(bank.gpu)
            self.assertEqual(bank.stats.matched,0)
            self.assertEqual(bank.stats.backend,'CUDA / CPU')


class Bank:
    preview=True
    limit=14
    src=None
    def coords(self,x,y):return .2,.51
    def pair(self,z):return 2.4,6.+z
    def source(self,z,f,t):
        return np.stack([phone(2.4,.1,t)]*3)[:,None]
    def target(self,z,f,t):
        return np.stack([phone(6.+z+c,.16,t) for c in (.1,.2,.3)]),None
    def fitted(self,z,f,t):return self.target(z,f,t)[0]


@unittest.skipUnless(gpu.available((256,256)),'CUDA is optional')
class GpuParity(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(1811)
        self.image=rng.random((137,271,3),dtype='f')*.2+.005
        self.image[0:3,0:4]=1.
        self.image[100:107,52:61]=[.6,1.,.82]
        self.depth=np.linspace(0,1,271,dtype='f')[None,:].repeat(137,axis=0)
        self.alpha=np.clip((self.depth-.35)*4,0,1)
        self.nodes=[(0.,(None,1.)),(1.,(0.,None))]

    def test_pyramid_odd_edges_and_donors(self):
        for raw in [False,True]:
            args=self.image,self.alpha,self.image[:,::-1],self.depth,raw
            for a,b in zip(gpu.matte(*args),plates.matte(*args)):
                np.testing.assert_allclose(a,b,atol=6.e-6)

    def test_separation_keeps_cached_donors_immutable(self):
        args=(self.image,self.alpha,self.image[::-1]*2,self.image[:,::-1].copy(),
              self.image*.04-.002)
        original=[x.copy() for x in args]
        for a,b in zip(gpu.separate(*args),plates.separate(*args)):
            np.testing.assert_allclose(a,b,atol=5.e-6)
        for x,y in zip(original,args):np.testing.assert_array_equal(x,y)

    def test_covariance_on_border_and_partially_filled_tiles(self):
        a,b=self.alpha,self.image
        mask=self.depth>.3
        mask[:,::3]=True
        blocks=[]
        for i in range(0,137,96):
            for j in range(0,271,96):
                y,x=np.nonzero(mask[i:i+96,j:j+96])
                blocks.append((i//96,j//96,y+i,x+j,mobile_pair(2,3,.21,.2,48),mobile_pair(-4,8,.3,.1,96)))
        args=a,b,mask,96,blocks
        for left,right in zip(transport._edge_cpu(*args),cuda_edges.integrate(*args)):
            np.testing.assert_allclose(left,right,atol=4.e-6)

    def test_rgb_inverse_marks_only_observed_light(self):
        k=np.stack([phone(3.+i,.1,.22) for i in (.1,.3,.5)])
        tags=measured(self.image).astype('f')/255
        expected=lights.inverse(self.image,k,12,tags)
        got=gpu.inverse(gpu._rgb(self.image),k,12,gpu._tensor(tags))
        for v,r in zip(got,expected):
            np.testing.assert_allclose(gpu._cpu(v),r,rtol=.00015,atol=2.e-5)

    def test_overlapping_rear_and_foreground(self):
        a,b=Clipping(measured(self.image)),Clipping(measured(self.image))
        for c in (a,b):c.split(self.alpha)
        task=self.image,self.depth,Bank(),lambda _:None,self.nodes,_weight
        rear=lights.rear_sheet(*task,a)
        np.testing.assert_allclose(gpu.rear_sheet(*task,b),rear,atol=1.e-5)
        np.testing.assert_allclose(b.rear,a.rear,atol=1.e-4)
        args=self.image,self.alpha,self.depth,Bank(),self.nodes,lambda _:None,'近层'
        expected=_sheet(*args,a)
        np.testing.assert_allclose(gpu.sheet(*args,b),expected,atol=1.e-5)
        valid=expected[...,3]>.01
        np.testing.assert_allclose(a.near[valid],b.near[valid],atol=.0002)
        # The generic sheet integrator also supports unmasked convolution.
        args=self.image,np.ones_like(self.alpha),self.depth,Bank(),self.nodes,lambda _:None,'远层'
        np.testing.assert_allclose(gpu.sheet(*args),_sheet(*args),atol=1.e-5)
