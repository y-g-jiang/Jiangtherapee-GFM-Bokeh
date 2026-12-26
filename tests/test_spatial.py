"""Spatial transport tests with independent geometry, no weights or photos."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from bokeh import accelerate, gaussian
from bokeh.clipping import Clipping
from bokeh.optics import Settings
from bokeh.pupil_grid import grids
from bokeh.scene import Scene, build
from bokeh.transport import Stats


def plane(w,h,q,light):
    y,x=np.indices((h,w))
    a=np.zeros((w*h,13),'f')
    a[:,0]=(x.ravel()+.5)/w
    a[:,1]=(y.ravel()+.5)/h
    a[:,2]=q
    a[:,3:6]=light
    a[:,6]=.999
    a[:,7]=.18/w**2
    a[:,9]=.18/h**2
    a[:,12]=1.e-5
    return a


class Geometry(unittest.TestCase):
    def test_edge_bound_is_monotone_and_keeps_measured_focus(self):
        from bokeh.evidence import Edges,near_slope,map_near
        z=np.ones(100,'f')
        e=Edges(np.arange(100)*12,z,1.9*z,z,4*z,z>0)
        slope=near_slope(e,Settings(),(2688,2016))
        self.assertTrue(0.<slope<.2)
        q=np.array([.1,.5,1.,1.4,1.9,5.])
        corrected=map_near(q,1.,slope)
        np.testing.assert_array_equal(corrected[:3],q[:3])
        self.assertTrue((np.diff(corrected)>0).all())
        e.x[:]=0
        self.assertEqual(near_slope(e,Settings(),(2688,2016)),1.)

    def test_explicit_reference_never_silently_downgrades(self):
        from bokeh.render import render
        with patch.object(accelerate,'available',return_value=False), self.assertRaisesRegex(RuntimeError,'ML-Bokeh'):
            render(np.zeros((67,71,3),'f'),None,Settings(ml_radius_mm=25.))

    def test_depth_calibration_transforms_cross_covariance(self):
        p=plane(13,11,.8,.25)
        p[:,10:12]=[1.e-5,-2.e-5]
        rgb=np.zeros((11,13,3),'uint8')
        scene=build(p,rgb,35,anchor=(.5,.5))
        before=scene.focus
        scene.scale_depth(3.)
        np.testing.assert_allclose(scene.cloud[:,10:12],3*p[:,10:12])
        np.testing.assert_allclose(scene.cloud[:,12],9*p[:,12])
        np.testing.assert_array_equal(scene.cloud[:,3:10],p[:,3:10])
        self.assertAlmostEqual(scene.focus,3.*before,places=5)
        self.assertIsNone(build(p[:,:10],rgb,35,anchor=(.5,.5)).cloud)

    def test_pupil_follows_camera_coordinates_through_optical_axis(self):
        # On an ideal lens the same stop coordinate means the same displacement
        # over the whole frame. Shuffle the order at the second field point.
        rng=np.random.default_rng(31)
        stops=rng.normal(size=(1000,2))
        stops=stops[np.linalg.norm(stops,axis=1)<1]
        rays=np.zeros((len(stops),8))
        rays[:,2:4]=stops
        lens=dict(n=.5,fields=[dict(t=0.,cloud=rays,stops=stops),
                                  dict(t=1.,cloud=rays[::-1],stops=stops[::-1])])
        bank=SimpleNamespace(wh=(120,160),diag=200,lens=lens,tab=None,pitch=1.,pair=lambda q:(0.,1.-q))
        p=grids(bank,32,9)
        np.testing.assert_allclose(p[...,4].sum(1),1.,atol=1.e-6)
        np.testing.assert_allclose(p[...,0:2],-p[...,2:4],atol=1.e-6)
        self.assertLess(np.ptp(p[...,:4],axis=(2,3)).max(),1.e-6)

        # Lens Bench accepts a minimum of three surviving stop samples.
        # Querying a fourth neighbour here would return an invalid index.
        lens['fields'][1]=dict(t=1.,cloud=rays[:3],stops=stops[:3])
        sparse=grids(bank,32,9)
        np.testing.assert_allclose(sparse[...,4].sum(1),1.,atol=1.e-6)


@unittest.skipUnless(accelerate.available((128,128)),'CUDA is optional')
class Spatial(unittest.TestCase):
    def test_hidden_colour_does_not_extend_an_adjacent_light(self):
        # An opaque screen hides a black wall. The visible part of the
        # wall carries a bright lamp right up to the screen edge.
        a=np.zeros((64,96),'f')
        a[:,48:]=1.
        hidden=np.zeros((*a.shape,3),'f')
        hidden[:,31:48]=[.8,.6,.4]
        observed=hidden.copy()
        observed[:,48:]=.1
        matrix=np.diag([1.5,1.,.5]).astype('f')
        for raw in (False,True):
            colour=hidden@matrix.T if raw else hidden
            _,back,_=accelerate.matte(observed,a,colour,np.ones_like(a),raw,
                                      spatial=True,display_matrix=matrix)
            np.testing.assert_allclose(back[:,48:58],0.,atol=1.e-5)
            np.testing.assert_allclose(back[:,31:43],observed[:,31:43],atol=1.e-5)

    def test_failed_spatial_attempt_rebuilds_layer_plates_and_loss(self):
        import io
        import os
        from contextlib import redirect_stderr,redirect_stdout
        from dataclasses import replace
        from bokeh.render import render
        from bokeh.matching import phone
        from bokeh.visibility import mobile_pair

        w,h=96,72
        front=plane(w,h,1.2,.04)
        cloud=np.concatenate([front[front[:,0]>.5],plane(w,h,.4,0.)])
        rgb=np.full((h,w,3),.04,'f')
        rgb[:,36:48]=1.
        scene=build(cloud,(255*rgb).astype('u1'),35.,anchor=(.5,.5))
        settings=Settings(local=False)
        def bank(s,wh,preview,native_wh):
            return SimpleNamespace(s=s,wh=wh,preview=preview,stats=Stats(),limit=16,
                pair=lambda q:(0.,7*(1.-q)),coords=lambda x,y:(0.,0.),
                paired=lambda a,b,f,t,source=False:mobile_pair(0.,0.,0.,0.,32),
                forward=lambda q,f,t:np.stack([phone(abs(7*(1.-q)),0.,0.)]*3),
                fitted=lambda q,f,t:np.ones((3,1,1),'f'))
        def fail(*args):
            actual.cells=None
            raise RuntimeError('simulated spatial failure')
        actual=Clipping((rgb[...,0]*255).astype('u1'))
        baseline=Clipping(actual.cells.copy())
        cache={}
        messages=[]
        with patch.dict(os.environ,BOKEH_GPU='auto'),patch('bokeh.render.Transport',bank), \
                patch.object(gaussian,'integrate',fail),redirect_stderr(io.StringIO()),redirect_stdout(io.StringIO()):
            expected,_=render(rgb,scene,replace(settings,spatial=False),clipping=baseline)
            output,stats=render(rgb,scene,settings,progress=messages.append,clipping=actual,cache=cache)
        self.assertTrue(any('重新计算分层' in msg for msg in messages))
        self.assertEqual(stats.pupil_views,0)
        self.assertFalse(cache['key'][-1])
        np.testing.assert_allclose(output,expected,atol=1.e-6)
        np.testing.assert_array_equal(actual.cells,baseline.cells)

    def test_manual_pupil_uses_cloud_without_prescription(self):
        from bokeh.render import render
        w,h=72,64
        pts=plane(w,h,.7,.31)
        scene=Scene(None,.6,(.5,.5),35.,pts)
        settings=Settings(lens='unavailable',ml_radius_mm=25.,ml_samples=9)
        result,stats=render(np.zeros((h,w,3),'f'),scene,settings)
        self.assertEqual((stats.ml_radius_mm,stats.pupil_views),(25.,9))
        slope=.025*35*np.hypot(w,h)/np.hypot(36,24)
        expected=gaussian.circular(pts,(w,h),slope,1.,9,-.5)
        np.testing.assert_allclose(result,expected,atol=1.e-6)

    def test_joint_inverse_respects_partial_support_and_clipping(self):
        from bokeh.matching import phone
        y,x=np.indices((67,91))
        w=accelerate._tensor((x/90).astype('f'))
        mask=accelerate._tensor(np.clip((x-y)/7.,0.,1.))
        observed=accelerate._rgb(np.broadcast_to([.04,.25,1.2],(*x.shape,3)))
        kernels=[phone(r,0.,0.)[None] for r in (2.,5.)]
        import torch
        light,tagged=accelerate.inverse(observed,kernels,20,w,support=mask,members=torch.stack([w,1-w]))
        self.assertTrue(torch.isfinite(light).all())
        self.assertTrue((light[:,mask==0]==0).all())
        self.assertLess(float((light[:,mask>0]-observed[:,mask>0]).abs().max()),2.e-4)
        self.assertTrue(((tagged>=0)&(tagged<=light+1.e-6)).all())

    def test_depth_bins_cannot_split_a_single_optical_measurement(self):
        from bokeh.matching import phone
        from bokeh.lights import inverse
        import torch
        pupil=phone(5.,0.,0.)[None].astype('f')
        h,w=61,115
        obs=np.zeros((h,w,3),'f')
        obs[24:37,51:64]=pupil[0,:,:,None]
        # Two depths with identical PSFs must equal a single inverse even
        # when the boundary crosses the middle of the light.
        weights=accelerate._tensor((np.indices((h,w))[1]>57).astype('f'))
        got,_=accelerate.inverse(accelerate._rgb(obs),[pupil,pupil],20,members=torch.stack([weights,1-weights]))
        expected=inverse(obs,pupil,20)
        np.testing.assert_allclose(accelerate._cpu(got),expected,atol=2.e-5)
        np.testing.assert_allclose(accelerate._cpu(got).sum((0,1)),1.,atol=2.e-5)

    def test_two_radii_in_one_tile_and_opposite_sides_of_focus(self):
        from bokeh.matching import phone
        from bokeh.render import _planes
        w,h=149,81
        depth=np.where(np.indices((h,w))[1]<75,1.75,.625).astype('f')
        def aperture(radius):return phone(abs(radius),0.,0.,count=32768)
        bank=SimpleNamespace(preview=False,stats=Stats(),limit=32,src=None,s=Settings(),
            pair=lambda z:(8.*(1.-z),24.*(1.-z)),coords=lambda x,y:(0.,0.),
            fitted=lambda z,f,t:np.ones((3,1,1),'f'),
            source=lambda z,f,t:aperture(8.*(1.-z))[None,None],
            forward=lambda z,f,t:np.stack([aperture(24.*(1.-z))]*3))
        obs=np.zeros((h,w,3),'f')
        goal=np.zeros_like(obs)
        for x in (36,111):
            for image,r in zip((obs,goal),bank.pair(depth[40,x])):
                pupil=aperture(r)
                d=len(pupil)//2
                image[40-d:41+d,x-d:x+1+d]=pupil[...,None]
        mask=np.ones_like(depth)
        planes=_planes(depth,mask,bank)
        for cover in (None,mask):
            dense,*_=accelerate.exposure(obs,depth,bank,lambda _:None,planes,None,cover)
            output=dense.cpu().numpy()[...,:3]
            for half in (slice(0,75),slice(75,None)):
                predicted=output[:,half]
                np.testing.assert_allclose(predicted.sum((0,1)),1.,atol=.001)
                self.assertLess(abs(predicted-goal[:,half]).sum()/6,.03)

    def test_same_group_opaque_screens_cannot_turn_a_disc_into_a_grid(self):
        from bokeh.matching import phone
        w=h=95
        y,x=np.indices((h,w))-47
        observed=np.zeros((h,w,3),'f')
        observed[41:54,41:54]=phone(5.,0.,0.,count=32768)[...,None]
        wall=plane(w,h,.25,0.)
        wall[:,3:6]=observed.reshape(-1,3)
        q=np.full((h,w),.25,'f')
        objects=[]
        for z,mask in [(1.65,(x>=11)&(x<21)),(1.2,(y<=-10)&(y>-20))]:
            screen=plane(w,h,z,0.)[mask.ravel()]
            objects.append(np.repeat(screen,4,axis=0))
            q[mask]=np.maximum(q[mask],z)
        cloud=np.vstack([*objects,wall]);cloud[:,12]=0.
        scene=Scene(None,.1,(.5,.5),35.,cloud)
        bank=SimpleNamespace(wh=(w,h),preview=False,stats=Stats(),limit=32,src=None,s=Settings(),
            pair=lambda z:(5.*(1.-z)/.75,24.*(1.-z)),coords=lambda x,y:(0.,0.),
            fitted=lambda z,f,t:np.ones((3,1,1),'f'),
            source=lambda z,f,t:phone(abs(5.*(1.-z)/.75),0.,0.)[None,None],
            forward=lambda z,f,t:np.stack([phone(abs(24.*(1.-z)),0.,0.,count=32768)]*3))
        pupil=gaussian.disc(192,24.,1.);pupil[...,4]/=192
        with patch('bokeh.pupil_grid.grids',return_value=np.stack([pupil]*3)):
            image=gaussian.integrate(scene,bank,observed,0*observed,np.ones_like(q),q,q*0,
                                      lambda _:None,None,None,None)
        # On the clear part of the disc the recovered radiance should be
        # uniform even where other directions meet either black screen.
        clear=(x*x+y*y<14**2)&(x<4)&(y>-5)
        expected=1./(np.pi*18**2)
        self.assertLess(np.abs(image[clear]/expected-1.).mean(),.04)
        shadow=(x>=7)&(x<=9)&(abs(y)<=5)
        self.assertLess(image[shadow].mean()/expected,.05)

    def test_tilt_at_focus_changes_projected_shape_not_centre(self):
        # Two identical central ellipses have opposite x/q correlation. Under
        # x' = x + 10*(q-1), their variances become 1 + 1 +/- 1 pixels².
        n=31
        points=plane(n,n,1.,1.)[n*n//2:n*n//2+1].copy()
        points[:,7]=1./n**2
        points[:,12]=.01
        points[:,6]=.75
        center=accelerate._tensor(np.zeros((2,2,5),'f'))
        grid=center.clone()
        grid[...,0]=10.
        grid[...,2]=-10.
        for sign in (-1,1):
            points[:,10]=sign*.05/n
            raster=gaussian.Rasterizer(points,(n,n))
            original=raster.view(center)[0,15,16,0].item()
            self.assertAlmostEqual(original,.75*np.exp(-.5),places=5)
            shifted=raster.view(grid)
            self.assertAlmostEqual(shifted[0,15,15,0].item(),.75,places=5)
            self.assertAlmostEqual(shifted[0,15,16,0].item(),.75*np.exp(-.5/(2+sign)),places=5)

    def test_four_depths_reproject_before_blending(self):
        w,h=37,29
        points=plane(w,h,1.,0.)[:4].copy()
        points[:,0:2]=.5
        points[:,2]=[1.5,1.,.5,.25]
        points[:,3:6]=[[1,0,0],[0,1,0],[0,0,1],[1,1,1]]
        points[:,6]=.5
        points[:,12]=0.
        out=gaussian.circular(points,(w,h),8.,1.,count=1)
        np.testing.assert_allclose(out[14,18],[.5625,.3125,.1875],atol=1.e-6)
        grid=np.zeros((2,2,5),'f');grid[...,0]=-8.;grid[...,2]=8.
        raster=gaussian.Rasterizer(points,(w,h))
        view=raster.view(accelerate._tensor(grid))[0,14].cpu().numpy()
        for i,x in enumerate((14,18,22,24)):
            np.testing.assert_allclose(view[x,:3],.5*points[i,3:6],atol=1.e-6)

    def test_missing_rays_and_occluded_clipping(self):
        # A clipped white background must not tint the dark centre. The
        # white plane ends at the frame edges, exposing empty pupil rays.
        w,h=89,71
        front=plane(w,h,.75,.04)
        front=front[abs(front[:,0]-.5)<.18]
        far=plane(w,h,.25,1.)
        cloud=np.concatenate([front,far])
        scene=Scene(None,.5,(.5,.5),35.,cloud)
        from bokeh.matching import phone
        bank=SimpleNamespace(wh=(w,h),preview=True,stats=Stats(),limit=30,
                             pair=lambda q:(0.,18*(.75-q)),s=Settings(),coords=lambda x,y:(0.,0.),
                             forward=lambda q,f,t:np.stack([phone(9.,0.,0.)]*3),
                             fitted=lambda q,f,t:np.ones((3,1,1),'f'))
        pupil=gaussian.disc(32,18,.75)
        pupil[...,4]/=32
        rgb=np.ones((h,w,3),'f')
        depth=np.full((h,w),.25,'f')
        loss=Clipping(None,np.ones_like(depth),np.zeros_like(depth))
        with patch('bokeh.pupil_grid.grids',return_value=np.stack([pupil]*3)):
            alpha=np.zeros_like(depth)
            alpha[:,28:61]=1.
            out=gaussian.integrate(scene,bank,.04*rgb,rgb,alpha,3*depth,depth,lambda _:None,
                                    loss,None,None)
        np.testing.assert_allclose(out[:,0:15],1.,atol=1.e-5)
        np.testing.assert_allclose(out[:,40:48],.04,atol=.002)
        self.assertLessEqual(loss.cells[:,40:48].max(),8)
        self.assertTrue((loss.cells[:,:15]==255).all())
        self.assertEqual(bank.stats.pupil_views,32)

    def test_aperture_variance_and_local_registration(self):
        p=plane(3,3,.7,.3)[:1]
        raster=gaussian.Rasterizer(p,(32,32),.4)
        bank=SimpleNamespace(stats=Stats(scale=2.),pair=lambda q:(3.,10.*(2.-q)))
        # The target is broader than the source. Recovered radiance and
        # geometry must now use the same uncontracted pupil.
        rays=np.zeros((2,2,2,5),'f')
        rays[...,4]=.5
        rays[0,...,0]=-20.;rays[0,...,2]=20.
        rays[1,...,0]=20.;rays[1,...,2]=-20.
        a=np.full((3,3),.7,'f')
        registered=2*a
        registered[0,0]+=.1
        gaussian._transfer(raster,accelerate._tensor(rays),bank,((a,registered),(a,a)))
        np.testing.assert_allclose(raster.relative.cpu().numpy()[0],[.75,1.,0,0],atol=1.e-5)
        np.testing.assert_array_equal(raster.points.cpu().numpy(),p)
