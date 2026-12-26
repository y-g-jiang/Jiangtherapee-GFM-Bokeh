"""Visibility and colour regression tests without SHARP or private photographs."""
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from bokeh.clipping import Clipping
from bokeh.matching import phone
from bokeh.plates import matte, separate
from bokeh.render import _foreground, _planes, _weight
from bokeh.scene import _depth_gap, _local_cut, _splat
from bokeh.visibility import blur


def cloud(q,opacity=.998):
    h,w=q.shape
    y,x=np.indices(q.shape)
    points=np.zeros((q.size,10),'f')
    points[:,0]=(x.ravel()+.5)/w
    points[:,1]=(y.ravel()+.5)/h
    points[:,2]=q.ravel()
    points[:,3:6]=.3
    points[:,6]=opacity
    points[:,7]=.015/w**2
    points[:,9]=.015/h**2
    return points[np.argsort(-points[:,2])]


class Surfaces(unittest.TestCase):
    def test_split_a_local_edge_on_either_side_of_histogram_cut(self):
        q=np.full((53,91),.32,'f')
        q[:,45:]=.68
        pts=cloud(q)
        for prior in (.18,.85):
            cut=_local_cut(pts,91,53,prior)
            near,rear=_splat(pts,91,53,cut)
            self.assertTrue((near[:,45:49,4]>.99).all())
            self.assertTrue((rear[:,41:45,4]>.99).all())
            self.assertFalse(near[:,41:45,4].any())

    def test_no_new_layer_on_a_ramp_or_in_a_hole(self):
        q=np.linspace(.25,.46,83,dtype='f')[None,:].repeat(49,axis=0)
        pts=cloud(q)
        cut=_local_cut(pts,83,49,.12)
        np.testing.assert_allclose(cut,.12,atol=.002)
        pts=cloud(np.full_like(q,.75))
        cut=_local_cut(pts[pts[:,0]<.5],83,49,.12)
        np.testing.assert_allclose(cut,.12,atol=.002)

    def test_two_surfaces_keep_depth_order_and_hidden_colour(self):
        q=np.full((11,13),.64,'f')
        a,b=cloud(q,.35),cloud(q*.5)
        a[:,3:6]=(.8,.2,.1)
        table=np.concatenate((a,b))
        # The translucent surface is visible over a second, opaque layer.
        layers=_splat(table,13,11,np.full_like(q,.5))
        for layer,depth,c in zip(layers,[.64,.32],[a[0,3:6],b[0,3:6]]):
            np.testing.assert_allclose(layer[...,3]/layer[...,4],depth,atol=1e-6)
            np.testing.assert_allclose(layer[5,6,:3]/layer[5,6,4],c,atol=1e-6)

    def test_repeated_depth_reversals_have_less_support_than_one_edge(self):
        q=np.full((41,81),.3,'f')
        q[:,40:]=.7
        one=_local_cut(cloud(q),81,41,.17)
        q[:]=np.where(np.arange(81)%8<4,.7,.3)
        net=_local_cut(cloud(q),81,41,.17)
        self.assertLess(abs(net[:,24:56]-.17).mean(),.1*abs(one[:,40]-.17).mean())

    def test_constant_layer_and_empty_support(self):
        q=np.full((23,31),.72,'f')
        bank=SimpleNamespace(preview=False,s=SimpleNamespace(focus=.5),
                             pair=lambda z:(0.,40*(.5-z)))
        self.assertEqual(_planes(q,np.zeros_like(q),bank),[])
        self.assertEqual(_planes(q,np.ones_like(q),bank),[(float(q[0,0]),None)])

    def test_middle_surface_does_not_switch_sheets_next_to_an_occluder(self):
        q=np.full((65,193),.28,'f')
        q[:,45:]=.70
        for nearest in (.83,1.8):
            q[:,116:]=nearest
            pts=cloud(q)
            cut=_local_cut(pts,193,65,.48)
            front,rear=_splat(pts,193,65,cut)
            self.assertTrue((front[:,46:,4]>.99).all())
            self.assertFalse(rear[:,46:,4].any())
            gap,_=_depth_gap(q,q>.48)
            self.assertTrue(.70<gap<nearest)

    def test_front_disc_reveals_middle_surface_and_preserves_its_clipping(self):
        # An in-focus opaque middle plane covers a distant wall. At the
        # internal silhouette only the front object's pupil can change RGB.
        y,x=np.indices((73,129))
        mask=(x>48+y//3).astype('f')
        q=.7+.15*mask
        alpha=np.ones_like(mask)
        rgb=np.repeat((.03+.51*mask)[...,None],3,axis=2)
        disc=phone(6.,0.,0.,count=8192)
        identity=np.zeros_like(disc)
        identity[len(disc)//2,len(disc)//2]=1.
        bank=SimpleNamespace(preview=True,limit=16,s=SimpleNamespace(focus=.7),
                             coords=lambda x,y:(0.,0.),pair=lambda z:(0.,40*(.7-z)),
                             fitted=lambda z,f,t:np.stack([disc if z>.8 else identity]*3))
        loss=Clipping(None,near=1.-mask)
        gap=_depth_gap(q,alpha>.5)
        lit,opacity=_foreground(rgb,alpha,q,gap,bank,lambda _:None,loss)
        expected=blur(mask,disc)
        np.testing.assert_allclose(opacity,1.,atol=2.e-5)
        np.testing.assert_allclose(lit[...,0],.03+.51*expected,atol=2.e-5)
        np.testing.assert_allclose(lit[...,0]*loss.near,.03*(1.-expected),atol=2.e-5)

        # A tiny projected transmittance is not a hole in the sheet behind
        # the occluder. Changing the distant wall must have negligible effect.
        alpha.fill(.99998)
        lit,opacity=_foreground(rgb,alpha,q,gap,bank,lambda _:None,None)
        np.testing.assert_allclose(opacity,1.,atol=5.e-5)
        np.testing.assert_allclose(lit[...,0],.03+.51*expected,atol=5.e-5)

        # At zero blur, extrapolation cannot add light to observed pixels.
        bank.fitted=lambda z,f,t:np.stack([identity]*3)
        alpha.fill(.83)
        lit,opacity=_foreground(rgb,alpha,q,gap,bank,lambda _:None,None)
        np.testing.assert_allclose(opacity[...,0],alpha,atol=2.e-5)
        np.testing.assert_allclose(lit,rgb*alpha[...,None],atol=2.e-5)

    def test_blur_samples_cover_rare_background_without_sharp_image(self):
        # Quantiles alone can skip nearly all of the middle of a lawn.
        q=np.array([.1]*5000+[.3]*40+[.5]*5000,dtype='f')
        for preview in (False,True):
            bank=SimpleNamespace(preview=preview,s=SimpleNamespace(focus=.5),
                                 pair=lambda z:(0.,40*(.5-z)))
            nodes=_planes(q,np.ones_like(q),bank)
            self.assertLessEqual(len(nodes),12 if preview else 22)
            weights=np.stack([_weight(q,z,limits) for z,limits in nodes])
            np.testing.assert_allclose(weights.sum(0),1.,atol=1.e-6)
            for i,(z,_) in enumerate(nodes):
                if 40*abs(z-.5)<3:self.assertEqual(weights[i,5000],0.)


class Mixtures(unittest.TestCase):
    def test_exact_mixture_recovers_faint_strand_and_over_range_source(self):
        a=np.zeros((37,53),'f')
        a[:,:10]=1.
        a[:,15]=.018
        a[:,31]=.1
        shape=(*a.shape,3)
        f=np.full(shape,[.018,.025,.055],'f')
        b=np.full(shape,[.23,.7,1.5],'f')
        obs=a[...,None]*f+(1.-a[...,None])*b
        front,rear=separate(obs,a,f,b,np.zeros_like(obs))
        np.testing.assert_allclose(front[a>0],f[a>0],atol=1.e-6)
        np.testing.assert_allclose(rear,b,atol=1.e-6)

    def test_conservation_including_active_limits_and_aperture_covariance(self):
        rng=np.random.default_rng(124)
        a=rng.random((265,39),dtype='f')
        a[:5]=np.array([0.,1.e-6,.5,.999999,1.],dtype='f')[:,None]
        y,cov,f,b=rng.random((4,*a.shape,3),dtype='f')
        cov=(cov-.5)*.16
        front,rear=separate(y,a,f*3,b*2,cov)
        for layer in (front,rear):
            self.assertTrue(np.isfinite(layer).all())
            self.assertGreaterEqual(layer.min(),0.)
        pred=a[...,None]*front+(1.-a[...,None])*rear
        np.testing.assert_allclose(pred,np.maximum(0.,y+cov),atol=1.e-6)
        np.testing.assert_allclose(rear[4],b[4]*2,atol=1.e-6)

    def test_thin_dark_strand_with_neighbouring_white_clothing(self):
        a=np.zeros((51,69),'f')
        a[:,:15]=1.
        a[23:26,12:57]=.97
        fore=np.full((*a.shape,3),.85,'f')
        fore[23:26]=.012
        bg=np.full_like(fore,.11)
        observed=a[...,None]*fore+(1.-a[...,None])*bg
        alpha,_,donor=matte(observed,a,None,None)
        self.assertLess(donor[24,36].max(),.06)
        self.assertGreater(alpha[24,36],.90)

    def test_defocus_of_background_texture_next_to_a_false_wisp(self):
        # A textured surface with no actual foreground in the test area.
        # The opacity prior is slightly nonzero. A single spike also
        # happens to agree with a possible white foreground.
        rng=np.random.default_rng(319)
        background=rng.uniform(.16,.24,(53,77,3)).astype('f')
        background[25,25]=.28
        a=np.full(background.shape[:2],.10,'f')
        bg=np.full_like(background,.2)
        front,rear=separate(background,a,np.ones_like(bg),bg,np.zeros_like(bg))
        def lens(v):return cv2.GaussianBlur(v,(0,0),4)
        a=a[...,None]
        truth=lens(background)
        new=a*front+(1.-a)*lens(rear)
        direct=np.maximum(0.,background-(1.-a)*bg)+(1.-a)*lens(bg)
        self.assertLess(abs(new-truth).mean(),.12*abs(direct-truth).mean())
        self.assertLess(abs(new[25,25]-truth[25,25]).max(),.005)
