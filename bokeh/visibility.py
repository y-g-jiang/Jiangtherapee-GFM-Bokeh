"""Joint pupil integration on a finite patch. All images in linear light."""
import numpy as np
import cv2
from numba import njit
from .matching import _disc
from .apo import rays


def mobile_pair(near,far,angle,cut=.0,count=256):
    x,y=_disc(count)
    ok=x*x+(y-2*cut)**2<=1.
    c,s=np.cos(angle),np.sin(angle)
    u=x[ok]*s-y[ok]*c
    v=-x[ok]*c-y[ok]*s
    w=np.full(len(u),1/len(u))
    return np.stack([u*near,v*near,u*far,v*far,w],1).astype('f')


def optical_pair(bundle,near,far,pitch,theta,channel=1):
    ax,ay,w=rays(bundle,near,pitch,theta)
    bx,by,_=rays(bundle,far,pitch,theta)
    return np.ascontiguousarray(np.stack([ax,ay,bx,by,w],2)[channel],dtype='f')


@njit(cache=True,inline='always')
def _sample(a,x,y):
    h,w=a.shape
    x=max(0.,min(w-1.00001,x))
    y=max(0.,min(h-1.00001,y))
    ix=int(x)
    iy=int(y)
    u=x-ix
    v=y-iy
    return (1-v)*(a[iy,ix]*(1-u)+a[iy,ix+1]*u)+v*(a[iy+1,ix]*(1-u)+a[iy+1,ix+1]*u)


@njit(cache=True,nogil=True)
def _cov(alpha,far,pairs,where):
    """Skip homogeneous interiors. RGB shares the ray index for a mobile pupil."""
    n=len(pairs)
    h,w,c=far.shape
    out=np.zeros((h,w,c),np.float32)
    for idx in where:
        y=idx//w
        x=idx%w
        a=0.
        b0=0.
        b1=0.
        b2=0.
        ab0=0.
        ab1=0.
        ab2=0.
        for j in range(n):
            dx,dy,bx,by,m=pairs[j]
            z=_sample(alpha,x-dx,y-dy)
            a+=z*m
            f=_sample(far[:,:,0],x-bx,y-by)*m
            b0+=f
            ab0+=z*f
            if c==3:
                g=_sample(far[:,:,1],x-bx,y-by)*m
                b1+=g
                ab1+=z*g
                q=_sample(far[:,:,2],x-bx,y-by)*m
                b2+=q
                ab2+=z*q
        out[y,x,0]=ab0-a*b0
        if c==3:
            out[y,x,1]=ab1-a*b1
            out[y,x,2]=ab2-a*b2
    return out


def covariance(alpha,far,pairs,tol=1.e-5,where=None):
    if alpha.shape!=far.shape[:2] or min(alpha.shape)<2:raise ValueError('bad planes')
    if where is None:
        rad=int(np.ceil(abs(pairs[:,:2]).max()))
        if rad==0:return np.zeros_like(far)
        k=np.ones((2*rad+1,2*rad+1),'uint8')
        where=cv2.dilate(alpha,k)-cv2.erode(alpha,k)>tol
    f=far[...,None] if far.ndim==2 else far
    if f.shape[-1] not in (1,3):raise ValueError('expected mono or RGB')
    z=_cov(alpha,f,pairs,np.flatnonzero(where))
    return z[...,0] if far.ndim==2 else z


def marginal(pairs,near=True):
    """PSF of the exact bilinear interpolant used by covariance()."""
    from .apo import raster
    x,y,w=pairs[:,[0,1,4] if near else [2,3,4]].astype(float).T
    d=1+int(np.ceil(max(np.max(abs(x)),np.max(abs(y)))))
    return raster(x,y,w,d,1.)


def blur(image,h):
    return cv2.filter2D(image,-1,h[::-1,::-1],borderType=cv2.BORDER_REPLICATE)


def coupled(y,alpha,far,near_kernel,far_kernel,src,dst,source_proxy=None):
    """Relative visibility for constant near and far disparities.
    y is the single observation. far is the observed, *already blurred* rear
    layer. alpha is a geometric (pre-source-blur) opacity estimate. Optional
    source_proxy is a sharper local approximation used only for covariance.
    """
    bs=far
    b=bs if source_proxy is None else source_proxy
    As=blur(alpha,marginal(src))
    At=blur(alpha,marginal(dst))
    Cs=covariance(alpha,b,src)
    Ct=covariance(alpha,b,dst)
    if y.ndim==3:As,At=As[...,None],At[...,None]
    seen=y-(1.-As)*bs
    ft=blur(seen,near_kernel)
    bt=blur(bs,far_kernel)
    independent=ft+(1.-At)*bt
    dest_only=independent-Ct
    dual=dest_only+blur(Cs,near_kernel)
    return independent,dest_only,dual
