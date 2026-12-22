"""Finite-focus APO 35 transport from measured prescription in Lens Bench.
Fields are in mm. Distances are measured from the entrance pupil.
"""
import json
import subprocess
from functools import lru_cache
import numpy as np
from numba import njit
from .config import ROOT, NODE, LENSES, NO_WINDOW


def quadrature(n):
    if n%2:raise ValueError('Simpson rule requires an even interval count')
    a=np.full(n+1,2.)
    a[1::2]=4
    a[[0,-1]]=1
    return a/(3*n)


@lru_cache(6)
def table(focus,aperture,H=48,J=48,K=16):
    args=[NODE,ROOT/'tools/apo.cjs',LENSES,*map(str,[1000/focus,aperture,H,J,K])]
    child=subprocess.run(args,capture_output=True,timeout=100,creationflags=NO_WINDOW)
    if child.returncode:raise ValueError(child.stderr.decode(errors='replace')[:600])
    info=json.loads(child.stderr)
    p=np.frombuffer(child.stdout,'<f8').reshape(3,H+1,J+1,K+1,5).copy()
    # Projected solid angle times polar area Jacobian. Normalize illumination,
    # register to green with the local derivative of the image height map.
    w=p[...,4]*np.outer(quadrature(J),quadrature(K)*np.linspace(0,2,K+1))
    slope=p[...,2]+p[...,0]*(focus/1000)
    mean=((w*slope).sum((2,3))/w.sum((2,3)))[1]
    h=np.linspace(0,21.6,H+1)
    radial=-np.gradient(h)/np.gradient(mean)
    tangential=np.divide(-h,mean,out=radial.copy(),where=h>0)
    if not np.all((radial>25)&(radial<50)):raise ValueError('invalid plate scale')
    p[...,2]-=mean[None,:,None,None]
    p[...,:4]*=np.stack([radial/1000,tangential/1000,radial,tangential],1)[None,:,None,None,:]
    p[...,4]/=w.sum((2,3))[:,0,None,None,None]
    return p.astype('f'),info


@lru_cache(16)
def _polar(J,K,count):
    ids=np.arange(count//2)
    angle=(ids*.6180339887498949%1)*(J-1)
    rho=np.sqrt((ids+.5)/len(ids))*(K-1)
    a=angle.astype(int)
    b=rho.astype(int)
    s=(angle-a).astype('f')
    t=(rho-b).astype('f')
    return a,b,s,t


@njit(cache=True,nogil=True)
def _mirror(p,a,b,s,t):
    # Fuse four gathers, bilinear interpolation and reflection. The weights
    # stay in the same order as the reference, including float32 rounding.
    n=len(a)
    result=np.empty((3,2*n,5),np.float32)
    one=np.float32(1)
    for c in range(3):
        for j in range(n):
            x,y=a[j],b[j]
            u,v=s[j],t[j]
            for k in range(5):
                left=p[c,x,y,k]*(one-v)+p[c,x,y+1,k]*v
                right=p[c,x+1,y,k]*(one-v)+p[c,x+1,y+1,k]*v
                value=(one-u)*left+u*right
                result[c,j,k]=value
                result[c,n+j,k]=-value if k==1 or k==3 else value
    return result


def bundle(tab,field,count=32768):
    """Mirrored, area-stratified quadrature. Return RGB x ray x (a,b,c,d,w)."""
    if count%2 or count<2:raise ValueError('use an even ray count')
    channels,H,J,K,terms=tab.shape
    if channels!=3 or terms!=5 or min(H,J,K)<2:raise ValueError('invalid lens table')
    u=min(H-1,max(0.,field*(H-1)))
    i=min(H-2,int(u))
    p=(tab[:,i]*(i+1-u)+tab[:,i+1]*(u-i)).astype('f')
    result=_mirror(p,*_polar(J,K,count))
    result[...,4]/=result[...,4].sum(1,keepdims=True,dtype='d')
    return result


def rays(b,q,pitch,theta):
    a,bx,c,d,w=b.transpose(2,0,1)
    radial=(a*q+c)/pitch
    tangent=(bx*q+d)/pitch
    u,v=np.cos(theta),np.sin(theta)
    return u*radial-v*tangent,v*radial+u*tangent,w


@njit(cache=True,nogil=True)
def _deposit(x,y,w,half,footprint):
    side=2*half+1
    accum=np.zeros((side,side),np.float64)
    for k in range(len(x)):
        X,Y=float(x[k]),float(y[k])
        i,j=int(np.floor(X)),int(np.floor(Y))
        u=min(1.,max(0.,(X-i-.5)/footprint+.5))
        v=min(1.,max(0.,(Y-j-.5)/footprint+.5))
        i+=half
        j+=half
        m=w[k]
        accum[j,i]+=m*(1-u)*(1-v)
        accum[j,i+1]+=m*u*(1-v)
        accum[j+1,i]+=m*(1-u)*v
        accum[j+1,i+1]+=m*u*v
    return accum


def raster(x,y,w,half,footprint=.4):
    """Mass-conserving pixel-area tent, centered pixel coordinate convention."""
    # Validate bounds before the compiled scatter, including NaN coordinates.
    if x.ndim!=1 or x.shape!=y.shape or w.shape!=x.shape or not x.size or not footprint>0:
        raise ValueError('invalid PSF samples')
    if not (abs(x).max()<half and abs(y).max()<half):raise ValueError('truncated PSF')
    f=_deposit(x,y,w,half,footprint)
    return f/f.sum()


def psfs(data,half,shrink=0.):
    x,y,w=data
    if shrink:
        cx=(x*w).sum(1,keepdims=True)
        cy=(y*w).sum(1,keepdims=True)
        vx=x-cx
        vy=y-cy
        r2=2*((vx**2+vy**2)*w).sum(1,keepdims=True)
        scale=np.sqrt(np.maximum(.01,1-shrink**2/np.maximum(1.e-10,r2)))
        x=cx+scale*vx
        y=cy+scale*vy
    return np.stack([raster(*args,half) for args in zip(x,y,w)])
