"""Finite-focus APO 35 transport from measured prescription in Lens Bench.
Fields are in mm. Distances are measured from the entrance pupil.
"""
import json
import subprocess
from functools import lru_cache
import numpy as np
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


def bundle(tab,field,count=32768):
    """Mirrored, area-stratified quadrature. Return RGB x ray x (a,b,c,d,w)."""
    if count%2 or count<2:raise ValueError('use an even ray count')
    _,H,J,K,_=tab.shape
    u=min(H-1,max(0.,field*(H-1)))
    i=min(H-2,int(u))
    p=(tab[:,i]*(i+1-u)+tab[:,i+1]*(u-i)).astype('f')
    ids=np.arange(count//2)
    angle=(ids*.6180339887498949%1)*(J-1)
    rho=np.sqrt((ids+.5)/len(ids))*(K-1)
    a=angle.astype(int)
    b=rho.astype(int)
    s=(angle-a).astype('f')[None,:,None]
    t=(rho-b).astype('f')[None,:,None]
    v=(1-s)*(p[:,a,b]*(1-t)+p[:,a,b+1]*t)+s*(p[:,a+1,b]*(1-t)+p[:,a+1,b+1]*t)
    result=np.concatenate([v,v],1)
    result[:,len(ids):,1:4:2]*=-1
    result[...,4]/=result[...,4].sum(1,keepdims=True,dtype='d')
    return result


def rays(b,q,pitch,theta):
    a,bx,c,d,w=b.transpose(2,0,1)
    radial=(a*q+c)/pitch
    tangent=(bx*q+d)/pitch
    u,v=np.cos(theta),np.sin(theta)
    return u*radial-v*tangent,v*radial+u*tangent,w


def raster(x,y,w,half,footprint=.4):
    """Mass-conserving pixel-area tent, centered pixel coordinate convention."""
    if max(abs(x).max(),abs(y).max())>=half:raise ValueError('truncated PSF')
    z=2*half+1
    i=np.floor(x).astype(int)
    j=np.floor(y).astype(int)
    u=np.clip((x-i-.5)/footprint+.5,0,1)
    v=np.clip((y-j-.5)/footprint+.5,0,1)
    a=(j+half)*z+i+half
    f=0.
    for dx,cf in ((0,1-u),(1,u)):
        for dy,rf in ((0,1-v),(z,v)):
            f=f+np.bincount(a+dx+dy,w*cf*rf,minlength=z*z).reshape(z,z)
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
