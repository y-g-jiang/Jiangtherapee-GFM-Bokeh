"""Predict withheld RAW photosites with different pupil and source models."""
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from scipy.ndimage import gaussian_filter
from bokeh.apo import raster
from bokeh.matching import _disc
from bokeh.emitter import grid,stamps
from .benchmark import R


def pupil(r,cut,theta,coma=0.,sphere=0.,stretch=1.,count=16384,half=18):
    """Primary coma + primary spherical aberration in signed defocus units."""
    u,v=_disc(count)
    keep=u**2+(v-2*cut)**2<=1.
    u,v=u[keep],v[keep]
    v=v-cut
    r2=u*u+v*v
    a=1+sphere*(r2-1)
    # gradient of v*(u^2+v^2-1), omitting a constant tilt
    x=r*(u*a+2*coma*u*v)/stretch
    y=r*(v*a+coma*(r2+2*v*v-1))*stretch
    t,c=np.sin(theta),np.cos(theta)
    return raster(t*x-c*y,-c*x-t*y,np.ones_like(x),half,1.)


def background(width,spacing):
    # Nonnegative first-order tensor splines. Resolve low-frequency structure
    # in the surrounding light rather than assuming it is all one emitter.
    v=np.linspace(0,spacing,width)
    w=np.maximum(0,1-abs(v[:,None]-np.arange(spacing+1)))
    return np.einsum('ij,kl->ikjl',w,w).reshape(width*width,-1)


def design(width,coords,p,span):
    return np.c_[stamps(p,width,coords),background(width,span)]


def holdout(shape,mask,fold=0):
    i,j=np.indices(shape)
    val=((i//2+2*(j//2))%5)==fold
    return mask&~val,mask&val


def fit(M,y,m,sigma,train=None):
    if train is None:train=m
    A=M[train.ravel()]
    b=y[train]
    sd=np.sqrt(sigma[0]*np.maximum(.006,b)+sigma[1])
    include=np.ones_like(b,bool)
    for _ in range(6):
        x=nnls((A/sd[:,None])[include],(b/sd)[include],maxiter=1500)[0]
        live=(b<1)|(A@x<1)
        if np.array_equal(live,include):break
        include=live
    pred=(M@x).reshape(y.shape)
    error=(np.where(y>=1,np.minimum(pred,1),pred)-y)/np.sqrt(
            sigma[0]*np.maximum(.006,np.minimum(1,pred))+sigma[1])
    return x,pred,error


def score(err,mask):
    e=err[mask]
    return float(np.sqrt(np.mean(e**2)))


def alternatives(theta,radius=R):
    for factor in (.90,.97,1.04):
        for cut in (0.,.085):
            for sphere in (0.,.16,-.13):
                for coma in (0.,-.075,.075):
                    yield (factor,cut,sphere,coma),pupil(radius*factor,cut,theta,coma,sphere)


def test(y,m,sigma,theta):
    train,val=holdout(y.shape,m)
    i,j=np.indices(m.shape)-len(y)//2
    for rad,span in [(0,1),(6,1),(6,4),(10,4)]:
        rows=[]
        for param,p in alternatives(theta):
            coords=grid(rad,2)
            M=design(len(y),coords,p,span)
            x,pred,err=fit(M,y,m,sigma,train)
            rows.append((score(err,train),score(err,val),score(err,val&(i*i+j*j<225)),param))
        best=min(rows,key=lambda r:r[0])
        nominal=min([row for row in rows if not any(row[3][2:])],key=lambda r:r[0])
        print(rad,span,'conventional',np.round(nominal[:3],2),nominal[3],
            'aberration',np.round(best[:3],2),best[3])
