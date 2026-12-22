"""Patchwise separation witnesses. No boundary condition on the scene.
Every pixel in the surrounding halo is an independent nuisance variable.
"""
import numpy as np
from scipy.fft import rfft2,irfft2,next_fast_len


def exclude(y,kernels,eps,cap=1.,steps=36):
    """Return one lower bound on minimum observation L-infinity error per PSF.
    If all bounds exceed eps we can reject this finite family.
    A negative or zero bound provides no evidence in either direction.
    """
    y=np.asarray(y,'d')
    kernels=np.asarray(kernels,'d')
    if kernels.ndim==2:kernels=kernels[None]
    if y.ndim!=2 or kernels.ndim!=3 or not y.size or not kernels.size or not np.isfinite(y).all():raise ValueError('dimensions')
    if np.any(kernels<0) or not np.isfinite(kernels).all() or not np.allclose(kernels.sum((1,2)),1.):
        raise ValueError('expected nonnegative normalized PSFs')
    if min(eps,cap)<0 or not np.isfinite(cap+eps) or not steps>0:raise ValueError('invalid bounds')
    h,w=y.shape
    n,a,b=kernels.shape
    shape=(next_fast_len(h+a-1,real=True),next_fast_len(w+b-1,real=True))
    H=rfft2(kernels,s=shape)
    def adj(d):return irfft2(rfft2(d,s=shape)*H.conj(),s=shape)
    def project(t):return irfft2(rfft2(t)*H,s=shape)[:,:h,:w]
    # Circular padding serves only to pack the free halo in wraparound order.
    # The observed top-left window never sees two copies of one unknown.
    bnd=np.zeros(n)
    t=np.full((n,*shape),np.clip(y.mean(),0,cap))
    x=t
    axis=(1,2)
    for j in range(steps):
        residual=y[None]-project(t)
        d=np.sign(residual)*np.maximum(0.,abs(residual)-eps)
        g=adj(d)
        if j%4==0 or j==steps-1:
            L=np.abs(d).sum(axis)
            v=(d*y).sum(axis)-cap*np.maximum(g,0).sum(axis)
            # Make the decision in float64 with numerical slack. No dependence
            # on optimizer convergence or the choice of stopping criterion.
            low=v/np.maximum(L,1e-16)-2e-10*(1+cap+abs(y).max())
            bnd=np.maximum(low,bnd)
            if np.all(bnd>eps):break
        prev=x
        x=np.clip(t+g,0,cap)
        t=x+j/(j+3.)*(x-prev)
    return bnd
