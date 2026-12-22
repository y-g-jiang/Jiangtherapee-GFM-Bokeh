"""Joint source-target projection. Unknown pupil, unknown clipped-core mass.

The latent is never required to be sparse. Dual witnesses certify the actual
step against the convex hull even when the inner active set remains small.
"""
from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft2,irfft2,next_fast_len
from .emitter import unit
from .support import _closest


@dataclass
class Dual:
    image:np.ndarray
    gain:float
    energy:float
    residual:float
    status:str
    iterations:int


def joint(obs,baseline,family,target,clipped,*,tolerance=.02,scale=.03,steps=28,bins=12):
    """The normalized source distribution lies in conv(obs, e_i for i clipped)
    plus a zero-sum signed bias of total variation <= tolerance. A common
    coordinate system, an isolated finite nonnegative source and a source
    measurement containing all the emitted light are essential. Return shape,
    never estimate or change total exposure here.
    """
    b=unit(baseline)
    t=unit(target)
    p=np.stack([unit(x) for x in family]) if family.ndim==3 else unit(family)[None]
    m=len(obs)
    n=len(b)
    if scale<=0 or not 0<=tolerance<=1:raise ValueError('invalid tolerance')
    if (n<m+len(t)-1 or not all(a.shape[-2:]==(a.shape[-1],)*2 and a.shape[-1]%2 for a in [b,obs,t,p])
        or clipped.shape!=obs.shape):raise ValueError('invalid support')
    # Keep separate grids. Restrict latent emitter sites to the observed crop.
    h=len(t)//2
    r=p.shape[-1]//2
    w=m+2*r
    start=(n-m)//2
    y=np.pad(unit(obs),r)
    hits=np.flatnonzero(np.pad(clipped,r).ravel())
    def correlate(k,sz,offset):
        size=next_fast_len(sz,real=True)
        transform=rfft2(k,s=(size,size)).conj()
        def dot(d):
            a=irfft2(transform*rfft2(d,s=(size,size)),s=(size,size))
            # Circular correlation has no wrap here. Each selected shift
            # places every nonzero tap inside the padded observation.
            return a[...,offset:offset+m,offset:offset+m]
        return dot
    T=correlate(t,n,start-h)
    P=correlate(p,w,0)
    # Sum over level sets. Clipped pixels get their own bin. This is a
    # relaxation of pixelwise equality. Its adjoint broadcasts a potential
    # on the bins. The non-separable search then has only O(bins) free data.
    labels=np.minimum(bins-1,np.floor(bins*np.sqrt(y/y.max())).astype(int))
    if hits.size:labels.ravel()[hits]=bins
    def pool(v):
        return np.bincount(labels.ravel(),v.ravel(),minlength=bins+1)
    def vertex(u,potential):
        v=potential[labels]
        g=T(u)+P(v)
        j,iy,ix=np.unravel_index(g.argmin(),g.shape)
        q=float(g[j,iy,ix])
        normal=np.sum(y*v)
        site=hits[np.argmax(v.ravel()[hits])] if hits.size else -1
        if site>=0 and v.ravel()[site]>normal:
            top=v.ravel()[site]
            a=np.zeros_like(y)
            a.ravel()[site]=1.
        else:
            top=normal
            a=y.copy()
        # L1 bias corresponds to moving at most tolerance units of mass.
        # Include the extremal bias in the search, not the output image.
        if tolerance>0:
            a.ravel()[v.argmax()]+=tolerance
            a.ravel()[v.argmin()]-=tolerance
        bound=q-np.sum(b*u)-top-tolerance*np.ptp(v)
        x0=start+ix-h
        y0=start+iy-h
        delta=-b.copy()
        delta[y0:y0+2*h+1,x0:x0+2*h+1]+=t
        diff=-a
        diff[iy:iy+2*r+1,ix:ix+2*r+1]+=p[j]
        return bound,np.concatenate([delta.ravel(),scale*pool(diff)])
    V=[vertex(-b,-scale*pool(y))[1]]
    weights=np.ones(1)
    best=0.
    output=b
    energy=np.inf
    err=np.inf
    for k in range(steps):
        weights=_closest(V,weights)
        d=weights@np.asarray(V)
        u=d[:b.size].reshape(b.shape)
        v=d[b.size:]*scale
        norm=np.sum(u*u)
        energy=min(energy,float(d@d))
        err=min(err,float(np.linalg.norm(v)/scale**2))
        # A separating direction in the source domain alone is a witness
        # against the model. Passing this check is not proof of feasibility.
        low,a=vertex(u,v)
        pure=vertex(np.zeros_like(b),v)[0] if (k in (4,steps-1) or low>norm) else -1.
        if pure>2.e-12:
            return Dual(b,0.,energy,err,'inconsistent source',k+1)
        low-=2.e-13
        step=np.clip(low/max(1.e-40,norm),0.,1.)
        gain=step*(2.*low-step*norm)
        if gain>best:
            output=b+step*u
            best=gain
        if energy<best*1.001+1.e-13:break
        V.append(a)
        weights=np.r_[weights,0.]
    return Dual(unit(output),float(best),energy,err,'improved' if best else 'no change',k+1)
