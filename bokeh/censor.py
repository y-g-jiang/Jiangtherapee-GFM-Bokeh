"""One-sided transport for censored compact sources of unbounded intensity."""
from dataclasses import dataclass
import numpy as np
from scipy.signal import fftconvolve
from .emitter import unit
from .support import _closest


@dataclass
class Shell:
    image:np.ndarray
    gain:float
    flux:float
    upper:float
    atoms:int
    status:str


def support_disk(size,radius,displacement=(0.,0.)):
    y,x=np.indices((size,size),dtype=float)-size//2
    return (x-displacement[0])**2+(y-displacement[1])**2<=radius**2


def protect(baseline,target,allowed,minimum,maximum=np.inf,steps=18):
    """Project onto the target hull with only support and mass information.

    The unknown source can be any nonnegative image supported on allowed.
    Its mass is in [minimum,maximum]. An infinite maximum is permitted.
    The support oracle uses FFT cross-correlation instead of a dense matrix.
    """
    b=np.asarray(baseline,float)
    t=unit(target)
    n=len(b)
    if (not 0<=minimum<=maximum or not np.isfinite(minimum)
        or n%2!=1 or len(t)%2!=1 or b.shape!=allowed.shape or b.shape!=(n,n)
        or not np.isfinite(b).all() or not allowed.any()):
        raise ValueError('invalid support or mass')
    h=len(t)//2
    yy,xx=np.where(allowed)
    if min(yy.min(),xx.min(),n-1-yy.max(),n-1-xx.max())<h:
        raise ValueError('clipped support')
    def stamp(i):
        v=np.zeros_like(b)
        y,x=yy[i],xx[i]
        v[y-h:y+h+1,x-h:x+h+1]=t
        return v
    def support(d):return fftconvolve(d,t[::-1,::-1],mode='same')[yy,xx]
    if minimum==0 and b.max()==0:return Shell(b,0.,0.,0.,0,'zero')
    vertex=stamp(np.argmax(support(b)))
    intensity=np.clip(np.sum(b*vertex)/np.sum(t*t),minimum,maximum)
    atoms=[(vertex*intensity-b).ravel()]
    weights=np.ones(1)
    best=0.
    upper=np.inf
    output=b
    for _ in range(steps):
        weights=_closest(atoms,weights)
        d=(weights@np.asarray(atoms)).reshape(b.shape)
        g=support(d)
        norm2=float(np.sum(d*d))
        upper=min(upper,norm2)
        if upper<1.e-22:break
        # For unbounded flux, the update must have nonnegative correlation
        # against every allowable shifted target kernel. DC tilt only inside
        # the union of the allowed supports, never across the entire photo.
        slack=2.e-12*(1+np.max(abs(d)))
        if not np.isfinite(maximum) and g.min()<slack:
            # Smallest tilt along a feasible source mixture covering the
            # support. A constant on the union has exactly unit correlation.
            if 'cover' not in locals():
                cover=fftconvolve(allowed.astype(float),(t>0).astype(float),mode='same')>.5
            d=d+(slack-g.min())*cover
            g=support(d)
        corr=float(g.min())-slack*.25
        if corr>=0 or np.isfinite(maximum):
            lower=(minimum if corr>=0 else maximum)*corr-float(np.sum(b*d))-slack*.25
            denom=float(np.sum(d*d))
            a=np.clip(lower/max(denom,1.e-30),0.,1.)
            improvement=2*a*lower-a*a*denom
            if improvement>best:
                best=improvement
                output=b+a*d
        if upper-best<.001*upper:break
        # Expand the finite inner hull; for an open cone this affects
        # convergence only. The gain calculation above never caps flux.
        raw_d=(weights@np.asarray(atoms)).reshape(b.shape)
        scores=support(raw_d)
        power=minimum if scores.min()>=0 else min(maximum,max(2*minimum,b.sum()*2))
        proposal=stamp(int(np.argmin(scores)))*power
        atoms.append((proposal-b).ravel())
        weights=np.r_[weights,0.]
    output=np.maximum(output,0.)
    return Shell(output,float(best),float(output.sum()),upper,len(atoms),
                 'improved' if best>0 else 'unchanged')


def missing_bound(allowed,clipped,family,free_upper):
    """Total flux upper bound from unclipped probability, or +inf if blind.
    Center and pad clipping mask to the same extent as allowed. Outside
    the sensor crop cannot be counted as uncensored.
    """
    if allowed.shape!=clipped.shape or not allowed.any():raise ValueError('masks')
    if family.ndim==2:family=family[None]
    visible=(~clipped).astype(float)
    mass=min(float(fftconvolve(visible,unit(p)[::-1,::-1],mode='same')[allowed].min())
             for p in family)-2.e-12
    return float(free_upper/mass) if mass>0 else np.inf
