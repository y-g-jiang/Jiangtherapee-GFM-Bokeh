"""Transfer a finite, isolated, nonnegative light, including across OTF zeros.

This is not a sharp-image estimator. Every decision acts in the target space.
See docs/inference.md for the hypotheses on registration, mass and noise.
"""
from dataclasses import dataclass
from math import comb
import numpy as np
from scipy.fft import fft2,ifft2,fftshift,ifftshift
from .matching import center
from .emitter import unit


def spectrum(x):
    return fft2(ifftshift(x,axes=(-2,-1)),axes=(-2,-1))


def _real_projection(f):
    # Both maps are orthogonal projections in the real Hilbert space.
    v=fftshift(ifft2(f)).real
    live=v.ravel()
    tau=(live.sum()-1.)/live.size
    while True:
        w=live[live>tau]
        if len(w)==len(live):break
        live=w
        tau=(live.sum()-1.)/live.size
    return np.maximum(v-tau,0.)


def _plus(a,d):
    return np.roll(a,(-d[0],-d[1]),axis=(-2,-1))


def _closest(b,c,r):
    delta=b-c
    u=np.maximum(0.,1.-r/np.maximum(abs(delta),1.e-40))
    return -delta*u


@dataclass
class Estimate:
    image:np.ndarray
    gain:float
    direct:float
    cross:float
    changed:int
    near_null:int
    status:str


def bridge(image,baseline,source,target,eps,*,extra=0.,directions=(1,2,4,6),
           orders=(1,2,3),diagnose=None):
    """All arguments are registered *mass* distributions, normalized internally.
    eps bounds |Y-S*X| per frequency after normalization, including censoring.
    source is one PSF or a stack defining a convex hull. extra additionally
    bounds source OTF mismatch. The target is shared between hypotheses.
    Uses the tightest *valid update* per frequency, not the smallest radius.
    """
    n=len(baseline)
    if n%2==0 or baseline.shape!=(n,n):raise ValueError('odd square baseline')
    if np.min(image)<0 or np.min(source)<0 or np.min(target)<0:
        raise ValueError('negative light')
    source=source[None] if source.ndim==2 else source
    B=unit(baseline)
    b=spectrum(B)
    y=spectrum(center(unit(image),n))
    t=spectrum(center(unit(target),n))
    P=spectrum(center(np.stack([unit(a) for a in source]),n))
    if not np.isfinite([*np.asarray(eps).ravel(),*np.asarray(extra).ravel()]).all():
        raise ValueError('invalid envelope')
    if np.min(eps)<0 or np.min(extra)<0:raise ValueError('negative uncertainty')
    # Use a complex disk enclosing the convex hull. A common pupil across
    # frequencies gives a smaller set; relaxing it here is conservative.
    s=P.mean(0)
    width=abs(P-s).max(0)+extra+5.e-13
    tau=np.asarray(eps)+5.e-13
    if np.any(abs(y)>abs(s)+width+tau):
        return Estimate(B,0.,0.,0.,0,0,'outside envelope')
    # |y - s X| <= tau + width |X|. Tighten the RHS with |X| <= 1.
    a=abs(s)
    cap=np.minimum(1.,(abs(y)+tau)/np.maximum(a-width,1.e-30))
    ls=a>1.e-12
    c=np.divide(y,s,out=np.zeros_like(y),where=ls)
    r=np.divide(tau+width*cap,a,out=np.ones_like(a),where=ls)
    # Large ratio disks deliver no useful information for propagation.
    loose=r>=cap
    c[loose]=0.
    r[loose]=cap[loose]
    c[0,0],r[0,0]=1.,0.
    weight=abs(t)
    move=_closest(b,t*c,weight*r)
    base_gain=abs(move)**2
    best=base_gain.copy()
    # A competing disk centered at 0 also stays valid.
    u=_closest(b,0.,weight*cap)
    take=abs(u)**2>best
    move[take]=u[take]
    best[take]=abs(u[take])**2
    if diagnose is not None:diagnose('direct',c,r)
    direct=best.sum()/b.size
    improved=np.zeros_like(best,bool)
    for order in orders:
        if order<1:raise ValueError('invalid power')
        coeff=np.array([(-1)**(j+1)*2*comb(2*order,order-j)/comb(2*order,order)
                         for j in range(1,order+1)])
        for step in directions:
            for dx,dy in ((step,0),(0,step),(step,step),(step,-step)):
                offsets=[(dy*j,dx*j) for j in range(1,order+1)]
                # Q=|1-exp(iu)|^(2m)/C(2m,m) is nonnegative and has
                # constant coefficient one. Bound |E[exp(-ikx)Q]| by E[Q].
                off=1.+sum(abs(w)*r[p[0]%n,p[1]%n]-w*c[p[0]%n,p[1]%n].real
                           for w,p in zip(coeff,offsets))
                if off< -1.e-10:
                    return Estimate(B,0.,0.,0.,0,0,'inconsistent positivity')
                if off>=1.:continue
                f=0.
                v=max(off,0.)
                for w,d in zip(coeff,offsets):
                    rev=(-d[0],-d[1])
                    f=f+.5*w*(_plus(c,d)+_plus(c,rev))
                    v=v+.5*abs(w)*(_plus(r,d)+_plus(r,rev))
                if diagnose is not None:diagnose((order,dx,dy),f,v)
                u=_closest(b,t*f,weight*v)
                loss=abs(u)**2
                take=loss>best
                improved|=take
                move[take]=u[take]
                best[take]=loss[take]
    move[0,0]=0.
    out=_real_projection(b+move)
    gain=float(best.sum()/b.size)
    return Estimate(out,gain,float(direct),float(gain-direct),int(improved.sum()),
                    int(np.sum(improved&(a<.04))),'improved' if gain>1.e-18 else 'unchanged')
