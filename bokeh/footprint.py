"""Normalized shape constraints from unsaturated *sums* around a light.

The source and target PSFs are nonnegative, unit mass and registered. The
energy in the dark pixels is visible even after severe central saturation.
"""
from dataclasses import dataclass
import numpy as np
from scipy.signal import fftconvolve
from .support import _closest
from .emitter import unit


def dark_guard(observed, family, fraction=.04, margin=0.):
    """Outside a fully observed cutout the emitter is assumed absent.
    margin is upper uncertainty of total guard mass divided by observed flux.
    """
    if observed.min()<0 or not 0<fraction<1 or margin<0 or not observed.max()>0:
        raise ValueError('invalid photometry')
    core=(observed>=fraction*observed.max())
    eta=float(np.sum(unit(observed)[~core]))+margin
    # For each possible source location use its least leakage over pupils.
    # This relaxes the condition that the whole light has a common pupil.
    possible=np.zeros_like(core,dtype=float)
    for p in family if family.ndim==3 else [family]:
        f=fftconvolve(core.astype(float),unit(p)[::-1,::-1],mode='same')
        possible=np.maximum(possible,f)
    return np.maximum(0.,1.-possible-2.e-12),eta


def oracle(cost,leak,budget):
    """Lower support and an attaining probability measure on <= 2 sites.
    Lower bound uses a dual multiplier regardless of the primal tolerance.
    """
    a=cost.ravel()
    m=leak.ravel()-budget
    left=int(np.argmin(a))
    if m[left]<=0:return float(a[left]),[(left,1.)]
    right=int(np.argmin(m))
    if m[right]>0:raise ValueError('infeasible')
    low=a[left]
    for _ in range(60):
        lam=max(0.,(a[right]-a[left])/(m[left]-m[right]))
        h=a+lam*m
        j=int(np.argmin(h))
        low=max(low,h[j])
        if j in (right,left) or h[j]>=h[left]-2.e-15:break
        if m[j]>0:left=j
        else:right=j
    q=-m[right]/(m[left]-m[right])
    return float(low),[(left,q),(right,1.-q)]


@dataclass
class Shape:
    image:np.ndarray
    gain:float
    gap:float
    budget:float
    status:str


def constrain(observed,baseline,family,target,*,fraction=.04,margin=0.,steps=12):
    """Improve unit-mass target shape. No extrapolation of absolute energy.
    Only *locations* of latent light are restricted to the observation crop.
    Sums in the guard require an isolated, background-subtracted measurement.
    """
    b=unit(baseline)
    t=unit(target)
    n=len(b)
    m=len(observed)
    if (n<m+len(t)-1 or n%2!=1 or m%2!=1 or len(t)%2!=1
        or observed.shape!=(m,m) or b.shape!=(n,n) or t.shape!=(len(t),len(t))):
        raise ValueError('insufficient pad or non-square')
    leak,eps=dark_guard(observed,family,fraction,margin)
    if eps<leak.min():return Shape(b,0.,float('inf'),eps,'outside envelope')
    h=len(t)//2
    x0=(n-m)//2
    def atom(d):
        cost=fftconvolve(d,t[::-1,::-1],mode='same')[x0:x0+m,x0:x0+m]
        lower,combo=oracle(cost,leak,eps)
        v=np.zeros_like(b)
        for j,w in combo:
            y,x=divmod(j,m)
            a,p=x0+y-h,x0+x-h
            v[a:a+len(t),p:p+len(t)]+=w*t
        return lower-np.sum(b*d)-2.e-13,v-b
    atoms=[atom(-b)[1].ravel()]
    weights=np.ones(1)
    out=b
    gain=0.
    gap=np.inf
    for _ in range(steps):
        weights=_closest(atoms,weights)
        d=(weights@np.asarray(atoms)).reshape(b.shape)
        low,v=atom(d)
        norm=np.sum(d*d)
        step=np.clip(low/max(norm,1.e-30),0.,1.)
        bound=step*(2*low-step*norm)
        if bound>gain:out=b+step*d;gain=bound
        gap=min(gap,norm-gain)
        if gap<.001*norm+2.e-13:break
        atoms.append(v.ravel())
        weights=np.r_[weights,0.]
    return Shape(unit(out),float(gain),float(gap),eps,'improved' if gain>0 else 'no change')
