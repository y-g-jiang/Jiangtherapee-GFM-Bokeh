"""Blur-to-blur transfer of extended textures on a registered, single-depth tile.

All kernels share a centered odd square lattice. No deconvolved scene is
formed. The risk comparison is relative to the provided baseline kernel.
"""
from dataclasses import dataclass
import numpy as np
from scipy.fft import fft2,ifft2,ifftshift,fftshift
from .matching import center


@dataclass
class Relative:
    kernel:np.ndarray
    lower:np.ndarray
    baseline:np.ndarray
    mixing:float
    negative:float
    noise_gain:float
    shift:float
    residual:float


def Fourier(x):
    return fft2(ifftshift(x,axes=(-2,-1)))


def spatial(x):
    return fftshift(ifft2(x)).real


def _envelope(P,T,B):
    # Any *common convex mixture* of the registered pupil pairs satisfies
    # |conj(P) (T-PB) - conj(p) (t-pB)| <= r_p |t-pB| + (|p|+r_p) r_res
    # independent of the size of the mixing set. Retain correlation with T.
    p=P.mean(0)
    residual=T-P*B
    residual0=residual.mean(0)
    rp=abs(P-p).max(0)
    re=abs(residual-residual0).max(0)
    c=p.conj()*residual0
    radius=rp*abs(residual0)+(abs(p)+rp)*re
    return c,radius,abs(P).max(0)**2


def relative_kernel(family,target,baseline,noise=.002,negative=.1,max_change=1.,
                    method='capsule'):
    """Lower envelope of expected improvement (per unit signal power).

    noise is a *bound* on noise/signal power at each frequency. A scalar
    applies to all frequencies. The guarantee is conditional on that bound.
    If the scene spectrum is unknown, see the absolute additive diagnostic.
    With method='pairs' use Bernstein coefficients of the quadratic gain on
    a line. With 'capsule' use the nearest point of a complex capsule.
    """
    if min(negative,max_change)<0 or not np.isfinite([negative,max_change]).all():
        raise ValueError('invalid budget')
    if np.min(noise)<0 or not np.isfinite(noise).all():raise ValueError('bad power ratio')
    shape=baseline.shape
    if len(shape)!=2 or shape[0]!=shape[1] or shape[0]%2!=1:raise ValueError('odd lattice')
    if family.ndim!=3 or target.ndim not in (2,3):raise ValueError('family shape')
    n=len(baseline)
    def mass(v):
        if (v<0).any() or not np.isfinite(v).all():raise ValueError('invalid probabilities')
        z=np.sum(v,axis=(-2,-1),keepdims=True,dtype=float)
        if np.min(z)<=0:raise ValueError('no flux')
        return np.asarray(v,float)/z
    P=Fourier(center(mass(family),n))
    T=Fourier(center(mass(target),n))
    B=Fourier(mass(baseline))
    limit=np.broadcast_to(noise,shape)
    if not np.allclose(limit,np.roll(limit[::-1,::-1],(1,1),(0,1))):
        raise ValueError('noise budget must have Hermitian symmetry')
    c,r,U=_envelope(P,T,B)
    Q=limit*B
    # Minimum-norm point of the segment [c, c-Q], followed by disk erosion.
    z=c-Q*np.clip((Q.conj()*c).real/np.maximum(abs(Q)**2,1.e-60),0.,1.)
    if method=='capsule':
        m=np.maximum(0.,abs(z)-r-1.e-14)
        u=z/np.maximum(abs(z),1.e-30)
        A=U+limit
        alpha=np.minimum(max_change,m/np.maximum(A,1.e-30))
    elif method=='pairs':
        # Direction is fixed. For P=sum x_i P_i, residual R=sum x_j R_j,
        # the gain is a weighted mean of symmetric coefficients (x_i*x_j).
        # Lower-bound the linear term, upper-bound the quadratic by U.
        u=z/np.maximum(abs(z),1.e-30)
        R=T-P*B
        m=np.full(shape,np.inf)
        for i in range(len(P)):
            for j in range(i+1):
                g=.5*(P[i].conj()*R[j]+P[j].conj()*R[i])
                m=np.minimum(m,(u.conj()*g).real)
        m=np.maximum(0.,m-np.maximum(0.,(u.conj()*Q).real)-1.e-14)
        A=U+limit
        alpha=np.minimum(max_change,m/np.maximum(A,1.e-30))
    else:raise ValueError('unknown envelope')
    alpha[0,0]=0.
    dx=spatial(alpha*u)
    # Enforce a global spatial negative-mass budget. Convex scaling of
    # the whole correction can only reduce the step, preserving the bound.
    b=mass(baseline)
    def neg(w):return float(-np.minimum(b+w*dx,0).sum())
    mix=1.
    if neg(1.)>negative:
        lo,hi=0.,1.
        for _ in range(24):
            mid=.5*(lo+hi)
            if neg(mid)>negative:hi=mid
            else:lo=mid
        mix=lo
    h=b+mix*dx
    actual=Fourier(h)
    amp=mix*alpha
    lower=2*m*amp-A*amp**2
    # With unknown power, for arbitrary latent spectrum the additive
    # price is at most noise power times max positive gain in |H|^2.
    noise_price=float(np.maximum(0.,abs(actual)**2-abs(B)**2).max())
    return Relative(h,lower,b,mix,neg(mix),noise_price,float(abs(actual-B).max()),
                    float(np.max(abs(actual-B-amp*u))))
