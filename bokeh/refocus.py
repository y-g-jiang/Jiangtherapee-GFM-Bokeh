"""Modest focal-plane transfer without solving for or generating missing texture."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.fft import fft2,ifft2,fftfreq
from .matching import phone


def otf(psf,shape):
    h,w=psf.shape
    if h>shape[0] or w>shape[1] or h%2!=1 or w%2!=1:
        raise ValueError('expected an odd, centered PSF no larger than the tile')
    k=np.zeros(shape,float)
    k[:h,:w]=psf/np.sum(psf)
    return fft2(np.roll(k,(-int(h//2),-int(w//2)),axis=(0,1)))


@lru_cache(12)
def bands(shape):
    y=fftfreq(shape[0])[:,None]
    x=fftfreq(shape[1])[None,:]
    # Disjoint, conjugation-invariant bands. DC is preserved.
    return np.digitize(np.hypot(x,y),[1.e-9,.045,.085,.14,.21,.29,.385,.5])


def white_bounds(shape,sigma,tail=5.):
    """An allowance for iid white Gaussian noise, or a working model if unknown.
    Real orthonormal Fourier subspaces have rank equal to the full bin count.
    """
    if sigma<0 or tail<0:raise ValueError('invalid noise budget')
    rank=np.bincount(bands(shape).ravel())
    return sigma*(np.sqrt(rank)+tail)


@dataclass
class Adjustment:
    image: np.ndarray
    gain: float
    bands_used: int
    peak_gain: float
    absent_fraction: float


def _quadratic_upper(v,t):
    # One-sided Gaussian quadratic form. The real Fourier basis has
    # the same eigenvalue multiset as the full conjugate-symmetric FFT.
    return v.sum(1)+2*np.sqrt(t*(v*v).sum(1))+2*t*np.maximum(0,v.max(1))


def _stochastic(h,u,f,sigma,t):
    # y = y0 + noise, d = D y. Noise aligned with d cannot be treated
    # as independent. Split off the quadratic term before concentrating.
    proj=h.conj()*u
    a=abs(proj)**2
    bound=np.sqrt(np.sum(a*abs(f)**2,axis=1))+sigma*np.sqrt(_quadratic_upper(a,t))
    return sigma*np.sqrt(2*t)*bound+sigma**2*_quadratic_upper(proj.real,t)


def transfer(observed, pairs, budget, extra=.85, floor=.035, *, iid=None, risk=.01):
    """For each finite PSF pair, the same lens must explain a whole band.

    On support H != 0 the target is (T/H)(y-n). For any update d the
    corresponding inner product is bounded below by the noiseless value
    minus epsilon ||conj(T/H) d||. Taking the minimum over lenses and
    maximizing the quadratic improvement on a line segment needs no prior
    on the unobserved frequencies. All sums use unitary FFT and real SSE.
    With iid=sigma, the allowance is probabilistic under iid Gaussian noise,
    fixed patches and fixed operator lists. The union covers all tested
    bands and proposals. Without iid, the bound is deterministic given
    per-band noise budgets. Periodic tile, identical registration.
    Do not apply across occlusions.
    """
    y=np.asarray(observed,float)
    if y.ndim!=2 or not np.isfinite(y).all() or floor<=0 or extra<0:
        raise ValueError('invalid tile or gain')
    A,B=zip(*pairs)
    F=fft2(y,norm='ortho')
    a=np.stack([otf(p,y.shape) for p in A])
    b=np.stack([otf(p,y.shape) for p in B])
    usable=np.min(abs(a),axis=0)>floor
    H=np.divide(b,a,out=np.ones_like(b),where=usable)
    # Preserve Hermitian symmetry at the numerical cut; skip both members
    # of a pair whenever either is poorly conditioned.
    usable&=np.roll(usable[::-1,::-1],(1,1),axis=(0,1))
    ix=bands(y.shape)
    nb=int(ix.max())+1
    eps=np.broadcast_to(budget,(nb,))
    if np.any(eps<0) or not np.isfinite(eps).all():raise ValueError('invalid band budgets')
    if not 0<risk<1 or (iid is not None and (iid<0 or not np.isfinite(iid))):
        raise ValueError('invalid confidence or white noise level')
    t=np.log(3*2*(nb-1)*len(H)/risk)
    response=np.ones(y.shape,complex)
    # Two directions: weighted transfer and consensus. In the latter,
    # remove frequencies where at least one pupil disagrees in sign.
    mag=abs(a)**2
    direction=np.sum((H-1)*mag,axis=0)/np.sum(mag+1.e-16,axis=0)
    direction*=np.minimum(1.,extra/np.maximum(abs(direction),1.e-20))*usable
    align=np.min((np.conj(direction)*(H-1)).real,axis=0)
    consensus=np.clip(align/(abs(direction)**2+1.e-20),0,1)*direction
    total=0.
    live=0
    for i in range(1,nb):
        take=ix==i
        h=H[:,take]
        f=F[take]
        best=0.
        update=0.
        for proposal in (direction,consensus):
            u=proposal[take]
            d=f*u
            norm=float(np.vdot(d,d).real)
            if norm<=1.e-22:continue
            penalty=(eps[i]*np.sqrt(np.sum(abs(h*d)**2,axis=1)) if iid is None
                     else _stochastic(h,u,f,iid,t))
            lowers=(((h-1)*(f*d.conj())).real.sum(1)-penalty)
            low=float(np.min(lowers))-1.e-11*(1+norm)
            a1=np.clip(low/norm,0.,1.)
            improvement=2*a1*low-a1*a1*norm
            if improvement>best:
                best=improvement
                update=a1*u
        if best>0:
            response[take]+=update
            total+=best
            live+=1
    return Adjustment(ifft2(F*response,norm='ortho').real,float(total),live,
                      float(abs(response).max()),float(1.-np.mean(usable)))


def nudge(image,r_src,r_dst,sigma,relative=.15,cut=.035,theta=0.,extra=.85):
    """Practical guard-padded tile. Bounds apply to the padded domain only."""
    pad=max(12,int(4*max(abs(r_src),abs(r_dst)))+2)
    y=np.pad(image,pad,mode='reflect')
    dst=phone(r_dst,0.,theta)
    pairs=[(phone(r_src*k,d,theta),dst) for k in (1-relative,1.,1+relative)
           for d in (0.,cut)]
    ans=transfer(y,pairs,white_bounds(y.shape,sigma),extra=extra)
    return ans.image[pad:-pad,pad:-pad]


def local_step(observed, valid, sources, target, sigma):
    """Projected steps for mean_i ||P_i z - T y||², starting from z=y.

    P_i is a possible capture pupil, T the requested one. The residual
    gradient uses compact correlations, never division by a pupil's OTF.
    This is an image-domain estimator, not the periodic SSE certificate in
    transfer(). The noise threshold and stopping count are empirical.
    """
    import cv2
    from scipy.signal import correlate2d

    side=max(target.shape[-1],sources.shape[-1])
    diameter=2*side-1
    if diameter>min(observed.shape):
        return np.zeros_like(observed),np.zeros_like(valid,dtype='uint8')
    # Exclude invalid samples from the observation, not just the result.
    # No accepted correction can draw from a censored pixel or another layer.
    guard=cv2.erode(valid.astype('uint8'),np.ones((diameter,diameter),'uint8'),
                    borderType=cv2.BORDER_CONSTANT,borderValue=0)
    if not guard.any():return np.zeros_like(observed),guard

    def centered(a):
        return np.pad(a.astype('d')/a.sum(dtype='d'),(side-len(a))//2)
    goal=centered(target)
    normal=np.zeros((diameter,diameter),dtype='d')
    kernel=np.zeros_like(normal)
    for src in sources:
        pupil=centered(src)
        # P_i* P_i and P_i* (T-P_i), respectively, in convolution order.
        normal+=correlate2d(pupil,pupil)
        kernel+=correlate2d(goal-pupil,pupil)
    normal/=len(sources)
    kernel/=len(sources)
    kernel[side-1,side-1]-=kernel.sum()
    src=np.where(valid,observed,0.).astype('f')
    first=cv2.filter2D(src,-1,kernel[::-1,::-1])*guard
    noise=float(sigma)**2*np.sum(kernel*kernel)
    power=cv2.boxFilter(first*first,-1,(diameter,diameter))
    shrink=np.maximum(0.,1.-3.*noise/np.maximum(power,1.e-20)).astype('f')

    # A unit step is non-expanding for normalized nonnegative pupils.
    # Project each iterate into the observed local range. This prevents a
    # flat area from acquiring either bright or dark sidelobes.
    lo=cv2.erode(src,None)-src
    hi=cv2.dilate(src,None)-src
    delta=np.clip(first*shrink,lo,hi)
    for _ in range(2):
        gradient=first-guard*cv2.filter2D(delta,-1,normal)
        delta=np.clip(delta+shrink*gradient,lo,hi)
    return delta,guard
