"""Full-resolution nonnegative PSF fit with a checked TV fallback."""
import numpy as np
from scipy.fft import rfft2,irfft2,next_fast_len


def simplex(a):
    # Exact active-set water filling without sorting the sparse tails.
    t=(a.sum(dtype='d')-1.)/a.size
    live=a
    for _ in range(48):
        keep=live[live>t]
        if len(keep)==live.size:break
        if len(keep)==0:raise ArithmeticError('empty simplex')
        live=keep
        t=(live.sum(dtype='d')-1.)/len(live)
    r=np.maximum(a-float(t),0.)
    return r/r.sum(dtype='d')


def fast_fit(family,target,seed,steps=12):
    """FISTA warm start, then clipped residuals reweighted toward worst TV.
    Keep either the candidate or the seed by comparing their *worst* TV
    on the output lattice, including the full linear-convolution tails.
    """
    def prob(a):
        if np.min(a)<0:raise ValueError('negative mass')
        d=np.sum(a,axis=(-2,-1),keepdims=True,dtype='d')
        if np.min(d)<=0:raise ValueError('zero mass')
        return (a/d).astype('f')
    fam=prob(np.asarray(family))
    t=prob(target)
    h=prob(seed)
    if h.shape!=t.shape:raise ValueError('initial kernel support')
    r=fam.shape[-1]//2
    n=next_fast_len(len(h)+2*r,real=True)
    shape=(n,n)
    def fft(a):return rfft2(a,s=shape)
    def real(a):return irfft2(a,s=shape)
    P=fft(fam)
    goal=np.zeros(shape,'f')
    goal[r:r+len(t),r:r+len(t)]=t
    norm=(P.real**2+P.imag**2).mean(0)
    rhs=P.mean(0).conj()*fft(goal)
    def bound(v):
        return float(.5*np.max(np.sum(abs(real(P*fft(v))-goal),axis=(-2,-1),dtype='d')))
    best=h
    hi=start=bound(h)
    prev=h
    threshold=.48/(t.size**.86)
    for k in range(steps):
        v=h+(k/(3.+k))*(h-prev)
        if k<4:
            grad=real(norm*fft(v)-rhs)[:len(h),:len(h)]
        else:
            dif=real(P*fft(v))-goal
            tvs=abs(dif).sum((1,2))
            w=np.exp((tvs-tvs.max())*36)
            w/=w.sum()
            np.clip(dif,-threshold,threshold,out=dif)
            grad=real((fft(dif)*P.conj()*w[:,None,None]).sum(0))[:len(h),:len(h)]
        prev=h
        h=simplex(v-grad).astype('f')
        if k+1==steps or k in (4,11,21):
            value=bound(h)
            if value<hi:hi,best=value,h
    return best,hi,start
