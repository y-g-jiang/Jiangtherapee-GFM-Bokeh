"""Linear PSF matching. Angles, source clipping and all channels on output pixels."""
from functools import lru_cache
from itertools import product
import math
import numpy as np
from scipy.fft import rfft2, irfft2, ifftshift, fftshift, next_fast_len
from scipy.signal import fftconvolve
from .apo import raster


@lru_cache(3)
def _disc(n):
    j=np.arange(n)
    r=np.sqrt((j+.5)/n)
    return r*np.cos(2.399963229728653*j),r*np.sin(2.399963229728653*j)


def phone(radius,cut,angle,count=16384,stretch=1.,tilt=0.,half=None):
    """cut is the local pupil displacement in diameters, not its areal loss."""
    if not 0<=cut<1:raise ValueError('pupil cut out of range')
    u,v=_disc(count)
    live=u*u+(v-2*cut)**2<=1.
    u,v=u[live],v[live]
    # u tangential, v radial; negative radial displacement on the far side.
    ax,ay=np.cos(angle),np.sin(angle)
    x,y=radius*(ay*u-ax*v),-radius*(ax*u+ay*v)
    t,c=np.sin(tilt),np.cos(tilt)
    a,b=(c*x+t*y)*stretch,(c*y-t*x)/stretch
    x,y=c*a-t*b,t*a+c*b
    return raster(x,y,np.ones_like(x),half or math.ceil(abs(radius)*max(stretch,1/stretch)+1),1.)


def design(radius,cut,angle,dr=.15,dc=.06,count=8192):
    """Factorial source uncertainty. Avoid assuming near and far have same coma."""
    cuts=np.unique(np.clip([cut,cut-dc,cut+dc],0.,.85))
    widths=np.unique([1.,1.-dr,1.+dr])
    half=math.ceil(abs(radius)*(1+dr)+1)
    return np.stack([phone(radius*k,f,angle,count,half=half)
                     for k,f in product(widths,cuts)])


def center(x,n):
    if x.shape[-1]>n or (n-x.shape[-1])%2:
        raise ValueError('use equal parity and pad only')
    r=(n-x.shape[-1])//2
    return np.pad(x,[(0,0)]*(x.ndim-2)+[(r,r)]*2)


def tv(p,h,t):
    k=fftconvolve(p,h,mode='full')
    return float(abs(k-center(t,len(k))).sum()*.5)


def _project(v):
    flat=v.ravel()
    order=np.sort(flat)[::-1]
    t=(order.cumsum()-1)/np.arange(1,flat.size+1)
    return np.maximum(v-t[np.flatnonzero(order>t)[-1]],0)


def _prox(g):
    """Project onto sum_i ||g_i||inf <= 1/2 using an l1 cap per member."""
    if len(g)==1:return np.clip(g,-.5,.5,out=g)
    d=np.abs(g).reshape(len(g),-1)
    if d.max(1).sum()<=.5:return g
    s=np.sort(d,axis=1)[:,::-1]
    sums=s.cumsum(1)
    counts=np.arange(1,d.shape[1]+1)
    change=sums-s*counts
    L,U=0.,sums[:,-1].max()
    for _ in range(24):
        l=.5*(L+U)
        k=np.fromiter((b.searchsorted(l,side='right') for b in change),int,len(g))
        k=np.maximum(k-1,0)
        caps=np.maximum(0.,(sums[np.arange(len(g)),k]-l)/(k+1))
        if caps.sum()>.5:L=l
        else:U=l
    caps*=.5/max(.5,caps.sum())
    return np.clip(g,-caps[:,None,None],caps[:,None,None],out=g)


def verify(P,T,h,g):
    """Check the upper including the origin, and the dual over *all* integer shifts."""
    caps=np.max(abs(g),axis=(1,2))
    if caps.sum()>.50000000001 or h.min()<0 or abs(h.sum()-1)>1.e-9:raise ArithmeticError
    gt=center(T,g.shape[-1])
    corr=sum(fftconvolve(v+c,p[::-1,::-1])-c for v,p,c in zip(g,P,caps))
    lower=(gt*g).sum()-max(-caps.sum(),corr.max())
    upper=max(tv(p,h,T) for p in P)
    if lower>upper+1.e-9:raise ArithmeticError
    return max(0.,float(lower)),float(upper)


def solve(P,T,initial,steps=80,step=None):
    """Chambolle-Pock iterates. The dual is also checked outside the support of h."""
    P,T,h=[np.array(v,float) for v in (P,T,initial)]
    P/=P.sum((1,2),keepdims=True)
    T/=T.sum()
    h/=h.sum()
    m=len(P)
    if np.min(P)<0 or T.min()<0 or h.min()<0:raise ValueError('negative mass')
    n=P.shape[2]+len(h)-1
    n2=max(n,len(T))
    while next_fast_len(n2)!=n2:n2+=2
    pp=center(P,n2)
    t=center(T,n2)
    r=(n2-len(h))//2
    def ft(v):return rfft2(ifftshift(v,axes=(-2,-1)))
    def inv(v):return fftshift(irfft2(v,(n2,n2)),axes=(-2,-1))
    A=ft(pp)
    B=A.conj()
    tau=step or min(.05,30./len(T)**2)
    sigma=.96/(tau*m)
    g=np.zeros_like(pp)
    bestg=g.copy()
    best=h
    low=0.
    error=lambda v:float(abs(t-inv(A*ft(center(v,n2)))).sum((1,2)).max()/2)
    hi=error(h)
    prev=h
    for i in range(steps):
        g=_prox(g+sigma*(t-inv(A*ft(center(2*h-prev,n2)))))
        grad=inv((B*ft(g)).sum(0))
        lo=float((t*g).sum()-grad.max())
        if lo>low:
            low=lo
            bestg=g.copy()
        prev=h
        h=_project(h+tau*grad[r:r+len(h),r:r+len(h)])
        if i%5==0 or i==steps-1:
            val=error(h)
            if val<hi:best,hi=h,val
    best=best/best.sum()
    lower,upper=verify(P,T,best,bestg)
    return best,lower,upper,bestg
