"""One-sided defocus exclusion. Works without an estimate of the sharp pixels."""
import numpy as np


def disc_tv(radius, distance):
    """TV between two equal uniform discs in the continuous image plane."""
    if np.any(np.asarray(radius)<0) or np.any(np.asarray(distance)<0):
        raise ValueError('negative radius or displacement')
    u=np.minimum(1.,np.asarray(distance,dtype='d')/(2*np.maximum(radius,1e-50)))
    return (2/np.pi)*(np.arcsin(u)+u*np.sqrt(np.maximum(0.,1.-u*u)))


def max_disc(profile,span=1.,eps=0.,lags=(1,2,3,4,6,9),spacing=1.):
    """Largest continuous disk radius consistent with sampled increments.
    span is an *upper* bound on latent radiance range over all touched pixels.
    eps bounds additive errors at each sample. Coordinates in original pixels.
    """
    y=np.asarray(profile,dtype='d')
    if (not y.ndim or not y.size or not np.isfinite(y).all() or not np.isfinite(eps).all()
        or not np.isfinite(span).all() or not np.isfinite(spacing) or np.any(np.asarray(eps)<0)
        or np.any(np.asarray(span)<=0) or spacing<=0):raise ValueError('bad profile')
    bound=np.full(y.shape[:-1],np.inf)
    for k in lags:
        if k>=y.shape[-1]:continue
        if k<1:raise ValueError('lag')
        step=(np.abs(y[...,k:]-y[...,:-k]).max(-1)-2*np.asarray(eps))/span
        a=np.zeros_like(step)
        b=np.ones_like(step)
        for _ in range(28):
            mid=(a+b)*.5
            below=disc_tv(1.,2*mid)<step
            a=np.where(below,mid,a)
            b=np.where(below,b,mid)
        # Underestimate u for an upper bound. Negative value signals an
        # inconsistent span/noise envelope, not a measured zero radius.
        cap=np.divide(spacing*k*.5,a,where=a>0,out=np.full_like(a,np.inf))
        bound=np.minimum(bound,np.where(step>1.+1e-10,-1.,cap))
    return bound


def directional_tv(kernel,dx,dy):
    """Exact translation TV on the discrete sensor grid, zero extended."""
    a=np.asarray(kernel,dtype='d')
    if a.ndim!=2 or not a.size or not np.isfinite(a).all() or np.min(a)<0 or not a.sum()>0:raise ValueError('bad kernel')
    h,w=a.shape
    if abs(dx)>=w or abs(dy)>=h:return 1.
    if dy<0:dy,dx=-dy,-dx
    if dx<0:a=a[:,::-1];dx=-dx
    return max(0.,1.-np.minimum(a[dy:,dx:],a[:h-dy,:w-dx]).sum()/a.sum())


def conflict(y,kernel,span=1.,eps=0.,lags=(1,2,4,8)):
    """Maximum violation over supplied horizontal, vertical and diagonal lags."""
    y=np.asarray(y,dtype='d')
    if y.ndim!=2 or not y.size or not np.isfinite(y).all() or not np.isfinite(eps+span) or eps<0 or span<=0:raise ValueError('bad exposure')
    h,w=y.shape
    score=-np.inf
    for k in lags:
        if k>=min(w,h):continue
        if k<1:raise ValueError('lag')
        for dx,dy in ((k,0),(0,k),(k,k),(-k,k)):
            a=y[:,::-1] if dx<0 else y
            u=abs(dx)
            step=np.abs(a[dy:,u:]-a[:h-dy,:w-u]).max()
            score=max(score,step-2*eps-span*directional_tv(kernel,dx,dy))
    return score
