"""Nonparametric correction of a finite highlight by moment support queries.

Works on an isolated, nonnegative component (not a photograph with background).
Centroid is registered to the measured centroid. Reject censored components
unless separately modeled. All predictions and bounds apply to a single layer.
"""
import numpy as np
from scipy.signal import fftconvolve
from .emitter import grid,stamps,unit
from .support import SensorSet,project


def statistics(a):
    y,x=np.indices(a.shape,dtype=float)
    y-=(a.shape[0]-1)/2
    x-=(a.shape[1]-1)/2
    coords=np.stack([x.ravel(),y.ravel()])
    p=unit(a).ravel()
    mu=coords@p
    D=coords-mu[:,None]
    return mu,(D*p)@D.T


def capset(coords, T, bounds, center, center_radius, directions, name=''):
    """A polytope of normalized source measures, possible shape never fixed.

    x^T Cov(P*L) x = x^T (Cov(P)+Cov(L)) x for normalized isolated light.
    Origin is the measured centroid. For a latent mean offset e, its uncentered
    second moment differs by (x.e)^2. Bound that term rather than assuming zero.
    """
    de=(np.asarray(coords)-center)@directions.T
    D=np.asarray(de).T
    n=len(directions)
    A=np.vstack([np.ones(len(coords)),D,D**2])
    a=np.broadcast_to(center_radius,n)
    lo=np.r_[1.,-a,bounds[0]]
    hi=np.r_[1.,a,bounds[1]+a*a]
    # D can have either sign. Since the first row fixes mass exactly, add
    # a constant per row to use the nonnegative support solver unchanged.
    v=np.maximum(0,-A.min(axis=1))
    return SensorSet(A+v[:,None],T,lo+v,hi+v,name)


def geometry(angles=8):
    t=np.arange(angles)*np.pi/angles
    return np.stack([np.cos(t),np.sin(t)],1)


def variances(cov,d):
    return np.einsum('ai,...ij,aj->...a',d,cov,d)


def reconstruct(component,baseline,target,pupils,extent=8,center_radius=.75,
                error=0.,spacing=1,steps=12,angles=8,registration='fixed'):
    """Project a unit-flux baseline. Widths and uncertainties are in pixels.
    Error is an allowance on directional variance (squared pixels).
    'fixed' retains measured centroid, 'chief' permits lens centroid shifts.
    Each member of pupils is one cluster of sensor PSFs, or a single PSF.
    """
    if component.min()<0 or not 0<component.sum() or baseline.min()<-1.e-9:
        raise ValueError('use nonnegative light')
    if min(extent,center_radius,error)<0:raise ValueError('negative allowance')
    if registration not in ('fixed','chief'):raise ValueError('unknown registration')
    b=unit(baseline)
    cy,S=statistics(component)
    D=geometry(angles)
    coords=grid(extent,spacing)
    if (0,0) not in coords:coords.append((0,0))
    if len(target)+2*extent>len(b):raise ValueError('target would be clipped')
    T=stamps(target,len(b),coords)
    sets=[]
    for j,group in enumerate(pupils):
        group=group if np.ndim(group)==3 else [group]
        centers,covs=map(np.asarray,zip(*(statistics(p) for p in group)))
        U=centers.mean(0) if registration=='chief' else np.zeros(2)
        spread=np.max(abs((centers-U)@D.T),axis=0) if registration=='chief' else 0.
        V=variances(S-covs,D)
        # The covariance of a convex mixture includes between-center spread.
        padding=np.ptp(centers@D.T,axis=0)**2/4
        lo=np.maximum(0.,V.min(0)-error-padding)
        hi=V.max(0)+error
        if hi.min()<0:continue
        sets.append(capset(coords,T,(lo,hi),cy-U,center_radius+spread,D,str(j)))
    return project(b,sets,steps=steps)


def kernel_image(component,h,width):
    z=fftconvolve(component,h)
    a=(len(z)-width)//2
    if a<0:z=np.pad(z,-a)
    elif a:z=z[a:-a,a:-a]
    return unit(z)
