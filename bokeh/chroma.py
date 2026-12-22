"""Censored channels of a single isolated light. Linear radiance only."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Recovery:
    values:np.ndarray
    status:str
    fraction:float=0.
    spread:float=0.


def lower_colour(values,ceilings,inside,error=.006):
    """Find a lower value for each clipped channel. Never alter free data.

    Conditional model: within the ROI a common scalar field is multiplied by
    one of a set of nearby chromaticities. Ratios that conflict on the shoulder
    or in the core disable extrapolation. The empirical ratio envelope cannot
    prove that an unseen lamp has this colour.
    """
    y=np.asarray(values,float)
    cap=np.broadcast_to(ceilings,y.shape)
    hit=(y>=cap-error)&inside[...,None]
    take=hit.any(2)
    if not take.any():return Recovery(y,'unclipped')
    intensity=np.max(y,2)
    free=(~hit)&(y>4*error)
    usable=inside&~take&(intensity>.18)&np.all(free,2)
    if usable.sum()<18:return Recovery(y,'no shoulder')
    z=y[usable]
    norm=z/z.max(1,keepdims=True)
    spread=float(np.quantile(np.max(abs(norm-np.median(norm,0)),axis=1),.9))
    if spread>.085:return Recovery(y,'mixed shoulder',spread=spread)
    # Empirical outer tolerance, not a guaranteed model of the unobserved core.
    lo=np.maximum(.01,np.percentile(norm,2,axis=0)-.025)
    hi=np.minimum(1.,np.percentile(norm,98,axis=0)+.025)
    if lo.min()<=.04:return Recovery(y,'weak channel',spread=spread)
    lower=np.max(np.maximum(y-error,0.)/hi,2)
    upper=np.min(np.where(free,(y+error)/lo,np.inf),2)
    # A fully clipped pixel cannot support an inference of finite flux.
    live=take&np.any(free,2)
    if not live.any():return Recovery(y,'fully clipped',spread=spread)
    if np.any(take&~live):return Recovery(y,'unseen core',spread=spread)
    if np.mean(lower[live]>upper[live])>.03:return Recovery(y,'mixed core',spread=spread)
    good=live&(lower<=upper)
    if not good.any():return Recovery(y,'no agreement',spread=spread)
    z=np.where(hit&good[...,None],np.maximum(y,lower[...,None]*lo),y)
    return Recovery(z,'supported',float(good.sum()/take.sum()),spread)
