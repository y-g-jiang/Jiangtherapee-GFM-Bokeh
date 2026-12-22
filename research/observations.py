"""Fit and falsify compact-light hypotheses directly on linear Bayer samples."""
import numpy as np
import time
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter
from .benchmark import R,PITCH,FOCUS
from bokeh.apo import table,bundle,rays,psfs
from bokeh.support import project,SensorSet
from bokeh.emitter import Lamp,grid
from bokeh.matching import phone,solve


def bins_for(y,mask,sigma,block=4,z=4.):
    """Aggregate shot-noise envelope, sum saturations separately.
    sigma=(shot,read_variance) applies to linear units with white = 1.
    z is a chosen noise allowance, not a calibrated confidence level.
    """
    h,w=y.shape
    i,j=np.indices((h,w))
    label=((i//block)*w+j//block)*2+(y>=1.)
    _,ix=np.unique(label[mask],return_inverse=True)
    totals=np.bincount(ix,y[mask])
    n=np.bincount(ix)
    saturated=np.bincount(ix,(y[mask]>=1.).astype(float))>0
    # |true-observed| <= z sqrt(shot*true + n*read), solve for true.
    shot,read=sigma
    d=z*z*shot*.5
    radius=np.sqrt(d*d+2*d*totals+z*z*read*n)
    lo=np.maximum(0.,totals+d-radius)
    hi=np.where(saturated,np.inf,totals+d+radius)
    # In the presence of a black clamp we only get an upper bound.
    lo[np.bincount(ix,(y[mask]<=0).astype(float))>0]=0.
    return ix,lo,hi


def grouped(A,ix):
    out=np.zeros((ix.max()+1,A.shape[1]))
    np.add.at(out,ix,A)
    return out


def pupil_cells(radius,cut,angle,margin=.15,dc=.05):
    levels=radius*np.linspace(1-margin,1+margin,5)
    cuts=np.unique(np.clip([cut-dc,cut,cut+dc],0.,.75))
    half=int(np.ceil(max(levels)))+3
    corner={(i,j):phone(r,c,angle,32768,half=half) for i,r in enumerate(levels)
            for j,c in enumerate(cuts)}
    for i in range(len(levels)-1):
        for j in range(len(cuts)-1):
            group=np.stack([corner[i+x,j+y] for x in (0,1) for y in (0,1)])
            yield (i,j),group


def evaluate(y,mask,sigma,T,h,cells,radius=5,spacing=2,block=4,steps=9,slopes=True):
    positions=grid(radius,spacing)
    if (0,0) not in positions:positions.append((0,0))
    L=Lamp(len(y),max(91,len(T)+2*radius),positions,slopes)
    g=np.indices(y.shape)-len(y)//2
    r=np.hypot(*g)
    ring=mask&(r>len(y)/2-3)
    bg=np.median(y[ring])
    observed=gaussian_filter((y-bg)*mask,.95)/np.maximum(gaussian_filter(mask.astype(float),.95),.01)
    # Reference normalized observations. Keep negative noise excursions.
    pad=(L.output_size-L.size)//2
    b=fftconvolve(np.pad(observed,pad),h,mode='same')+bg
    ix,lo,hi=bins_for(y,mask,sigma,block)
    target=L.operator(T,L.output_size)
    sets=[]
    for name,group in cells:
        As=[grouped(L.operator(k,L.size)[mask.ravel()],ix) for k in group]
        sets.append(SensorSet(np.minimum.reduce(As),target,lo,hi,str(name),
                             A_max=np.maximum.reduce(As)))
    begin=time.perf_counter()
    r=project(b,sets,steps=steps)
    row=dict(status=r.status,active=r.active,n=len(sets),gain=r.gain,steps=r.steps,
            ceiling=r.upper if np.isfinite(r.upper) else None,
            ambiguity=r.ambiguity,change_rms=float(np.mean((b-r.image)**2)**.5),
            baseline_peak=float(b.max()),new_peak=float(r.image.max()),
            sec=time.perf_counter()-begin)
    return row,b,r.image


def inspect(y,mask,sigma,x0,y0,q):
    angle=np.arctan2(y0-1007.5,x0-1343.5)
    field=np.hypot(y0-1007.5,x0-1343.5)*PITCH/21.6
    tab,_=table(FOCUS,2)
    data=rays(bundle(tab,field),q,PITCH,angle)
    radius=8.71**2*(FOCUS-q)/(2000*1.67*.0032*(1-.00871*FOCUS))
    cut=.35*field**2
    T=psfs(data,43)
    S=psfs(data,43,radius)
    cells=list(pupil_cells(radius,cut,angle))
    P=np.stack([p for _,g in cells for p in g])
    P=np.unique(P,axis=0)
    for idx in (1,0,2):
        h=solve(P,T[idx],S[idx],steps=35)[0]
        m=(mask==idx)
        res,b,new=evaluate(y,m,sigma[idx],T[idx],h,cells,radius=6,spacing=2)
        yield idx,res,b,new
