"""Compact emitters. Work on unsaturated intervals, never extrapolate from white."""
from dataclasses import dataclass
import numpy as np
from .support import SensorSet


def unit(a):
    a=np.maximum(a.astype(float),0.)
    if a.sum()<=0:raise ValueError('empty pupil')
    return a/a.sum()


def stamps(psf, width, offsets):
    """Columns for emitters on an integer grid. Output is row-major."""
    if width%2!=1 or psf.ndim!=2 or psf.shape[0]!=psf.shape[1] or len(psf)%2!=1:
        raise ValueError('odd square arrays required')
    offsets=np.asarray(offsets,int)
    h=max(len(psf)//2,width//2)+np.max(np.abs(offsets))
    r=h-len(psf)//2
    k=np.pad(unit(psf),r)
    a=h-width//2
    return np.stack([k[a-y:a-y+width,a-x:a-x+width].ravel()
                     for x,y in offsets],axis=1)


def grid(radius,step=1):
    p=np.arange(-radius,radius+1,step)
    return [(x,y) for y in p for x in p if x*x+y*y<=radius*radius]


def background(width,scale,slopes):
    if not slopes:return np.ones((width*width,1))
    y,x=np.mgrid[:width,:width]
    x=(x.ravel()-width//2)/scale
    y=(y.ravel()-width//2)/scale
    if np.max(np.abs(x))>1:raise ValueError('background support too small')
    return np.stack([.25*(1+i*x)*(1+j*y) for i,j in ((-1,-1),(1,-1),(-1,1),(1,1))],1)


def intervals(observed, error, clip=1., black=0.):
    """Conservative support; clipped samples provide one-sided information."""
    y=np.asarray(observed,np.float64)
    if np.any(np.asarray(error)<0):raise ValueError('error must be nonnegative')
    return np.where(y<=black,0.,np.maximum(0.,y-error)),np.where(y>=clip,np.inf,y+error)


def _aggregate(A,l,h,labels):
    # Summing inequalities only enlarges the feasible set. Keep clipped
    # observations separate. The interval widths must also be summed.
    _,k=np.unique(labels*2+np.isinf(h).astype(int),return_inverse=True)
    out=np.zeros((k.max()+1,A.shape[1]))
    np.add.at(out,k,A)
    return out,np.bincount(k,l),np.bincount(k,h)


@dataclass
class Lamp:
    size:int
    output_size:int
    positions:list
    slopes:bool=False

    def operator(self,psf,width):
        bg=background(width,max(self.size,self.output_size)//2,self.slopes)
        return np.c_[stamps(psf,width,self.positions),bg]

    def family(self, measured, error, pupils, sample=None, clip=1., bins=None):
        y=np.asarray(measured)
        if y.shape!=(self.size,self.size):raise ValueError('unexpected patch dimensions')
        mask=np.ones_like(y,bool) if sample is None else np.asarray(sample,bool)
        lo,hi=intervals(y,error,clip)
        lo,hi=lo[mask],hi[mask]
        for name,source,target in pupils:
            group=source if np.ndim(source)==3 else [source]
            cols=[self.operator(p,self.size)[mask.ravel()] for p in group]
            A=np.minimum.reduce(cols)
            B=np.maximum.reduce(cols)
            T=self.operator(target,self.output_size)
            l,h=lo,hi
            if bins is not None:
                # Aggregate within each hypothesis first. A cell is an outer
                # relaxation of all convex mixtures of its sampled pupils.
                grouped=[_aggregate(c,l,h,bins[mask]) for c in cols]
                A=np.minimum.reduce([c[0] for c in grouped])
                B=np.maximum.reduce([c[0] for c in grouped])
                l,h=grouped[0][1:]
            yield SensorSet(A,T,l,h,name,A_max=B)
