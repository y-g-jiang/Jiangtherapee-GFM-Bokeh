"""Project SHARP ellipsoids in depth order, with a local visibility split."""
from dataclasses import dataclass
import math
import cv2
import numpy as np
from numba import njit

@njit(cache=True,nogil=True)
def _project(table,w,h,cut,measure):
    # First pass: locate the first 50% transmittance crossing. A weighted
    # mean would place a third surface in the gap at a silhouette.
    layers=np.zeros((1 if measure else 2,h,w,2 if measure else 5),np.float32)
    for v in table:
        a=v[6]
        if a<=1./255 or v[2]<=0 or v[2]>100: continue
        x,y=v[0]*w-.5,v[1]*h-.5
        # Integrate over approximately one sensor pixel even for small splats.
        xx,xy,yy=v[7]*w*w+.065,v[8]*w*h,v[9]*h*h+.065
        det=xx*yy-xy*xy
        if det<1.e-10:continue
        end=2*math.log(255*a)
        rx,ry=math.sqrt(xx*end),math.sqrt(yy*end)
        x0,x1=max(0,math.ceil(x-rx)),min(w,1+math.floor(x+rx))
        y0,y1=max(0,math.ceil(y-ry)),min(h,1+math.floor(y+ry))
        for j in range(y0,y1):
            dy=j-y
            for i in range(x0,x1):
                if measure:
                    tr=1.-layers[0,j,i,0]
                    if tr<=.5:continue
                else:
                    # The edge can cross a projected ellipse. Classify at
                    # the receiving pixel, not just at the ellipse centre.
                    layer=0 if v[2]>=cut[j,i] else 1
                    tr=1.-layers[layer,j,i,4]
                    if tr<.0001:continue
                dx=i-x
                d=(dx*dx*yy-2*xy*dx*dy+dy*dy*xx)/det
                if d>end:continue
                k=tr*min(.999,a*math.exp(-.5*d))
                if measure:
                    layers[0,j,i,0]+=k
                    layers[0,j,i,1]=v[2]
                    continue
                layers[layer,j,i,4]+=k
                layers[layer,j,i,3]+=k*v[2]
                for c in range(3):layers[layer,j,i,c]+=k*v[c+3]
    return layers


def _splat(table,w,h,split):
    cut=np.broadcast_to(np.asarray(split,dtype='f'),(h,w))
    return _project(table,w,h,cut,False)


def _local_cut(table,w,h,fallback):
    """Estimate the gap between visible surfaces in inverse metres.

    Opposed samples vote for a separating depth. Penalise variation along
    each side of the gap so that a sloping surface gets a weak vote.
    Pool the votes in a normalised pyramid so a cut continues through the
    interior of the surfaces it separates. Weak or conflicting evidence
    leaves the split close to the prior from the image histogram.
    """
    from .plates import extend
    ray=_project(table,w,h,np.empty((0,0),'f'),True)[0]
    valid=ray[...,0]>=.5
    q=np.where(valid,ray[...,1],fallback)
    # Parallax across the pupil scales with the *difference* in inverse
    # depth. Log depth would give tiny fluctuations near infinity a vote.
    # Support is in projection pixels, independent of export magnification.
    r=max(1,round(max(w,h)/480))
    d=cv2.medianBlur(q,3)
    reliable=cv2.erode(valid.astype('uint8'),np.ones((2*r+1,)*2,'uint8'))
    votes=np.zeros((h,w,4),'f')
    for axis in (0,1):
        if d.shape[axis]<=4*r:continue
        u=np.moveaxis(d,axis,0)
        ok=np.moveaxis(reliable,axis,0)
        left,right=u[r:-3*r],u[3*r:-r]
        gap=(right-left)**2
        variation=(left-u[:-4*r])**2+(right-u[4*r:])**2
        # Two constant sides vs. a ramp. Keep a common split when it
        # already separates both sides, avoiding a needless layer swap.
        support=gap/(gap+8*variation+.01**2)
        weight=gap*support**2*(ok[:-4*r]&ok[4*r:])
        lo=np.minimum(left,right)
        hi=np.maximum(left,right)
        preferred=np.clip(fallback,lo+(hi-lo)/3,hi-(hi-lo)/3)
        v=np.moveaxis(votes,axis,0)[2*r:-2*r]
        v[...,0]+=weight*preferred
        v[...,1]+=weight
        v[...,2+axis]=weight*np.sign(right-left)
    # An isolated edge has a consistent near/far ordering across the
    # neighbourhood. Alternating depths (a fence, rope, etc.) do not.
    # Back off towards the shared prior when these directions cancel.
    consensus=cv2.blur(votes[...,1:],(16*r+1,)*2)
    agreement=abs(consensus[...,1:]).sum(2)/np.maximum(consensus[...,0],1.e-12)
    votes=votes[...,:2]
    votes=cv2.GaussianBlur(votes,(0,0),r*1.5)
    weight=votes[...,1]
    estimate=votes[...,0]/np.maximum(weight,1.e-12)
    estimate=fallback+(estimate-fallback)*np.minimum(agreement,1.)**2
    certainty=weight/(weight+.065**2)
    return extend(estimate,certainty,prior=fallback)


def resize(img,wh):
    if img.shape[:2]==wh[::-1]:return img
    return cv2.resize(img,wh,interpolation=cv2.INTER_AREA if img.shape[1]>wh[0] else cv2.INTER_LINEAR)

def size(shape,bound):
    h,w=shape[:2]
    scale=min(1.,bound/max(w,h))
    return max(1,round(w*scale)),max(1,round(h*scale))

@dataclass
class Scene:
    layers: np.ndarray
    split: float
    anchor: tuple
    equiv: float
    def focus_at(self,x,y,rad=.0045):
        h,w=self.layers.shape[1:3]
        a,b=int(x*w),int(y*h)
        r=max(1,int(max(w,h)*rad))
        v=self.layers[:,max(b-r,0):b+r+1,max(a-r,0):a+r+1]
        if not v.size:return 1.
        # Pick a visible surface. Averaging across foreground/background
        # would create focal planes in empty space.
        ix=0 if v[0,:,:,4].mean()>.38 else 1
        for layer in (v[ix],v[1-ix]):
            good=layer[:,:,4]>.09
            if good.any():return float(np.median(layer[:,:,3][good]/layer[:,:,4][good]))
        return 1.

    @property
    def focus(self):return self.focus_at(*self.anchor)

def choose_anchor(rgb):
    w,h=size(rgb.shape,720)
    small=resize(rgb,(w,h))
    gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
    if not hasattr(cv2,'CascadeClassifier') or not hasattr(cv2,'data'):return (.5,.5)
    faces=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    if not faces.empty():
        boxes=faces.detectMultiScale(gray,1.12,5,minSize=(max(20,w//16),max(20,h//16)))
        if len(boxes):
            x,y,a,b=max(boxes,key=lambda x:x[2]*x[3])
            return ((x+.50*a)/w,(y+.397*b)/h)
    return (.5,.5)

def build(table,rgb,equiv,limit=1920,anchor=None):
    w,h=size(rgb.shape,limit)
    # A weak prior in regions with no identifiable local gap. The optical
    # model keeps continuous disparity within each visibility sheet.
    p=table[(table[:,6]>.06)&(table[:,2]>0)]
    if not len(p):raise ValueError('没有可见的高斯')
    x=np.log(p[:,2].astype('d'))
    lo,hi=np.percentile(x,[1,99])
    bins,edges=np.histogram(x,bins=100,range=(lo-.01,hi+.01),weights=p[:,6].astype('d'))
    m=bins.cumsum()
    mu=(bins*np.arange(len(bins))).cumsum()
    score=(mu[-1]*m-mu*m[-1])**2/(1+m*(m[-1]-m))
    i=np.flatnonzero(score>=score.max()*.997)
    cut=float(np.exp(edges[1+int(np.mean(i))]))
    layers=_splat(table,w,h,_local_cut(table,w,h,cut))
    return Scene(layers,cut,anchor or choose_anchor(rgb),equiv)
