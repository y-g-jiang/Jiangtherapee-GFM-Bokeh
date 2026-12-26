"""Project SHARP ellipsoids in depth order with consistent visibility sheets."""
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


def _depth_gap(q,valid,prior=None):
    """Choose one ordering for a whole sheet from local occlusion evidence.

    A step votes for the middle half of its depth interval. A ramp, a hole
    or repeated reversals do not establish a reliable ordering. The most
    supported interval wins. Averaging spatially varying cuts instead can
    move a continuous surface to the rear and back within a single pupil.
    """
    h,w=q.shape
    r=max(1,round(max(w,h)/480))
    d=cv2.medianBlur(q,3)
    reliable=cv2.erode(valid.astype('uint8'),np.ones((2*r+1,)*2,'uint8'))
    votes=[]
    for axis in (0,1):
        if d.shape[axis]<=4*r:continue
        u=np.moveaxis(d,axis,0)
        ok=np.moveaxis(reliable,axis,0)
        left,right=u[r:-3*r],u[3*r:-r]
        delta=right-left
        variation=(left-u[:-4*r])**2+(right-u[4*r:])**2
        support=delta**2/(delta**2+8*variation+.01**2)
        reliable_step=(ok[:-4*r]&ok[4*r:]).astype(bool)
        strength=delta*support**2*reliable_step
        window=(16*r+1,)*2
        agreement=abs(cv2.blur(strength,window))/np.maximum(cv2.blur(abs(strength),window),1.e-12)
        keep=reliable_step&(support>.5)&(agreement>.5)
        if keep.any():
            votes.append(np.stack(((left[keep]+right[keep])*.5,abs(delta[keep])*.25,
                                   abs(strength[keep])*agreement[keep])))
    if not votes:return None
    center,radius,weight=np.concatenate(votes,axis=1)
    minimum=4*r*r
    gap=_supported_gap(center,radius,weight,minimum,prior)
    if gap is None or prior is None:return gap
    # The largest disparity jump can be in front of a much smaller one.
    # The rear sheet must start behind BOTH. Ignore steps already explained
    # by the first cut, including their outer quarters.
    other=abs(center-gap[0])>2*radius
    if other.sum()>=minimum:
        second=_supported_gap(center[other],radius[other],weight[other],minimum,prior)
        if second is not None and second[0]<gap[0]:return second
    return gap


def _supported_gap(center,radius,weight,minimum,prior):
    # Sweep interval endpoints in inverse metres, without quantizing depth.
    ends=np.concatenate((center-radius,center+radius))
    order=ends.argsort()
    edges=ends[order]
    scores=np.concatenate((weight,-weight))[order].cumsum(dtype='d')[:-1]
    scores[edges[1:]<=edges[:-1]]=0
    best=scores.argmax()
    cut=float((edges[best]+edges[best+1])*.5)
    if prior is not None and weight[abs(center-prior)<=radius].sum()>=.9*scores[best]:
        cut=prior
    matched=abs(center-cut)<=radius
    # A lone speck or a short noisy edge does not justify a whole layer.
    if matched.sum()<minimum:return None
    # The votes used the central half for ordering. Use the full step
    # width to reconstruct coverage at mixed pixels.
    return cut,2.*float(np.average(radius[matched],weights=weight[matched]))


def _local_cut(table,w,h,fallback):
    ray=_project(table,w,h,np.empty((0,0),'f'),True)[0]
    valid=ray[...,0]>=.5
    gap=_depth_gap(ray[...,1],valid,fallback)
    return np.broadcast_to(np.float32(gap[0] if gap else fallback),(h,w))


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
    cloud: np.ndarray | None = None

    def scaled_cloud(self,factor):
        points=self.cloud.copy()
        points[:,2]*=factor
        points[:,10:12]*=factor
        points[:,12]*=factor**2
        return points

    def scale_depth(self,factor):
        """Apply a common inverse-depth scale to the scene and its moments."""
        if not math.isfinite(factor) or factor<=0:raise ValueError('invalid depth scale')
        self.layers=self.layers.copy()
        self.layers[...,3]*=factor
        self.split*=factor
        if self.cloud is not None:
            self.cloud=self.scaled_cloud(factor)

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
    split=_local_cut(table,w,h,cut)
    layers=_splat(table,w,h,split)
    cloud=table if table.shape[1]==13 else None
    return Scene(layers,float(split[0,0]),anchor or choose_anchor(rgb),equiv,cloud)
