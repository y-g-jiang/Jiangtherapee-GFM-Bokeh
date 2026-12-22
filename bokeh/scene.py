"""Visibility in two separately composited sheets of projected SHARP ellipsoids."""
from dataclasses import dataclass
import math
import cv2
import numpy as np
from numba import njit

@njit(cache=True,nogil=True)
def _splat(table,w,h,split):
    layers=np.zeros((2,h,w,5),np.float32)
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
        layer=0 if v[2]>=split else 1
        for j in range(y0,y1):
            dy=j-y
            for i in range(x0,x1):
                tr=1.-layers[layer,j,i,4]
                if tr<.0001:continue
                dx=i-x
                d=(dx*dx*yy-2*xy*dx*dy+dy*dy*xx)/det
                if d>end:continue
                k=tr*min(.999,a*math.exp(-.5*d))
                layers[layer,j,i,4]+=k
                layers[layer,j,i,3]+=k*v[2]
                for c in range(3):layers[layer,j,i,c]+=k*v[c+3]
    return layers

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
    # Locate a relative valley by weighted between-class scatter in log disparity.
    # This split affects visibility only. The optical model keeps continuous q.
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
    layers=_splat(table,w,h,cut)
    return Scene(layers,cut,anchor or choose_anchor(rgb),equiv)
