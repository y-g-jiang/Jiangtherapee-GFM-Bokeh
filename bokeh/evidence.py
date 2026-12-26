"""Edge measurements in the camera's original pixel coordinates."""
from dataclasses import dataclass
import cv2
import numpy as np
from .optics import sensor_pitch,shift


@dataclass
class Edges:
    x:np.ndarray
    y:np.ndarray
    radius:np.ndarray
    weight:np.ndarray
    q:np.ndarray
    near:np.ndarray


def edges(rgb,scene,block=18):
    # Restrict observations to spaced-out ridges so a single letter or a
    # dense texture cannot occupy the entire set of votes for the exposure.
    h,w=rgb.shape[:2]
    # Remap uses signed 16-bit coordinates. Beyond that range, retain
    # the geometric estimate. Bound the number of profiles for high MP.
    if max(w,h)>=32767:return None
    while (w//block+1)*(h//block+1)>32000:block+=1
    a,b=scene.layers
    luma=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    u=cv2.GaussianBlur(luma,(0,0),.73)
    dx=cv2.Sobel(u,-1,1,0,ksize=3,scale=.125)
    dy=cv2.Sobel(u,-1,0,1,ksize=3,scale=.125)
    mag=cv2.magnitude(dx,dy)
    visible=(mag>.007)&(mag>=cv2.dilate(mag,np.ones((5,5),np.uint8)))
    y,x=np.where(visible)
    if not len(y):return None
    ids=(y//block)*(1+w//block)+x//block
    order=np.argsort(-mag[y,x])
    keep=order[np.unique(ids[order],return_index=True)[1]]
    y,x=y[keep],x[keep]
    scale=mag[y,x]
    p=dx[y,x]/scale
    r=dy[y,x]/scale
    # Profile averaged over three shifted traversals. The direction comes
    # from the image alone. Keep monotone profiles with visible endpoints.
    offsets=np.arange(-10,11,dtype='f')[None,:]
    xx=x[:,None].astype('f')+p[:,None]*offsets
    yy=y[:,None].astype('f')+r[:,None]*offsets
    def sample(g,xx,yy):
        return cv2.remap(g,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    lines=[sample(luma,xx-d*r[:,None],yy+d*p[:,None]) for d in (-1.25,0,1.25)]
    prof=(lines[0]+2*lines[1]+lines[2])*.25
    deriv=np.diff(prof,axis=1)
    delta=prof[:,-3:].mean(1)-prof[:,:3].mean(1)
    amp=np.maximum(.005,delta)
    coherence=delta/(np.abs(deriv).sum(1)+1.e-6)
    align=np.abs(lines[0]-lines[2]).mean(1)/amp
    good=(amp>.043)&(coherence>.69)&(align<.24)
    if not good.any():return None
    # Inverse peak of a line spread function, smoothed for subpixel phase.
    grad=(prof[:,12]-prof[:,8])/4.
    sharp=(prof[:,11]-prof[:,9])/2.
    ratio=np.maximum(.00001,(sharp*.8+grad*.2)/amp)
    radius=np.sqrt(np.maximum(0.,(.63662/ratio)**2-1.55))
    x=x[good];y=y[good]
    # Sample the source splat sheet, never a depth averaged across sheets.
    v=np.minimum(((y+.5)*a.shape[0]/h).astype(int),a.shape[0]-1)
    u=np.minimum(((x+.5)*a.shape[1]/w).astype(int),a.shape[1]-1)
    near=a[v,u,4]>.5
    data=np.where(near[:,None],a[v,u,3:],b[v,u,3:])
    q=data[:,0]/np.maximum(data[:,1],1.e-5)
    weight=(np.sqrt(np.minimum(amp,.5))*coherence**2/(1.+4*align))[good]
    # A compact bright plateau has a sharp circumference even when the
    # PSF is large. Its diameter carries the evidence, not the edge slope.
    peak=rgb.max(2)
    n,labels,stats,_=cv2.connectedComponentsWithStats((peak>.42).astype('uint8'))
    areas=stats[:,4]
    widths,heights=stats[:,2],stats[:,3]
    compact=(areas>12)&(areas<.0018*w*h)&(np.minimum(widths,heights)>.42*np.maximum(widths,heights))&(areas>.34*widths*heights)
    compact[0]=False
    emit=cv2.dilate(compact[labels].astype('uint8'),np.ones((13,13),np.uint8))
    use=emit[y,x]==0
    return Edges(x[use],y[use],radius[good][use],weight[use],q[use],near[use])


@dataclass
class Registration:
    scale:float=1.
    score:float=0.
    improvement:float=0.
    count:int=0
    spread:float=0.


def near_slope(e,settings,wh):
    """Bound the unbounded near side of the CoC from observed edge widths.

    Fix the measured focal plane and the finite infinity radius. A single
    positive slope on the near side preserves order and admits a consistent
    transform of every ellipsoid. Use the least restrictive of five spatial
    leave-out estimates, with a one-pixel sampling floor. Wide edges can
    include object texture, so they can veto a reduction but never enlarge it.
    """
    if e is None:return 1.
    f=settings.source_focus
    pitch=sensor_pitch(np.hypot(*wh),settings.focal,settings.equiv)
    radius=(e.q-f)*shift(settings.focal,f,f-1.)/(2*settings.fnumber*pitch)
    live=(radius>1.7)&(e.weight>.04)
    if live.sum()<48:return 1.
    groups=(e.x[live]//128+3*(e.y[live]//128))%5
    if len(np.unique(groups))<3:return 1.
    ratios=np.maximum(1.,e.radius[live])/radius[live]
    bound=max(np.median(ratios[groups!=j]) for j in range(5))
    return float(min(1.,bound/(1.-settings.source_uncertainty())))


def map_near(q,focus,slope):
    return np.minimum(q,focus+(q-focus)*slope)


def calibrate(e,settings,wh):
    """Fit a single metric scale using sharp ridges as censored CoC evidence.
    A broad transition need not be optical. Give it little influence. Reject
    fits that disagree between spatial groups or have little optical leverage.
    """
    if e is None or len(e.x)<48:return Registration()
    f=settings.source_focus
    k=shift(settings.focal,f,f-1.)/(2*settings.fnumber*
            sensor_pitch(np.hypot(*wh),settings.focal,settings.equiv))
    if k*f<2.5:return Registration()
    scales=np.exp(np.arange(-48,115)*.014)
    valid=(e.q>.045)&np.isfinite(e.q)
    cost=np.abs(e.q[:,None]*scales-f)*k
    score=np.exp(-.5*(cost/np.maximum(1.,e.radius*.8)[:,None])**2)
    wt=valid*e.weight/(.6+e.radius**2)
    if np.sum(wt>0)<48:return Registration()
    def vote(w):
        values=w@score/(w.sum()+1.e-12)
        best=int((values-.04*np.log(scales)**2).argmax())
        return scales[best],values[best],values[best]-values[48]
    scale,quality,gain=vote(wt)
    groups=(e.x//128+3*(e.y//128))%5
    parts=[vote(wt*(groups!=idx))[0] for idx in range(5)]
    spread=np.max(np.abs(np.log(np.array(parts)/scale)))
    if quality<.43 or gain<.08 or spread>.145 or abs(np.log(scale))<.04:
        scale=1.
    return Registration(float(scale),float(quality),float(gain),int(valid.sum()),float(spread))


def local_limit(q,e,settings,wh,near):
    """Reduce a conflicting CoC *magnitude*. No change of defocus sign.
    Estimate support on a 3-D grid of (image x, image y, inverse depth).
    Keep the two visibility sheets separate. Weak or absent ridges cannot
    overrule the scene. No use of the target image or target aperture.
    """
    if e is None:return q
    f=settings.source_focus
    k=shift(settings.focal,f,f-1.)/(2*settings.fnumber*
            sensor_pitch(np.hypot(*wh),settings.focal,settings.equiv))
    live=(e.near==near)&(e.radius<6.)&(e.weight>.04)
    if k*f<2.5 or live.sum()<12:return q
    # Inverse peak half-width of a disk step. Finite sensor integration,
    # clipping and upstream enhancement make this a soft constraint.
    obs=e.radius[live]
    z=e.q[live]
    width=np.abs(z-f)*k
    cap=np.maximum(.18,np.sqrt(np.maximum(0.,obs*obs-.75)))
    wt=e.weight[live]*np.minimum(1.,4./np.maximum(obs**2,.1))
    x=e.x[live]
    y=e.y[live]
    h,w=q.shape
    # Gaussian averaging with a sensor-space support independent of preview size.
    gx,gy=max(5,wh[0]//12),max(5,wh[1]//12)
    ids=(y*gy//wh[1])*gx+(x*gx//wh[0])
    qsmall=cv2.resize(q,(gx,gy),interpolation=cv2.INTER_AREA)
    v=np.zeros((gy,gx,2),np.float32)
    value=np.minimum(1.,cap/np.maximum(width,.01))
    a=int(max(-8,np.floor(k*(np.min(z)-f)/1.35)))
    b=int(min(12,np.ceil(k*(np.max(z)-f)/1.35)))
    for plane in range(a,b+1):
        z0=f+plane*1.35/k
        votes=wt*np.exp(-.5*((z-z0)*k/1.05)**2)
        if votes.sum()<.035:continue
        def splat(m):
            return cv2.GaussianBlur(np.bincount(ids,m,minlength=gx*gy).reshape(gy,gx),
                                    (0,0),3.4,borderType=cv2.BORDER_CONSTANT)
        weight=np.maximum(0.,1.-np.abs((qsmall-z0)*k/1.35))
        v[...,0]+=splat(votes)*weight
        v[...,1]+=splat(votes*(1.-value))*weight
    amount=v[...,1]/(v[...,0]+.002)
    amount=cv2.resize(amount,(w,h),interpolation=cv2.INTER_LINEAR)
    # A large global distance correction can give impossible *near-side*
    # disparities. Only use ridges seen beyond that focus, require many
    # independent sharp edges. A soft upper slope extrapolates to smooth
    # interiors, where a textureless ball would have no samples of its own.
    side=((z-f)*k>1.7)
    if side.sum()>38:
        residual=cap[side]/width[side]
        limit=float(np.clip(np.quantile(residual,.47),.12,1.))
        a=np.clip(((q-f)*k-.9)/.9,0.,1.)
        amount=np.maximum(amount,(1.-limit)*a)
    return q+(f-q)*amount


def register(rgb,scene,settings,zn,zb):
    e=edges(rgb,scene)
    wh=rgb.shape[1::-1]
    reg=calibrate(e,settings,wh)
    zn=zn*reg.scale
    zb=zb*reg.scale
    if e is not None and settings.local and reg.score>=.43:
        e.q=e.q*reg.scale
        zn=local_limit(zn,e,settings,wh,True)
        zb=local_limit(zb,e,settings,wh,False)
    return reg,zn,zb
