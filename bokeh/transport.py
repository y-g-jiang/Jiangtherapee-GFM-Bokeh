"""Spatially varying optical transport shared by experiments and file rendering."""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
import cv2
from .optics import trace,radii,pupil,DEFAULT_LENS,delta,shift
from .apo import table,bundle,psfs,rays
from .matching import design
from .fast import fast_fit
from .visibility import mobile_pair,optical_pair,covariance,marginal,blur


@dataclass
class Stats:
    matched:int=0
    inverse_limited:int=0
    capped:int=0
    worst_tv:float=0.
    before_tv:float=0.
    narrowed:bool=False
    measured_n:float=0.
    finite:bool=False
    extrapolated:bool=False
    edge_samples:int=0
    emitters:int=0
    recovered_pixels:int=0
    bridged:int=0
    guarded:int=0
    joint:int=0
    skipped_clipped:int=0
    refocused:int=0
    scale:float=1.
    votes:int=0
    agreement:float=0.
    backend:str="CPU"


def _rot(k,theta):
    # local +y maps onto (cos(theta),sin(theta)).
    side=k.shape[-1]
    h=side//2
    M=cv2.getRotationMatrix2D((h,h),90.-math.degrees(theta),1.)
    a=np.stack([cv2.warpAffine(v,M,(side,side)) for v in k])
    return a/np.maximum(a.sum((1,2),keepdims=True),1.e-15)


def _sampled(prof,field,z1,z2,angle,pitch,n):
    wave=min(prof['fields'],key=lambda d:abs(d['t']-field))
    xy=wave['cloud']
    rows=xy[(np.arange(n)*len(xy)//n)]
    c,s=np.cos(angle),np.sin(angle)
    v=[]
    for r in (z1,z2):
        x,y=(rows[:,:2]/pitch+rows[:,2:4]*r*(2*prof['n'])).T
        v.extend([x*s+y*c,-x*c+y*s])
    return np.stack([*v,np.full(n,1./n)],1).astype('f')


class Transport:
    def __init__(self,settings,wh,preview=False,*,native_wh=None):
        s=settings
        self.s=s
        self.wh=wh
        self.preview=preview
        self.stats=Stats()
        self.gpu=False
        self.diag=math.hypot(*wh)
        # Upper restoration limits refer to the captured sample grid. The
        # optical kernels themselves still live at the current render size.
        self.render_scale=self.diag/math.hypot(*(native_wh or wh))
        self.pitch=math.hypot(36,24)/self.diag
        self.limit=max(10,min(245,round(.075*self.diag)))
        self.tab=None
        if s.lens==DEFAULT_LENS and s.config==0 and .000001<s.focus<=1000/610 and s.aperture<=32:
            self.tab,info=table(s.focus,s.aperture,16 if preview else 48,24 if preview else 48,12 if preview else 16)
            self.stats.extrapolated=bool(info['extrapolated'])
            self.stats.finite=True
            self.lens=info
        else:
            self.lens=trace(s.lens,s.aperture,1536 if preview else 8192,s.config)
        self.src_tab=None
        if s.source_lens==DEFAULT_LENS and .000001<s.source_focus<=1000/610 and s.fnumber<=32:
            self.src_tab,self.src=table(s.source_focus,s.fnumber,16 if preview else 48,
                                         24 if preview else 48,12 if preview else 16)
            self.stats.extrapolated|=bool(self.src['extrapolated'])
        else:
            self.src=trace(s.source_lens,s.fnumber,4096) if s.source_lens else None
        if self.src:
            self.src_pitch=self.pitch*self.src['f']/s.equiv
        self.stats.measured_n=self.lens['n']
        self.stats.narrowed=any(a['fraction']<.999 for p in (self.src,self.lens)
            if p for a in p.get('fields',[]))
        # Cache is local to a frame. No mutable global state or reference cycle.
        self._lut={}
        self._fits={}
        self._pupils={}

    def coords(self,x,y):
        dx=x-.5*(self.wh[0]-1)
        dy=y-.5*(self.wh[1]-1)
        return min(1.,2*math.hypot(dx,dy)/self.diag),math.atan2(dy,dx)

    def pair(self,q):
        src,dst=radii(self.s,self.lens,q,self.diag)
        if self.src:
            src=shift(self.src['f'],self.s.source_focus,q)/(2*self.src['n']*self.src_pitch)
        return src,dst

    def _bundle(self,field,n):
        key=(field,n)
        if key not in self._lut:
            if len(self._lut)>24:self._lut.pop(next(iter(self._lut)))
            self._lut[key]=bundle(self.tab,field,n)
        return self._lut[key]

    def pupil_cut(self,field):
        return min(.82,max(0.,self.s.vignette*field**2))

    def uncertainty(self):
        return .025+.25*(1-self.s.confidence)

    def source(self,q,field,theta):
        src=self.pair(q)[0]
        r=float(np.clip(src,-self.limit,self.limit))
        key=(round(q,6),round(field,4),round(theta,4))
        if key in self._pupils:return self._pupils[key]
        err=self.uncertainty()
        if self.src_tab is not None:
            # Keep the nominal finite-focus rays. Perturb signed distance
            # from focus without rescaling the actual in-focus aberrations.
            n=4096 if self.preview else min(65536,max(4096,int(22*r*r)//2*2))
            cloud=bundle(self.src_tab,field,n)
            qs=[self.s.source_focus+(q-self.s.source_focus)*v for v in (1.,1.-err,1.+err)]
            data=[rays(cloud,z,self.src_pitch,theta) for z in qs]
            extent=max(np.maximum(abs(x),abs(y)).max() for x,y,_ in data)
            factor=min(1.,self.limit/max(1.,extent))
            h=math.ceil(factor*extent+1.)
            fam=np.stack([psfs((x*factor,y*factor,w),h) for x,y,w in data],1)
        elif self.src:
            h=math.ceil(1.5*abs(r)+5)
            pix=1./self.src_pitch
            srcs=[_rot(pupil(self.src,field,r*v,pix,h),theta) for v in (1-err,1.,1+err)]
            fam=np.stack(srcs,1)
        else:
            cut=self.pupil_cut(field)
            P=design(r,cut,theta,err,err*.75*field,4096 if self.preview else 16384)
            fam=np.broadcast_to(P,(3,*P.shape))
        if len(self._pupils)>32:self._pupils.pop(next(iter(self._pupils)))
        self._pupils[key]=fam
        return fam

    def forward(self,q,field,theta):
        return self.target(q,field,theta,seed=False)[0]

    def target(self,q,field,theta,seed=True):
        src,dst=self.pair(q)
        if max(abs(src),abs(dst))>self.limit:self.stats.capped+=1
        r=float(np.clip(dst,-self.limit,self.limit))
        old=min(abs(src),self.limit)
        if self.tab is not None:
            n=4096 if self.preview else min(65536,max(4096,int(22*r*r)//2*2))
            b=self._bundle(field,n)
            data=rays(b,q,self.pitch,theta)
            extent=max(abs(data[0]).max(),abs(data[1]).max())
            gain=self.s.strength*min(1.,self.limit/max(1.,extent))
            data=(data[0]*gain,data[1]*gain,data[2])
            h=math.ceil(extent*gain+1)
            return psfs(data,h),psfs(data,h,old) if seed else None
        h=max(3,math.ceil(abs(r)*1.48+4))
        if not seed:return _rot(pupil(self.lens,field,r,1/self.pitch,h),theta),None
        alt=math.copysign(math.sqrt(max(r*r-old*old,0)),r)
        return tuple(_rot(pupil(self.lens,field,v,1/self.pitch,h),theta) for v in (r,alt))

    def fitted(self,q,field,theta):
        key=(round(q,6),round(field,4),round(theta,5))
        if key in self._fits:return self._fits[key]
        src,dst=self.pair(q)
        if abs(src)>.32 and abs(dst)<=abs(src):
            self.stats.inverse_limited+=1
            h=np.stack([delta(1)]*3)
        elif max(abs(src),abs(dst))<.32:
            h=np.stack([delta(1)]*3)
        else:
            if abs(src)<.28:
                h=self.forward(q,field,theta)
            else:
                t,seed=self.target(q,field,theta)
                fam=self.source(q,field,theta)
                k=[]
                for p,T,S in zip(fam,t,seed):
                    fit,hi,start=fast_fit(p,T,S,5 if self.preview else 12)
                    self.stats.worst_tv=max(self.stats.worst_tv,hi)
                    self.stats.before_tv=max(self.stats.before_tv,start)
                    self.stats.matched+=1
                    k.append(fit)
                h=np.stack(k)
        if len(self._fits)>96:self._fits.pop(next(iter(self._fits)))
        self._fits[key]=h.astype('f')
        return self._fits[key]

    def paired(self,near,far,field,theta,source=False):
        n=48 if self.preview else 192
        a,b=self.pair(near)
        c,d=self.pair(far)
        if source and self.src is None:
            m=mobile_pair(a,c,theta,self.pupil_cut(field),n)
        elif source and self.src_tab is not None:
            m=optical_pair(bundle(self.src_tab,field,n),near,far,self.src_pitch,theta)
        elif not source and self.tab is not None:
            m=optical_pair(self._bundle(field,n),near,far,self.pitch,theta)
        else:
            m=(_sampled(self.src,field,a,c,theta,self.pitch*self.src['f']/self.s.equiv,n)
               if source else _sampled(self.lens,field,b,d,theta,self.pitch,n))
        if not source and self.tab is not None:m[:,:4]*=self.s.strength
        m[:,:4]=np.clip(m[:,:4],-self.limit,self.limit)
        return m


def edge_terms(alpha,bg,qn,qb,bank):
    """Piecewise local disparity. Evaluate only within the swept silhouette.
    Values outside this band have zero covariance if opacity is constant.
    """
    h,w=alpha.shape
    top=cv2.dilate(alpha,np.ones((5,5),'uint8'))
    bot=cv2.erode(alpha,np.ones((5,5),'uint8'))
    seeds=(top-bot)>.07
    if not seeds.any():return alpha.copy(),np.zeros_like(bg),np.zeros_like(bg)
    # Use local planes in short overlapping edge segments. Bin area is
    # independent of image exposure. Width is the maximum center shift.
    cap=bank.limit
    g0,g1=bank.pair(.0)
    v0,v1=bank.pair(1.)
    n0=np.maximum(abs((v0-g0)*qn+g0),abs((v1-g1)*qn+g1))
    rad=max(3,int(min(cap,np.percentile(n0[seeds],99.9)*1.3+3)))
    band=(cv2.dilate(alpha,np.ones((2*rad+1,)*2,'uint8'))-
          cv2.erode(alpha,np.ones((2*rad+1,)*2,'uint8')))>.02
    tile=128 if not bank.preview else 96
    blocks=[]
    for y0 in range(0,h,tile):
        for x0 in range(0,w,tile):
            y,x=np.nonzero(band[y0:y0+tile,x0:x0+tile])
            if not len(x):continue
            y+=y0
            x+=x0
            field,theta=bank.coords(np.mean(x),np.mean(y))
            near=float(np.median(qn[y,x]))
            far=float(np.median(qb[y,x]))
            s=bank.paired(near,far,field,theta,True)
            t=bank.paired(near,far,field,theta)
            blocks.append((y0//tile,x0//tile,y,x,s,t))
            bank.stats.edge_samples+=len(x)
    from . import accelerate,cuda_edges
    return accelerate.dispatch(bank,cuda_edges.integrate,_edge_cpu,alpha,bg,band,tile,blocks)


def _edge_cpu(alpha,bg,band,tile,blocks):
    h,w=alpha.shape
    As=alpha.copy()
    signed=np.zeros_like(bg)
    target=np.zeros_like(bg)
    for _,_,y,x,s,t in blocks:
        margin=2+int(np.ceil(max(abs(s[:,:4]).max(),abs(t[:,:4]).max())))
        x0,y0=max(0,x.min()-margin),max(0,y.min()-margin)
        box=np.s_[y0:min(h,y.max()+margin+1),x0:min(w,x.max()+margin+1)]
        a=alpha[box]
        where=np.zeros_like(a,bool)
        idx=(y-y0,x-x0)
        where[idx]=True
        As[y,x]=blur(a,marginal(s))[idx]
        signed[y,x]=covariance(a,bg[box],s,where=where)[idx]
        target[y,x]=covariance(a,bg[box],t,where=where)[idx]
    return As.clip(0,1),signed,target
