"""Separate compact rear emitters before integrating the extended sheet."""
import math
import cv2
import numpy as np
from .moments import kernel_image,statistics
from .footprint import constrain
from .spectral import bridge
from .paired import joint
from .plates import ramp


def isolated(bg,alpha,depth,bank):
    # Locate components by normalized *local* prominence. No camera-specific ROI.
    h,w=alpha.shape
    L=bg.max(axis=2)
    gate=(L>.32)&(alpha<.035)
    n,labels,stats,centers=cv2.connectedComponentsWithStats(gate.astype('uint8'))
    accepted=[]
    used=np.zeros((h,w),bool)
    for j in np.argsort(-stats[1:,4])+1:
        x,y,cx,cy,count=stats[j]
        if count<18:break
        u,v=np.rint(centers[j]).astype(int)
        q=float(depth[v,u])
        src,dst=map(abs,bank.pair(q))
        if src<2.2 or dst<1.35*src or max(src,dst)>bank.limit:continue
        if min(cx,cy)<.58*max(cx,cy) or count<.5*cx*cy:continue
        if not .56*src<math.sqrt(count/math.pi)<2.4*src:continue
        r=int(math.ceil(max(cx,cy)*.5+src))
        if min(u,v,w-1-u,h-1-v)<=r:continue
        sl=np.s_[v-r:v+r+1,u-r:u+r+1]
        a=alpha[sl]
        inside=(labels[sl]==j)
        dt=cv2.distanceTransform((~inside).astype('uint8'),cv2.DIST_L2,3)
        if np.any(a[dt<.68*src]>.1):continue
        if np.any((labels[sl]>0)&~inside&(dt<.55*src)):continue
        if np.any(used[sl]&(dt<.8*src)):continue
        ring=(dt>.55*src)&(dt<.95*src)&(labels[sl]==0)&(a<.06)
        if ring.sum()<28:continue
        floor=np.median(bg[sl][ring],0)
        component=np.maximum(bg[sl]-floor,0)
        if np.max(component[inside])<.18:continue
        samples=[component*ramp(dt,.4*src+t*src,0.)[...,None] for t in (0.,.2,.4)]
        mean=np.mean(samples,0)
        mass=mean.sum((0,1))
        k=mass.argmax()
        center,cov=statistics(mean[...,k])
        if np.linalg.norm(center)>.35*src:continue
        eig=np.linalg.eigvalsh(cov)
        if eig[0]<.075*src**2 or eig[1]>1.65*src**2:continue
        if src>38:continue
        field,angle=bank.coords(u,v)
        goal,_=bank.target(q,field,angle)
        H=bank.fitted(q,field,angle)
        Ps=bank.source(q,field,angle)
        side=len(goal[0])+2*r
        mid=side//2
        if min(u,v,w-1-u,h-1-v)<=mid:continue
        box=np.s_[v-mid:v+mid+1,u-mid:u+mid+1]
        pieces=[]
        for ch in range(3):
            if mass[ch]<1.e-6:
                mean[...,ch]=0.
                pieces.append(np.zeros((side,side)))
                continue
            obs=mean[...,ch]
            base=kernel_image(obs,H[ch],side)
            if mass[ch]>=.04*mass[k] and len(Ps[ch,0])<=side:
                spread=max(abs(s[...,ch]-obs).sum() for s in samples)/mass[ch]
                hit=np.any(bg[sl][...,ch][inside]>=.98)
                if not hit and spread<.18:
                    z=bridge(obs,base,Ps[ch],goal[ch],.005+spread,extra=.006,
                             directions=(1,3) if bank.preview else (1,2,4))
                    if z.gain>0:bank.stats.bridged+=1
                    base=z.image
                elif hit:bank.stats.skipped_clipped+=1
                # Only shape can be constrained with a clipped core. The
                # dark-guard allowance is an empirical background tolerance.
                guard=constrain(obs,base,Ps[ch],goal[ch],fraction=.095,
                    margin=.004+.17*spread,steps=5 if bank.preview else 10)
                chosen=guard
                # Both directions share the *same* reference. Do not compare
                # certificates of sequential steps against different images.
                if hit and not bank.preview and side<=179:
                    z=joint(obs,base,Ps[ch],goal[ch],bg[sl][...,ch]>=.98,
                        tolerance=max(.024,.012+spread),steps=24)
                    if z.gain>guard.gain:
                        chosen=z
                        bank.stats.joint+=1
                if chosen.gain>0:bank.stats.guarded+=1
                base=chosen.image
            pieces.append(base*mass[ch])
        contribution=np.stack(pieces,2).astype('f')
        # Detach before the tile operator, then restore once, with the same
        # measured flux. A difference against a *different* local PSF can
        # otherwise leave a negative ring at the boundary of a light.
        if np.any(mean>bg[sl]+1.e-6):continue
        if np.any(used[sl]&(mean.max(-1)>0)):continue
        used[sl]|=mean.max(-1)>0
        accepted.append((box,contribution,sl,mean))
        bank.stats.emitters+=1
        if len(accepted)>=16:break
    return accepted
