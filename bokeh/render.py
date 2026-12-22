"""Single-view optical renderer. Linear, field-dependent, two visibility layers."""
import math
import cv2
import numpy as np
from .optics import Settings,DEFAULT_LENS
from .transport import Transport,Stats,edge_terms
from .scene import size,resize
from .plates import matte,ramp,extend
from .visibility import blur
from .components import isolated
from .refocus import transfer,white_bounds
from .matching import phone
from .highlights import lift


def _planes(q,alpha,bank):
    ok=alpha>1.e-3
    if not ok.any():return []
    val=q[ok]
    low,hi=np.percentile(val,[.35,99.65])
    px=abs(bank.pair(1)[1]-bank.pair(0)[1])
    n=min(6 if bank.preview else 12,max(1,int((hi-low)*px/(2.2 if bank.preview else 1.7))+1))
    if n==1:return [(float(np.median(val)),None)]
    nodes=np.percentile(val,np.linspace(.35,99.65,n))
    if low<bank.s.focus<hi:nodes=np.append(nodes,bank.s.focus)
    nodes=np.unique(np.round(nodes,5))
    if len(nodes)==1:return [(float(nodes[0]),None)]
    return [(float(z),(nodes[j-1] if j else None,nodes[j+1] if j<len(nodes)-1 else None))
            for j,z in enumerate(nodes)]


def _weight(z,q,bounds):
    if bounds is None:return 1.
    a,b=bounds
    lo=(z-float(a))/(q-a) if a is not None else 1.
    hi=(float(b)-z)/(b-q) if b is not None else 1.
    return np.clip(np.minimum(lo,hi),0,1).astype('f')


def _tiling(w,h,preview):
    step=min(840,max(w,h)/(2 if preview else 3))
    xs=np.linspace(0,w-1,max(3,1+math.ceil(w/step)))
    ys=np.linspace(0,h-1,max(3,1+math.ceil(h/step)))
    dx,dy=xs[1],ys[1]
    for cy in ys:
        for cx in xs:
            x0=max(0,int(cx-dx))
            y0=max(0,int(cy-dy))
            x1=min(w,math.ceil(cx+dx)+1)
            y1=min(h,math.ceil(cy+dy)+1)
            a=np.clip(1-abs(np.arange(x0,x1)-cx)/dx,0,1).astype('f')
            b=np.clip(1-abs(np.arange(y0,y1)-cy)/dy,0,1).astype('f')
            yield (cx,cy,x0,y0,x1,y1,(b[:,None]*a[None,:])[:,:,None])


def _sheet(rgb,alpha,q,bank,nodes,progress,layer):
    h,w=q.shape
    windows=list(_tiling(w,h,bank.preview))
    out=np.zeros((h,w,4),'f')
    occupancy=np.zeros_like(alpha) if layer=='近层' else None
    for j,(cx,cy,x0,y0,x1,y1,blend) in enumerate(windows):
        progress('渲染'+layer+' · '+str(j+1)+' / '+str(len(windows)))
        field,theta=bank.coords(cx,cy)
        for z,bounds in nodes:
            # Skip unsupported plane/tile combinations before tracing.
            halo=int(min(bank.limit,abs(bank.pair(z)[1])*1.6+8))
            sample=np.s_[max(0,y0-halo):min(h,y1+halo):3,max(0,x0-halo):min(w,x1+halo):3]
            if (alpha[sample]*_weight(q[sample],z,bounds)).max()<1.e-6:continue
            psf=bank.fitted(z,field,theta)
            r=psf.shape[1]//2
            x2=max(0,x0-r)
            y2=max(0,y0-r)
            sl=np.s_[y2:min(h,y1+r),x2:min(w,x1+r)]
            likelihood=_weight(q[sl],z,bounds)
            mass=alpha[sl]*likelihood
            if mass.max()<1.e-8:continue
            v=rgb[sl]*mass[...,None]
            if psf[1,r,r]<.999999:
                g=blur(mass,psf[1])
                for c in range(3):
                    p=blur(v[...,c],psf[c])
                    if c!=1:
                        # Do not tint a neutral edge merely because the three
                        # monochromatic coverage integrals differ slightly.
                        pc=blur(mass,psf[c])
                        p*=np.maximum(g,0)/np.maximum(pc,1.e-7)
                    v[...,c]=p
                mass=g
            crop=np.s_[y0-y2:y1-y2,x0-x2:x1-x2]
            if occupancy is not None:
                # A constant opaque sheet must remain opaque at depth gradients.
                # Only normalize inside the observed solid region. The silhouette
                # needs its swept aperture and the unobserved complementary layer.
                if bounds is None:occupancy[y0:y1,x0:x1]+=blend[...,0]
                else:
                    cover=blur(likelihood,psf[1]) if psf[1,r,r]<.999999 else likelihood
                    occupancy[y0:y1,x0:x1]+=blend[...,0]*cover[crop]
            buf=out[y0:y1,x0:x1]
            buf[:,:,:3]+=blend*v[crop]
            buf[:,:,3]+=blend[:,:,0]*mass[crop]
    if occupancy is not None:
        # The ratio is exact for constant-opacity patches. Exterior planes
        # omitted by tile culling should not enter the denominator at an edge.
        interior=cv2.erode(alpha,np.ones((5,5),np.uint8))
        weight=ramp(interior,.9,.999)
        out/=np.maximum(.1,1.+weight*(occupancy-1.))[...,None]
    return out


def _restore_tiles(image,opacity,q,bank):
    """Small focus moves. No correction through mixed edges or strong saturation."""
    offset=abs(bank.pair(bank.s.focus)[0])
    if offset<.28:return image
    h,w=q.shape
    out=np.zeros((h,w),'f')
    support=np.zeros_like(out)
    lum=image.mean(2)
    u0,u1=bank.pair(0)
    v0,v1=bank.pair(1)
    s=np.abs((v0-u0)*q+u0)
    d=np.abs((v1-u1)*q+u1)
    live=(d<s)&(d<2.5)&(s>.28)&(s<4.)&(opacity>.99)&(image.max(2)<.965)
    if not live.any():return image
    size=160
    for y in range(0,h,size//2):
        for x in range(0,w,size//2):
            box=np.s_[y:min(y+size,h),x:min(x+size,w)]
            valid=live[box]
            if min(valid.shape)<48 or valid.mean()<.3:continue
            z=np.median(q[box][valid])
            src,dst=bank.pair(z)
            field,theta=bank.coords(x+valid.shape[1]*.5,y+valid.shape[0]*.5)
            y0=lum[box]
            if y0.std()<.002:continue
            # A working white-noise level from second differences. The iid
            # guarantee on synthetic patches does not extend to this estimate.
            hp=cv2.filter2D(y0,-1,np.array([[1,-2,1],[-2,4,-2],[1,-2,1]],'f'))
            sigma=max(1.e-4,np.median(abs(hp[valid]))/(.67449*6))
            f=np.pad(y0,14,mode='reflect')
            target=bank.target(z,field,theta)[0][1]
            pairs=[(k,target) for k in bank.source(z,field,theta)[1]]
            if max(max(len(a),len(b)) for a,b in pairs)>=min(f.shape):continue
            res=transfer(f,pairs,white_bounds(f.shape,sigma),iid=sigma)
            change=res.image[14:-14,14:-14]-y0
            ramp2=np.outer(np.hanning(y0.shape[0]),np.hanning(y0.shape[1])).astype('f')
            window=ramp2*valid*ramp(abs(q[box]-z)*abs(u1-v1),1.,.3)
            out[box]+=change*window
            support[box]+=window
            if res.bands_used:bank.stats.refocused+=1
    return np.maximum(0,image+(out/np.maximum(.3,support))[...,None])


def _depth(layer,wh):
    raw=resize(layer[:,:,3:],wh)
    z=raw[...,0]/np.maximum(raw[...,1],1.e-6)
    valid=ramp(raw[...,1],.1,.85)
    if not valid.any():return z
    return extend(z,valid,.65)


def render(image,scene,s,limit=0,progress=lambda _:None,camera=False,*,diagnostic=None,correction=None):
    if min(image.shape[:2])<8:raise ValueError('图像太小')
    if min(s.focus,s.source_focus,s.focal,s.equiv,s.fnumber)<=0:raise ValueError('镜头参数无效')
    wh=size(image.shape,limit or max(image.shape))
    # An explicit unchanged prescription, aperture and plane must not
    # pass through visibility reconstruction, clipping recovery or filtering.
    n=s.aperture or (2. if s.lens==DEFAULT_LENS else 0.)
    if (s.strength==0 or (s.source_lens and s.source_lens==s.lens and s.config==0 and
        abs(s.fnumber-n)<1.e-7 and abs(s.source_focus-s.focus)<1.e-7 and s.strength==1.)):
        return resize(image,wh).copy(),Stats()
    rgb=resize(lift(image) if camera else image,wh)
    progress('计算光瞳与像差')
    bank=Transport(s,wh,bool(limit))
    A,B=scene.layers
    a=resize(A[:,:,4],wh).clip(0,1)
    valid=resize(B[:,:,4],wh)
    hidden=resize(B[:,:,:3],wh)/np.maximum(valid[...,None],1.e-5)
    alpha,bg=matte(rgb,a,hidden,valid,camera)
    del a,hidden,valid
    zn=_depth(A,wh)
    zb=_depth(B,wh)
    if s.register:
        from .evidence import register
        reg,zn,zb=register(image,scene,s,zn,zb)
        bank.stats.scale=reg.scale
        bank.stats.votes=reg.count
        bank.stats.agreement=reg.score
    if correction is not None:
        zn,zb=correction(image,alpha,zn,zb,bank)
    progress('计算前后层共同可见的光线')
    As,c_src,c_dst=edge_terms(alpha,bg,zn,zb,bank)
    if diagnostic is not None:diagnostic('visibility',alpha,As,c_src,c_dst)
    # The photographed layer already contains the *source* pupil covariance.
    # Remove it before relative transfer. Convert back to a straight color only
    # where the visible support is adequate.
    fore=rgb-(1-As[...,None])*bg+c_src
    limit_f=max(float(rgb.max()),1.)
    fore=np.clip(fore/np.maximum(As[...,None],.012),0.,limit_f)
    del c_src
    progress('估计独立光源的形状与可见光量')
    corrections=isolated(bg,alpha,zb,bank)
    if corrections:
        bg=bg.copy()
        for _,_,source,part in corrections:
            bg[source]=np.maximum(0.,bg[source]-part)
    # Use an extended rear layer where a foreground can move away.
    mask=np.ones_like(alpha)
    bgnodes=_planes(zb,1-alpha,bank)
    if bgnodes:
        bg=_restore_tiles(bg,1-alpha,zb,bank)
        far=_sheet(bg,mask,zb,bank,bgnodes,progress,'远层')
        rear=far[:,:,:3]/np.maximum(far[:,:,3:],1.e-6)
        for sl,df,_,_ in corrections:rear[sl]+=df
        del far
    else:rear=rgb
    del bg,zb,mask
    fgnodes=_planes(zn,As,bank)
    if fgnodes:
        fore=_restore_tiles(fore,As,zn,bank)
        f=_sheet(fore,As,zn,bank,fgnodes,progress,'近层')
        opacity=np.clip(f[:,:,3:],0,1)
        visible=f[:,:,:3]/np.maximum(f[:,:,3:],1.e-6)
        # A covariance of alpha and B cannot make visible light negative.
        # A hard edge lock would prevent genuine aperture disocclusion.
        result=visible*opacity+np.maximum((1-opacity)*rear-c_dst,0)
    else:result=rear
    return np.clip(result,0,1),bank.stats
