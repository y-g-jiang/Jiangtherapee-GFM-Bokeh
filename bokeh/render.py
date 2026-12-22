"""Single-view optical renderer. Linear, field-dependent, two visibility layers."""
import math
import cv2
import numpy as np
from .optics import Settings,DEFAULT_LENS
from .transport import Transport,Stats,edge_terms
from . import accelerate
from .scene import size,resize
from .plates import matte,ramp,extend,separate
from .visibility import blur
from .lights import rear_sheet
from .refocus import local_step
from .highlights import lift,camera_range


def _planes(q,alpha,bank):
    ok=alpha>1.e-3
    if not ok.any():return []
    val=q[ok]
    # Boolean indexing above gives us a private array for in-place selection.
    candidates=np.percentile(val,np.linspace(.35,99.65,257),overwrite_input=True)
    low,hi=candidates[[0,-1]]
    px=abs(bank.pair(1)[1]-bank.pair(0)[1])
    # Interpolating a sharp image and a wide blur retains a sharp ghost.
    # Bound gaps in signed blur radius, not in population quantiles.
    # asinh is linear around focus, logarithmic for the broadest discs.
    step=2.2 if bank.preview else 1.7
    if (hi-low)*px<step:return [(float(candidates[128]),None)]
    focus=bank.s.focus
    scale=4*step
    stride=64 if bank.preview else 32
    nodes=candidates[::stride]
    if low<focus<hi:nodes=np.append(nodes,focus)
    radii=np.arcsinh((candidates-focus)*px/scale)
    # Refine the worst represented populated interval first. This avoids
    # wasting PSF evaluations in entirely empty gaps between two surfaces.
    for _ in range((12 if bank.preview else 22)-len(nodes)):
        samples=np.arcsinh((nodes-focus)*px/scale)
        error=abs(radii[:,None]-samples).min(1)
        i=error.argmax()
        if error[i]*scale<step:break
        nodes=np.append(nodes,candidates[i])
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


def _sheet(rgb,alpha,q,bank,nodes,progress,layer,clipping=None):
    h,w=q.shape
    windows=list(_tiling(w,h,bank.preview))
    marked=np.zeros_like(alpha) if clipping is not None else None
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
            flagged=clipping is not None and clipping.near[sl].any()
            if flagged:tagged=v*clipping.near[sl][...,None]
            if psf[1,r,r]<.999999:
                g=blur(mass,psf[1])
                for c in range(3):
                    p=blur(v[...,c],psf[c])
                    if flagged:tagged[...,c]=blur(tagged[...,c],psf[c])
                    if c!=1:
                        # Do not tint a neutral edge merely because the three
                        # monochromatic coverage integrals differ slightly.
                        pc=blur(mass,psf[c])
                        scale=np.maximum(g,0)/np.maximum(pc,1.e-7)
                        p*=scale
                        if flagged:tagged[...,c]*=scale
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
            if flagged:
                marked[y0:y1,x0:x1]+=blend[...,0]*tagged[crop].sum(2)
            buf[:,:,3]+=blend[:,:,0]*mass[crop]
    if clipping is not None:
        from .clipping import light_fraction
        clipping.near=light_fraction(out[:,:,:3],marked)
    if occupancy is not None:
        # The ratio is exact for constant-opacity patches. Exterior planes
        # omitted by tile culling should not enter the denominator at an edge.
        interior=cv2.erode(alpha,np.ones((5,5),np.uint8))
        weight=ramp(interior,.9,.999)
        out/=np.maximum(.1,1.+weight*(occupancy-1.))[...,None]
    return out


def _restore_tiles(image,opacity,q,bank):
    """Limited refocus with a local, observed-data-only optical correction."""
    offset=abs(bank.pair(bank.s.focus)[0])
    if offset<.28:return image
    h,w=q.shape
    u0,u1=bank.pair(0)
    v0,v1=bank.pair(1)
    s=np.abs((v0-u0)*q+u0)
    d=np.abs((v1-u1)*q+u1)
    # Do not admit an unrecoverable source PSF just because a preview
    # downsampled it. The lower sampling limit is on the rendered grid.
    scale=bank.render_scale
    live=(d<s)&(d<2.5*scale)&(s>.28)&(s<4.*scale)&(opacity>.99)&(image.max(2)<.965)
    if not live.any():return image
    out=np.zeros((h,w),'f')
    support=np.zeros_like(out)
    lum=image.mean(2)
    size=160
    for y in range(0,h,size//2):
        for x in range(0,w,size//2):
            box=np.s_[y:min(y+size,h),x:min(x+size,w)]
            valid=live[box]
            if min(valid.shape)<48 or valid.mean()<.3:continue
            z=np.median(q[box][valid])
            field,theta=bank.coords(x+valid.shape[1]*.5,y+valid.shape[0]*.5)
            y0=lum[box]
            disparity=abs(q[box]-z)*abs(u1-v1)
            valid=valid&(disparity<1.)
            # The noise estimate must not see clipped or other-depth pixels.
            measured=cv2.erode(valid.astype('uint8'),None).astype(bool)
            if not measured.any() or y0[measured].std()<.002:continue
            hp=cv2.filter2D(y0,-1,np.array([[1,-2,1],[-2,4,-2],[1,-2,1]],'f'))
            sigma=max(1.e-4,np.median(abs(hp[measured]))/(.67449*6))
            target=bank.target(z,field,theta)[0][1]
            sources=bank.source(z,field,theta)[1]
            change,usable=local_step(y0,valid,sources,target,sigma)
            if not usable.any():continue
            ramp2=np.outer(np.hanning(y0.shape[0]),np.hanning(y0.shape[1])).astype('f')
            window=ramp2*usable*ramp(disparity,1.,.3)
            out[box]+=change*window
            support[box]+=window
            if change.any():bank.stats.refocused+=1
    # A common gain keeps the original chromaticity even near black.
    change=out/np.maximum(.3,support)
    gain=np.divide(change,lum,out=np.zeros_like(lum),where=lum>1.e-7)
    return image*np.maximum(0.,1.+gain[...,None])



def _depth(layer,wh):
    raw=resize(layer[:,:,3:],wh)
    z=raw[...,0]/np.maximum(raw[...,1],1.e-6)
    valid=ramp(raw[...,1],.1,.85)
    if not valid.any():return z
    return extend(z,valid,.65)


def render(image,scene,s,limit=0,progress=lambda _:None,camera=False,*,diagnostic=None,correction=None,
           recovered=None,unbounded=False,clipping=None,cache=None):
    if min(image.shape[:2])<8:raise ValueError('图像太小')
    if min(s.focus,s.source_focus,s.focal,s.equiv,s.fnumber)<=0:raise ValueError('镜头参数无效')
    wh=size(image.shape,limit or max(image.shape))
    # An explicit unchanged prescription, aperture and plane must not
    # pass through visibility reconstruction, clipping recovery or filtering.
    n=s.aperture or (2. if s.lens==DEFAULT_LENS else 0.)
    if (s.strength==0 or (s.source_lens and s.source_lens==s.lens and s.config==0 and
        abs(s.fnumber-n)<1.e-7 and abs(s.source_focus-s.focus)<1.e-7 and s.strength==1.)):
        return resize(image,wh).copy(),Stats()
    progress('计算光瞳与像差')
    bank=Transport(s,wh,bool(limit),native_wh=image.shape[1::-1])
    bank.gpu=accelerate.available(wh)
    if bank.gpu:bank.stats.backend='CUDA'
    if camera:
        if recovered is None:
            progress('从原始通道估计高光颜色')
            recovered=lift(image,bank.stats)
        elif recovered.shape!=image.shape:
            raise ValueError('高光恢复与原片尺寸不匹配。')
    source=recovered if camera else image
    # These are observed layers, independent of the selected focus or lens.
    # Pipeline owns a single preview cache and immutable clipping evidence.
    if (cache and cache['scene'] is scene and cache['source'] is source
            and cache['key']==(wh,camera,clipping is not None)):
        rgb,alpha,bg,zn,zb,fore_prior=cache['plates']
        if clipping is not None:clipping.near,clipping.rear=cache['loss']
    else:
        rgb=resize(source,wh)
        A,B=scene.layers
        a=resize(A[:,:,4],wh).clip(0,1)
        valid=resize(B[:,:,4],wh)
        hidden=resize(B[:,:,:3],wh)/np.maximum(valid[...,None],1.e-5)
        alpha,bg,fore_prior=accelerate.dispatch(bank,accelerate.matte,matte,rgb,a,hidden,valid,camera)
        if clipping is not None:clipping.split(alpha)
        del a,hidden,valid
        zn=_depth(A,wh)
        zb=_depth(B,wh)
        if cache is not None:
            cache.update(scene=scene,source=source,key=(wh,camera,clipping is not None),
                         plates=(rgb,alpha,bg,zn,zb,fore_prior),
                         loss=(clipping.near,clipping.rear) if clipping is not None else None)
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
    # Solve jointly in observed linear light, before either PSF transfer.
    fore,bg=accelerate.dispatch(bank,accelerate.separate,separate,rgb,As,fore_prior,bg,c_src)
    del c_src,fore_prior
    # Use an extended rear layer where a foreground can move away.
    planes=_planes(zb,1-alpha,bank)
    if planes:
        bg=_restore_tiles(bg,1-alpha,zb,bank)
        if camera:
            rear=accelerate.dispatch(bank,accelerate.rear_sheet,rear_sheet,bg,zb,bank,progress,planes,_weight,clipping)
        else:
            # Display RGB has already passed through an unknown tone curve.
            # Do not assume sensor counts or fit a shot-noise likelihood.
            far=accelerate.dispatch(bank,accelerate.sheet,_sheet,bg,np.ones_like(alpha),zb,bank,planes,progress,'远层')
            rear=far[:,:,:3]/np.maximum(far[:,:,3:],1.e-6)
            del far
    else:rear=rgb
    del bg,zb
    fgnodes=_planes(zn,As,bank)
    if fgnodes:
        fore=_restore_tiles(fore,As,zn,bank)
        f=accelerate.dispatch(bank,accelerate.sheet,_sheet,fore,As,zn,bank,fgnodes,progress,'近层',clipping)
        opacity=np.clip(f[:,:,3:],0,1)
        visible=f[:,:,:3]/np.maximum(f[:,:,3:],1.e-6)
        # A covariance of alpha and B cannot make visible light negative.
        # A hard edge lock would prevent genuine aperture disocclusion.
        front=visible*opacity
        back=np.maximum((1-opacity)*rear-c_dst,0)
        result=front+back
        if clipping is not None:clipping.combine(front.sum(2),back.sum(2))
    else:
        result=rear
        if clipping is not None:clipping.combine(None,None)
    # Carry over-range scene light to development. Only the linear DNG and
    # the camera preview require the bounded representation.
    if camera and unbounded:return np.maximum(result,0.),bank.stats
    return (camera_range(result) if camera else np.clip(result,0,1)),bank.stats
