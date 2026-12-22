"""CUDA transport for the desktop renderer. All light, coverage and FFTs are FP32.

Kernels and plane selection are shared with the reference implementation. Only
one window is resident at a time. Cropping the valid centre of a circular
convolution prevents FFT wrap-around, even on the four image boundaries.
"""
import os
import traceback
import numpy as np
from scipy.fft import next_fast_len


def available(wh):
    if os.getenv('BOKEH_GPU','auto')=='0' or min(wh)<64:
        return False
    try:
        import torch
        if not torch.cuda.is_available():return False
        free,_=torch.cuda.mem_get_info()
        spare=torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
        return free+spare > (640<<20)+min(2800<<20,wh[0]*wh[1]*96)
    except (ImportError,OSError,RuntimeError):
        return False


def dispatch(bank,fast,reference,*args):
    if getattr(bank,'gpu',False):
        import torch
        from dataclasses import replace
        stats=replace(bank.stats)
        try:
            with torch.inference_mode():
                return fast(*args)
        except InterruptedError:
            raise
        except Exception:
            if os.getenv('BOKEH_GPU')=='strict':raise
            print('GPU optical stage failed:',fast.__name__,flush=True)
            traceback.print_exc()
            bank.stats=stats
            bank.stats.backend='CUDA / CPU'
            bank.gpu=False
        torch.cuda.empty_cache()
    return reference(*args)


def _tensor(a):
    import torch
    cpu=torch.from_numpy(np.ascontiguousarray(a,dtype='f'))
    return cpu.to('cuda',non_blocking=True)


def _rgb(a):
    return _tensor(a).permute(2,0,1).contiguous()


def _cpu(t):
    return t.permute(1,2,0).contiguous().cpu().numpy()


def _mask(depth,z,bounds):
    import torch
    if bounds is None:return torch.ones_like(depth)
    a,b=bounds
    lo=(depth-float(a))/(z-float(a)) if a is not None else None
    hi=(float(b)-depth)/(float(b)-z) if b is not None else None
    return (lo if hi is None else hi if lo is None else torch.minimum(lo,hi)).clamp_(0,1)


def _reflect(n,m,side):
    import torch
    # Match np.pad(..., mode='reflect') for arbitrary halo, even if m>=n.
    i=torch.arange(-2*m,side-2*m,device='cuda')
    if n==1:return i.zero_()
    i.remainder_(2*n-2)
    return torch.minimum(i,2*n-2-i)


def inverse(obs,pupil,steps,evidence=None):
    import torch
    from torch.fft import rfft2,irfft2
    h,w=obs.shape[-2:]
    m=pupil.shape[-1]//2
    shape=tuple(next_fast_len(n+4*m,real=True) for n in (h,w))
    yi,xi=(_reflect(n,m,d) for n,d in zip((h,w),shape))
    y=obs.index_select(-2,yi).index_select(-1,xi).clamp_min_(0)
    kernel=pupil/pupil.sum((1,2),keepdims=True,dtype='d')
    psf=torch.zeros((len(pupil),*shape),device='cuda')
    psf[:,:2*m+1,:2*m+1]=_tensor(kernel)
    H=rfft2(psf.roll((-m,-m),(-2,-1)))
    ht=H.conj().resolve_conj()
    x=extra=y
    floor=torch.finfo(y.dtype).eps*y.amax((-2,-1),keepdim=True).clamp_min_(1.)
    for j in range(steps):
        est=irfft2(rfft2(extra)*H,s=shape)
        ratio=y/torch.maximum(est,floor)
        prev=x
        adjoint=irfft2(rfft2(ratio)*ht,s=shape).clamp_min_(0)
        x=extra*adjoint
        extra=torch.maximum(torch.add(x,x-prev,alpha=j/(j+3.)),floor)
    crop=np.s_[:,2*m:2*m+h,2*m:2*m+w]
    light=x[crop]
    if evidence is None:return light,None
    loss=evidence.index_select(-2,yi).index_select(-1,xi)
    marked=irfft2(rfft2(ratio*loss)*ht,s=shape).clamp_min_(0)
    share=(marked/adjoint.clamp_min(1.e-30)).clamp_(0,1)
    return light,light*share[crop]


def _integrate(rgb,mass,psf,region,tagged=None,cover=None,identity=False):
    """Reuse the three OTFs for RGB, coverage, lost-light and occupancy."""
    import torch
    from torch.fft import rfft2,irfft2
    from torch.nn.functional import pad
    y,x=region
    r=psf.shape[-1]//2
    if identity or not r:
        g=mass[y,x]
        return (rgb[:,y,x]*g,g,None if tagged is None else (tagged[:,y,x]*g).sum(0),
                None if cover is None else cover[y,x])
    h,w=mass.shape
    # Only gather the halo needed by this plane. Image edges are replicated.
    t,b,l,d=y.start-r,y.stop+r,x.start-r,x.stop+r
    sy,sx=slice(max(t,0),b),slice(max(l,0),d)
    m=mass[sy,sx]
    planes=[rgb[:,sy,sx]*m,m.expand(3,-1,-1)]
    if tagged is not None:planes.append(tagged[:,sy,sx]*m)
    if cover is not None:planes.append(cover[None,sy,sx])
    a=torch.cat(planes)
    if t<0 or l<0 or b>h or d>w:
        a=pad(a,(max(0,-l),max(0,d-w),max(0,-t),max(0,b-h)),mode='replicate')
    # Quantize padding, not pixels. This avoids hundreds of different cuFFT plans.
    shape=tuple(next_fast_len((n+31)//32*32,real=True) for n in a.shape[-2:])
    K=rfft2(_tensor(psf),s=shape)
    v=rfft2(a,s=shape)
    n=6 if tagged is None else 9
    v[:n].view(-1,3,*v.shape[-2:]).mul_(K)
    if cover is not None:v[-1].mul_(K[1])
    out=irfft2(v,s=shape)[:,2*r:b-t,2*r:d-l]
    g=out[4].clamp_min(0)
    factor=g/out[3:6].clamp_min(1.e-7)
    factor[1].fill_(1.)
    # Small FFT tails are not valid colour measurements outside the support.
    factor.masked_fill_(g[None]<1.e-7,0.)
    col=out[:3].clamp_min(0)*factor
    lost=None if tagged is None else (torch.minimum(out[6:9].clamp_min(0),out[:3].clamp_min(0))*factor).sum(0)
    return col,g,lost,None if cover is None else out[-1]


def rear_sheet(rgb,depth,bank,progress,planes,interpolate,clipping=None):
    import torch
    from .lights import tiles
    from .clipping import light_fraction
    image=_rgb(rgb)
    q=_tensor(depth)
    out=torch.zeros_like(image)
    weights=torch.zeros_like(q)
    if clipping is not None:
        tags=_tensor(clipping.rear)
        marked=torch.zeros_like(q)
    for sl,region,(a,b,c,d),weight,psf,kernels in tiles(depth,bank,progress,planes):
        obs=image[:,sl[0],sl[1]]
        flagged=clipping is not None and clipping.rear[sl].any()
        evidence=tags[sl] if flagged else None
        measured=obs*evidence if flagged else None
        if psf is None or not any(k[-1] for k in kernels):
            light,estimated=obs,measured
        else:
            light,estimated=inverse(obs,psf,12 if bank.preview else 20,evidence)
        blend=_tensor(weight)
        lo,hi=depth[sl].min(),depth[sl].max()
        for z,bounds,goal,forward in kernels:
            if bounds is not None:
                low,high=bounds
                if (low is not None and hi<=low) or (high is not None and lo>=high):continue
            mask=_mask(q[sl],z,bounds)
            col,g,lost,_=_integrate(light if forward else obs,mask,goal,region,
                                    estimated if forward else measured)
            weights[a:b,c:d].addcmul_(g,blend)
            out[:,a:b,c:d].addcmul_(col,blend)
            if flagged:marked[a:b,c:d].addcmul_(lost,blend)
    if clipping is not None:
        fraction=light_fraction(_cpu(out),marked.cpu().numpy())
    result=_cpu(out/weights.clamp_min_(1.e-6))
    if not np.isfinite(result).all():raise ArithmeticError('non-finite GPU rear light')
    if clipping is not None:clipping.rear=fraction
    return result


def sheet(rgb,alpha,q,bank,nodes,progress,layer,clipping=None):
    import torch
    from torch.nn.functional import max_pool2d
    from .render import _tiling,_weight
    from .clipping import light_fraction
    h,w=q.shape
    image,opacity,depth=_rgb(rgb),_tensor(alpha),_tensor(q)
    near=layer=='近层'
    out=torch.zeros((4,h,w),device='cuda')
    if near:occupancy=torch.zeros_like(opacity)
    if clipping is not None:
        tagged=image*_tensor(clipping.near)
        marked=torch.zeros_like(opacity)
    windows=list(_tiling(w,h,bank.preview))
    for j,(cx,cy,x0,y0,x1,y1,blend) in enumerate(windows):
        progress('渲染'+layer+' · '+str(j+1)+' / '+str(len(windows)))
        field,theta=bank.coords(cx,cy)
        weight=_tensor(blend[...,0])
        buf=out[:,y0:y1,x0:x1]
        for z,bounds in nodes:
            halo=int(min(bank.limit,abs(bank.pair(z)[1])*1.6+8))
            sample=np.s_[max(0,y0-halo):min(h,y1+halo):3,max(0,x0-halo):min(w,x1+halo):3]
            if (alpha[sample]*_weight(q[sample],z,bounds)).max()<1.e-6:continue
            psf=bank.fitted(z,field,theta)
            r=psf.shape[-1]//2
            x2,y2=max(0,x0-r),max(0,y0-r)
            sl=np.s_[y2:min(h,y1+r),x2:min(w,x1+r)]
            likelihood=_mask(depth[sl],z,bounds)
            mass=opacity[sl]*likelihood
            flag=clipping is not None and clipping.near[sl].any()
            region=np.s_[y0-y2:y1-y2,x0-x2:x1-x2]
            idx=(slice(None),*sl)
            col,g,lost,cover=_integrate(image[idx],mass,psf,region,tagged[idx] if flag else None,
                                         likelihood if near else None,psf[1,r,r]>=.999999)
            buf[:3].addcmul_(col,weight)
            buf[3].addcmul_(g,weight)
            if flag:marked[y0:y1,x0:x1].addcmul_(lost,weight)
            if near:occupancy[y0:y1,x0:x1].addcmul_(cover,weight)
    if clipping is not None:
        fraction=light_fraction(_cpu(out[:3]),marked.cpu().numpy())
    if near:
        interior=-max_pool2d(-opacity[None],5,stride=1,padding=2)[0]
        u=((interior-.9)/.099).clamp_(0,1)
        out.div_((1+u*u*(3-2*u)*(occupancy-1)).clamp_min_(.1))
    result=_cpu(out)
    if not np.isfinite(result).all():raise ArithmeticError('non-finite GPU foreground')
    if clipping is not None:clipping.near=fraction
    return result

def _ramp(v,a,b):
    t=((v-a)/(b-a)).clamp_(0,1)
    return t*t*(3-2*t)


def _filter(v,taps,axis,step):
    # OpenCV pyrDown and GaussianBlur use reflect-101. Avoid tensor-core
    # rounding of the extremely small donor weights in the pyramid.
    import torch
    n=v.shape[axis]
    r=len(taps)//2
    i=torch.arange(-r,n+r,device='cuda')
    i=torch.minimum(i.abs(),2*n-2-i)
    a=v.index_select(axis,i).transpose(axis,-1)
    out=a[...,r:r+n:step]*taps[r]
    for j in range(r):
        out.add_(a[...,j:j+n:step]+a[...,2*r-j:2*r-j+n:step],alpha=taps[j])
    return out.transpose(axis,-1)


def _up(v,axis,n):
    import torch
    a=v.transpose(axis,-1)
    left=torch.cat((a[...,1:2],a[...,:-1]),-1)
    right=torch.cat((a[...,1:],a[...,-1:]),-1)
    even=(a*6+left+right)*.125
    odd=(a+right)*.5
    return torch.stack((even,odd),-1).flatten(-2)[...,:n].transpose(axis,-1)


def _extend(v,mask,sigma=0.):
    import torch
    import cv2
    a=torch.cat((v*mask,mask[None]))
    if sigma:
        taps=cv2.getGaussianKernel(round(8*sigma+1)|1,sigma,cv2.CV_32F).ravel().tolist()
        a=_filter(_filter(a,taps,2,1),taps,1,1)
    stack=[a]
    taps=(1/16,4/16,6/16,4/16,1/16)
    while min(a.shape[-2:])>6:
        a=_filter(_filter(a,taps,2,2),taps,1,2)
        stack.append(a)
    result=None
    while stack:
        a=stack.pop()
        m=a[-1]
        color=a[:-1]/m.clamp_min(1.e-10)
        if result is not None:
            up=_up(_up(result,2,a.shape[2]),1,a.shape[1])
            color=up+(color-up)*_ramp(m,.025,.50)
        result=color
    return result


def matte(rgb,alpha,hidden,valid,camera=False):
    """Same moving least squares and multiscale donor fit as plates.matte."""
    import torch
    from torch.nn.functional import max_pool2d
    a=_tensor(alpha).clamp_(0,1)
    top=max_pool2d(a[None],5,stride=1,padding=2)[0]
    bottom=-max_pool2d(-a[None],5,stride=1,padding=2)[0]
    rear=_ramp(top,.18,.015)
    core=_ramp(a,.85,.99)
    if not (rear.any() & core.any()):return alpha.clip(0,1),rgb,rgb
    image=_rgb(rgb)
    bg=_extend(image,rear)
    if hidden is not None:
        colour=_rgb(hidden)
        if camera:colour=colour.mean(0,keepdim=True)
        pred=colour*_extend((image+.003)/(colour+.003),rear,1.8)
        correction=torch.clamp(pred-bg,-.65*bg,.65*bg+.003)
        bg.add_(correction*_ramp(_tensor(valid),.45,.95)*(1-rear))
        del colour,pred,correction
    del rear
    fore=_extend(image,core,1.)
    slope=fore-bg
    size=slope.square().sum(0)
    reg=.0003+.012*(bg+fore).square().sum(0)
    del core
    diff=image-bg
    apparent=(((diff*slope).sum(0)+reg*a)/(size+reg)).clamp_(0,1)
    residual=(diff-slope*apparent).square().sum(0)
    w=(size/(size+reg))*(reg/(reg+residual))
    band=_ramp(top,.025,.84)*_ramp(bottom,.97,.35)
    est=a+w*band*(apparent-a)
    est.add_(_ramp(est,.985,1.)*(1.-est))
    signal=torch.sqrt(diff.square().sum(0)/(size+reg))
    est.mul_(torch.maximum(_ramp(top,.007,.115),_ramp(signal,.015,.105)))
    return est.cpu().numpy(),_cpu(bg),_cpu(fore)


def separate(rgb,coverage,fore,bg,cov):
    """GPU version of the constrained radiance projection in plates.py."""
    import torch
    from torch.nn.functional import avg_pool2d
    a=_tensor(coverage)[...,None]
    b=1.-a
    obs=(_tensor(rgb)+_tensor(cov)).clamp_min_(0)
    f,g=_tensor(fore),_tensor(bg)
    weak=_ramp(a[...,0],.5,.18)
    seen=obs-g
    error=(seen-a*(f-g)).square().sum(2)
    energy=avg_pool2d(torch.stack((error,seen.square().sum(2)))*weak,9,1,4)
    distrust=weak*(energy[0]/energy[1].clamp_min(1.e-15)).clamp_(0.,1.)
    del seen,error,energy,weak
    f.addcmul_(distrust[...,None],g-f)
    delta=(obs-a*f-b*g)/(a*a+b*b)
    f.addcmul_(a,delta)
    g.addcmul_(b,delta)
    front=torch.where(g<0,obs/a.clamp_min(1.e-12),f.clamp_min(0))
    rear=torch.where(f<0,obs/b.clamp_min(1.e-12),g.clamp_min(0))
    return front.cpu().numpy(),rear.cpu().numpy()
