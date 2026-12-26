"""Nonnegative optical inversion and shared field-dependent pupil tiles."""
import numpy as np
from scipy.fft import rfft2, irfft2, next_fast_len


def inverse(y, pupil, steps, evidence=None):
    """Unrolled Poisson likelihood iterations on a reflected tile.
    The count of sources, their colours and shapes are never inputs.
    The pupil is normalized so the adjoint update conserves channel totals
    on the FFT lattice. Early stopping limits noise amplification.
    """
    y = np.maximum(y,0).transpose(2,0,1)
    h,w = y.shape[-2:]
    m = pupil.shape[-1]//2
    shape = tuple(next_fast_len(n+4*m,real=True) for n in (h,w))
    y = np.pad(y, ((0,0),(2*m,shape[0]-h-2*m),(2*m,shape[1]-w-2*m)), mode="reflect")
    psf = np.zeros((len(pupil),*shape),'f')
    psf[:,:2*m+1,:2*m+1] = pupil/pupil.sum((1,2),keepdims=True,dtype='d')
    H = rfft2(np.roll(psf,(-m,-m),axis=(1,2)))
    HT = H.conj()
    x = extrapolated = y
    floor = np.finfo(np.float32).eps * np.maximum(y.max((1,2),keepdims=True),1.)
    for j in range(steps):
        est = irfft2(H*rfft2(extrapolated),s=shape)
        ratio = y/np.maximum(est,floor)
        prev = x
        adjoint = np.maximum(irfft2(HT*rfft2(ratio),s=shape),0.)
        x = extrapolated*adjoint
        extrapolated = np.maximum(x+(j/(j+3.))*(x-prev),floor)
    crop = np.s_[:,2*m:2*m+h,2*m:2*m+w]
    light = x[crop].transpose(1,2,0)
    if evidence is None:return light
    # Split the final positive likelihood update by the fraction of the
    # observed counts at unreliable sites. Do not deconvolve a binary mask.
    loss = np.pad(evidence,((2*m,shape[0]-h-2*m),(2*m,shape[1]-w-2*m)),mode='reflect')
    marked = np.maximum(irfft2(HT*rfft2(ratio*loss),s=shape),0.)
    share = np.divide(marked,adjoint,out=marked,where=adjoint>0).clip(0,1)
    return light, light*share[crop].transpose(1,2,0)


def _taper(a,b,start,end,blend):
    i = np.arange(a,b,dtype='f')+.5
    return np.clip(np.minimum(i-start,end-i)/blend+1,0,1)


def source_psf(bank,q,field,theta):
    src,dst=map(abs,bank.pair(q))
    if src<=.28 or dst<=src:return None
    family=bank.source(q,field,theta)
    return (family[:1] if bank.src is None else family).mean(1)


def tiles(depth, bank, progress, planes, *, per_plane=False, coverage=None):
    """Share the exact tile bounds, halos and optical kernels across backends."""
    h,w = depth.shape
    step = 320 if not bank.preview else 128
    blend = step//6
    for y in range(0,h,step):
        progress(f'计算源镜头与目标镜头 · {y//step+1} / {(h+step-1)//step}')
        for x in range(0,w,step):
            y1,x1 = min(h,y+step),min(w,x+step)
            a,b = max(0,y-blend), min(h,y1+blend)
            c,d = max(0,x-blend), min(w,x1+blend)
            f,theta = bank.coords(.5*(x+x1-1),.5*(y+y1-1))
            # The spatial tile determines field, not object depth.
            halo = min(bank.limit*2, int(2*max(abs(bank.pair(z)[1]) for z,_ in planes))+8)
            window=np.s_[max(0,a-halo):b+halo,max(0,c-halo):d+halo]
            support = depth[window]
            if coverage is not None:
                support=support[coverage[window]>1.e-6]
                if not support.size:continue
            near,far = support.max(),support.min()
            kernels = []
            for z,bounds in planes:
                if bounds is not None:
                    lo,hi = bounds
                    if (lo is not None and near<=lo) or (hi is not None and far>=hi):
                        continue
                z0,z1 = map(abs,bank.pair(z))
                forward = z1>z0
                if forward:
                    kernel = bank.forward(z,f,theta) if hasattr(bank,'forward') else bank.target(z,f,theta)[0]
                else:
                    kernel = bank.fitted(z,f,theta)
                kernels.append((z,bounds,kernel,forward))
            if not kernels:continue
            if per_plane:
                psf={z:source_psf(bank,z,f,theta) for z,_,_,_ in kernels}
                padding=max((p.shape[-1] for p in psf.values() if p is not None),default=0)
            else:
                psf=source_psf(bank,float(np.median(depth[y:y1:3,x:x1:3])),f,theta)
                padding=0 if psf is None else psf.shape[-1]
            r = max(len(g[0])//2 for _,_,g,_ in kernels) + padding
            i,k = max(0,a-r),max(0,c-r)
            sl = np.s_[i:min(h,b+r),k:min(w,d+r)]
            weight = _taper(a,b,y,y1,blend)[:,None]*_taper(c,d,x,x1,blend)[None,:]
            region = np.s_[a-i:b-i,c-k:d-k]
            yield sl,region,(a,b,c,d),weight,psf,kernels


def rear_sheet(rgb, depth, bank, progress, planes, interpolate, clipping=None):
    """Use the same field position for source and destination. Blend outputs
    only inside overlapping tile interiors. Include both PSF supports outside
    each interior. No emitter detection, object labels or per-scene switches.
    """
    from .visibility import blur
    h,w = depth.shape
    out = np.zeros_like(rgb)
    weights = np.zeros((h,w),'f')
    marked = np.zeros_like(weights) if clipping is not None else None
    for sl,region,(a,b,c,d),weight,psf,kernels in tiles(depth,bank,progress,planes):
        obs = rgb[sl]
        steps = 12 if bank.preview else 20
        flagged = clipping is not None and clipping.rear[sl].any()
        if flagged:
            evidence = clipping.rear[sl]
            measured = obs*evidence[...,None]
            if psf is None:
                light,estimated = obs,measured
            else:
                light,estimated = inverse(obs,psf,steps,evidence)
        else:
            light = inverse(obs,psf,steps) if psf is not None else obs
        for z,bounds,goal,forward in kernels:
            mask = interpolate(depth[sl],z,bounds)
            if np.max(mask) == 0:
                continue
            green = blur(mask,goal[1])[region] if bounds is not None else 1.
            weights[a:b,c:d] += green*weight
            for ch in range(3):
                plane = (light if forward else obs)[...,ch]
                output = blur(plane*mask,goal[ch])[region]
                mass = (green if ch==1 or bounds is None else blur(mask,goal[ch])[region])
                factor = green/np.maximum(mass,1.e-7)
                out[a:b,c:d,ch] += output * weight * factor
                if flagged:
                    component = (estimated if forward else measured)[...,ch]
                    energy = blur(component*mask,goal[ch])[region]
                    marked[a:b,c:d] += np.clip(energy,0,np.maximum(0,output))*weight*factor
    if clipping is not None:
        from .clipping import light_fraction
        clipping.rear = light_fraction(out,marked)
    return out / np.maximum(weights[...,None],1.e-6)
