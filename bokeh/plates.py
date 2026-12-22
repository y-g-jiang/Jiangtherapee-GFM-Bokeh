"""Estimate the two *observed* layers. Do not inject predicted skin colours."""
import cv2
import numpy as np


def ramp(v,a,b):
    z=np.clip((v-a)/(b-a),0.,1.)
    return z*z*(3-2*z)


def extend(x,mask,sigma=0.,*,prior=None):
    mono=x.ndim==2
    u=x[...,None] if mono else x
    y=np.concatenate([u*mask[...,None],mask[...,None]],2).astype('f')
    if sigma:y=cv2.GaussianBlur(y,(0,0),sigma)
    levels=[y]
    while min(levels[-1].shape[:2])>6:
        levels.append(cv2.pyrDown(levels[-1]))
    out=None
    for v in levels[::-1]:
        m=v[:,:,-1:]
        c=v[:,:,:-1]/np.maximum(m,1.e-10)
        if out is None and prior is not None:
            c=prior+(c-prior)*ramp(m,.025,.50)
        if out is not None:
            up=cv2.pyrUp(out,dstsize=(v.shape[1],v.shape[0]))
            if up.ndim==2:up=up[...,None]
            c=up+(c-up)*ramp(m,.025,.50)
        out=c
    return out[...,0] if mono else out


def matte(rgb,alpha,hidden,valid,camera=False):
    """Color-line fit in source radiance. Prior follows SHARP opacity.
    The moving least-squares colours are *not* a substitute for image detail.
    """
    a=alpha.astype('f').clip(0,1)
    top=cv2.dilate(a,np.ones((5,5),'uint8'))
    bottom=cv2.erode(a,np.ones((5,5),'uint8'))
    rear=ramp(top,.18,.015)
    # A fully covered strand can be narrower than the erosion window.
    # Keep it as a local donor even if a different surface is nearby.
    core=ramp(a,.85,.99)
    if not np.any(rear) or not np.any(core):return a,rgb,rgb
    bg=extend(rgb,rear)
    if hidden is not None:
        # For RAW only a scalar *relative* modulation of camera-space
        # radiance is allowed. No display RGB across a camera matrix.
        colour=hidden.mean(2,keepdims=True) if camera else hidden
        pred=colour*extend((rgb+.003)/(colour+.003),rear,1.8)
        correction=np.clip(pred-bg,-.65*bg,.65*bg+.003)
        bg=bg+correction*ramp(valid,.45,.95)[...,None]*(1-rear[...,None])
    fore=extend(rgb,core,1)
    slope=fore-bg
    size=(slope**2).sum(2)
    reg=.0003+.012*((bg+fore)**2).sum(2)
    apparent=np.clip((((rgb-bg)*slope).sum(2)+reg*a)/(size+reg),0,1)
    residual=((rgb-bg-slope*apparent[...,None])**2).sum(2)
    w=(size/(size+reg))*(reg/(reg+residual))
    band=ramp(top,.025,.84)*ramp(bottom,.97,.35)
    est=a+w*band*(apparent-a)
    est+=ramp(est,.985,1.)*(1.-est)
    # Respect real wisps even with sparse splats. A tiny shape with
    # neither nearby opacity nor a radiance residual has no support.
    signal=np.sqrt(((rgb-bg)**2).sum(2)/(size+reg))
    est*=np.maximum(ramp(top,.007,.115),ramp(signal,.015,.105))
    return est.astype('f'),bg.astype('f'),fore


def separate(rgb,coverage,fore,bg,cov):
    """Closest nonnegative pair of source radiances explaining the photo.

    With source coverage a, b=1-a, the colour constraint is
    a*F+b*B = Y+cov. Project both donor estimates onto this line. The
    foreground receives a²/(a²+b²) of the *premultiplied* residual. This
    limits contamination by texture while preserving a consistent mixture.
    At the nonnegativity boundary, clamp to the feasible line segment.
    An opaque foreground leaves its hidden background at the donor value.
    """
    # A single texture sample can agree with a bright foreground by
    # coincidence. Test that hypothesis over the *weak* observations in a
    # neighbourhood. The explained energy compares the mixture to seeing
    # only the background. Opaque neighbours must not validate stray dots.
    weak=ramp(coverage,.5,.18)
    evidence=np.empty((*coverage.shape,2),'f')
    for y in range(0,len(rgb),256):
        sl=slice(y,y+256)
        seen=np.maximum(rgb[sl]+cov[sl],0.)-bg[sl]
        error=seen-coverage[sl,:,None]*(fore[sl]-bg[sl])
        evidence[sl,:,0]=weak[sl]*(error**2).sum(2)
        evidence[sl,:,1]=weak[sl]*(seen**2).sum(2)
    energy=cv2.boxFilter(evidence,-1,(9,9),borderType=cv2.BORDER_CONSTANT)
    distrust=weak*np.clip(energy[...,0]/np.maximum(energy[...,1],1.e-15),0.,1.)
    del evidence,energy,weak
    front=np.empty_like(rgb)
    rear=np.empty_like(rgb)
    for y in range(0,len(rgb),256):
        sl=slice(y,y+256)
        a=coverage[sl,:,None]
        b=1.-a
        obs=np.maximum(rgb[sl]+cov[sl],0.)
        bg0=bg[sl]
        fg0=fore[sl]+distrust[sl,:,None]*(bg0-fore[sl])
        delta=(obs-a*fg0-b*bg0)/(a*a+b*b)
        f=fg0+a*delta
        g=bg0+b*delta
        # The ratio is only selected when the other colour hits zero.
        front[sl]=np.where(g<0,obs/np.maximum(a,1.e-12),np.maximum(f,0.))
        rear[sl]=np.where(f<0,obs/np.maximum(b,1.e-12),np.maximum(g,0.))
    return front,rear
