"""Same-observation pairs for a finite-aperture local imaging model.

No texture, learned model or measured scene is needed. The two latent scenes
remain in [0, 1]. Only forward convolution with positive normalized PSFs is used.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve
from scipy.special import jn_zeros, j1
from bokeh.apo import table, bundle, rays, psfs
from bokeh.matching import phone
from bokeh.refocus import otf
from .benchmark import Q, FOCUS, PITCH, R


def probability(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all() or a.min() < 0 or not a.sum() > 0:
        raise ValueError('positive PSF required')
    return a / a.sum()


def indistinguishable(p1, p2, t1, t2):
    """Two compatible radiance distributions with exactly the same observation.

    Construct the strongest central-pixel separation within the common seed
    construction. All convolutions are linear, with enough free halo.
    """
    p1, p2, t1, t2 = map(probability, (p1, p2, t1, t2))
    if p1.shape != p2.shape or t1.shape != t2.shape:
        raise ValueError('align the two sources and two targets before comparing')
    delta = fftconvolve(t1, p2) - fftconvolve(t2, p1)
    seed = (delta[::-1, ::-1] > 1e-15).astype(float)
    if not seed.any():
        seed.fill(.5)
    a, b = fftconvolve(seed, p2), fftconvolve(seed, p1)
    y1, y2 = fftconvolve(a, p1), fftconvolve(b, p2)
    z1, z2 = fftconvolve(a, t1), fftconvolve(b, t2)
    at = tuple(d//2 for d in z1.shape)
    sep = float(z1[at] - z2[at])
    residual = float(abs(y1-y2).max())
    if residual > 1e-11 or abs(sep - abs(delta).sum()/2) > 1e-11:
        raise ArithmeticError('inconsistent forward convolution')
    return dict(input_error=residual, target_gap=sep, worst_lower=sep*.5), (a,b,y1,z1,z2)


def hidden_tone(p, t, eps, size=768):
    """Minimax peak-error lower bound at a known PSF, bounded adversarial noise."""
    if not 0 <= eps <= .5:
        raise ValueError('noise range')
    P, T = [otf(probability(k), (size, size)) for k in (p,t)]
    # A and B use the same source kernel. Their sinusoidal terms can be hidden
    # by opposite noise. Align the object phase with the target at pixel zero.
    mag = np.minimum(.5, np.divide(eps, abs(P), out=np.full(P.shape,.5), where=abs(P)>0))
    bound = mag * abs(T)
    bound[0,0] = 0.
    j,i = np.unravel_index(np.argmax(bound), bound.shape)
    f = np.fft.fftfreq(size)
    return dict(eps=eps, fx=float(f[i]), fy=float(f[j]), amplitude=float(mag[j,i]),
                observed=float(mag[j,i]*abs(P[j,i])), worst_lower=float(bound[j,i]))


def run(root):
    root.mkdir(exist_ok=True, parents=True)
    out=[]
    panels=[]
    for field,theta in [(0., 0.), (.86, -.75)]:
        def optical(n,q=Q):
            r = rays(bundle(table(FOCUS,n)[0],field,65536),q,PITCH,theta)
            return psfs(r,60)[1]
        def mobile(scale=1.,cut=0.):
            return phone(R*scale,max(0.,.25*field**2+cut),theta,65536,half=60)
        target = optical(2.)
        altered = Q + .12*(FOCUS-Q)
        for tag, a, b, changed in [
                ('aperture',optical(3.84),optical(4.16),target),
                ('phone-radius',mobile(.88),mobile(1.12),target),
                ('phone-cut',mobile(cut=-.06*field),mobile(cut=.06*field),target),
                ('phone-depth',mobile(),mobile(.88),optical(2.,altered))]:
            record, images = indistinguishable(a,b,target,changed)
            record.update(tag=tag,field=field)
            out.append(record)
            if field > 0:
                crops=[]
                for img in images:
                    h=len(img)//2
                    crops.append(img[h-92:h+93,h-92:h+93])
                panels.append(np.hstack(crops))
            print(tag,field,record['target_gap'],record['input_error'])
            np.savez_compressed(root/f'ambiguity-{field}-{tag}.npz',
                                x1=images[0],x2=images[1],y=images[2],z1=images[3],z2=images[4])
        for tag, a in [('f4', optical(4.)), ('phone', mobile())]:
            for eps in [.001,.004,.012]:
                row=hidden_tone(a,target,eps)
                row.update(tag=tag,field=field)
                out.append(row)
                print(tag,field,eps,round(row['worst_lower'],6))
    import cv2
    cv2.imwrite(str(root/'ambiguity.png'), np.rint(np.clip(np.vstack(panels),0.,1.)*255).astype('uint8'))
    zero = jn_zeros(1,1)[0]
    print('ideal radius x2, first zero target contrast',float(abs(j1(2*zero)/zero)))
    (root/'ambiguity.json').write_text(json.dumps(out,indent=2),encoding='utf8')


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,required=True)
    run(ap.parse_args().output)
