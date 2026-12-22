"""Controlled reblur of a known texture at different captured and target distances."""
import json
import argparse
import numpy as np
from pathlib import Path
from scipy.fft import fft2,ifft2
from bokeh.matching import phone
from bokeh.refocus import transfer,otf,white_bounds,bands
from bokeh.apo import table,bundle,rays,psfs
from .benchmark import FOCUS,PITCH


def test_pattern():
    i,j=np.indices((144,192))
    t=np.arctan2(i-72,j-96)
    r=np.hypot(i-72,j-96)
    stripe=np.sign(np.cos(35*t+r*.02))
    star=.38+.14*stripe*(r<48)+.065*np.cos(5*t)
    return star+.11*np.cos(1.27*j)*np.cos(.82*i)+.07*np.cos(i*1.84+j*.2)


def mse_gain_ok(source,target,result):
    return np.sum((source-target)**2-(result.image-target)**2)>=result.gain-1.e-9


def bench(output,patch=None):
    records=[]
    clean=test_pattern() if patch is None else patch
    tag='pattern' if patch is None else 'portrait'
    Y=fft2(clean,norm='ortho')
    tab,_=table(FOCUS,2.)
    target=psfs(rays(bundle(tab,.05,8192),FOCUS,PITCH,-1.35),4)[1]
    truth=ifft2(Y*otf(target,Y.shape),norm='ortho').real
    for depth in [-.02,.01,.025,.04,.06,.095]:
        r=8.71**2/(2000*1.67*.0032)*(1/(1/FOCUS-depth)-FOCUS)/(1-.00871/(1/FOCUS-depth))
        pairs=[(phone(r*c,d,-1.35),target) for c in (.85,1.,1.15) for d in (.0,.018)]
        p=pairs[2][0]
        raw=ifft2(Y*otf(p,Y.shape),norm='ortho').real
        rng=np.random.default_rng(6300)
        for sigma in (.001,.004,.012):
            e=rng.normal(0,sigma,raw.shape)
            y=raw+e
            budget=white_bounds(y.shape,sigma)
            actual=np.sqrt(np.bincount(bands(y.shape).ravel(),
                                (abs(fft2(e,norm='ortho'))**2).ravel()))
            assert np.all(actual<=budget)
            deterministic=transfer(y,pairs,budget)
            assert mse_gain_ok(y,truth,deterministic)
            res=transfer(y,pairs,budget,iid=sigma)
            def mse(im):return float(np.mean((im-truth)**2))
            covered=bool(mse_gain_ok(y,truth,res))
            old=float(mse(y))
            new=float(mse(res.image))
            score=10*np.log10(old/max(1.e-20,new))
            row=dict(cm=round(depth*100,2),radius=r,sigma=sigma,snr_gain=score,old=old,new=new,
                     lower_gain=res.gain/y.size,active=res.bands_used,covered=covered,
                     deterministic=mse(deterministic.image),
                     max_factor=res.peak_gain,skip=res.absent_fraction)
            records.append(row)
            print(round(depth*100,2),round(r,2),sigma,np.round([score,res.peak_gain,res.absent_fraction],3))
            if sigma==.004:
                np.savez_compressed(output/f'refocus-{tag}-{depth}.npz',clean=truth,source=y,result=res.image)
    (output/f'refocus-{tag}.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--image',type=Path)
    args=p.parse_args()
    bench(args.output)
    if args.image:
        import cv2
        rgb=cv2.imread(str(args.image),-1)
        z=rgb[880:1024,1238:1430,1].astype(float)/np.iinfo(rgb.dtype).max
        bench(args.output,np.where(z<.04045,z/12.92,((z+.055)/1.055)**2.4))
