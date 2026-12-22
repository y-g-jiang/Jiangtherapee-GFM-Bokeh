"""Censoring stress. Optical model, mass lower bound and no exposure oracle."""
import json
import argparse
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve
from .benchmark import R,THETA
from .b2b import emitters,lens,conv,metric
from bokeh.censor import protect,missing_bound,support_disk
from bokeh.apo import psfs
from bokeh.fast import fast_fit
from bokeh.matching import center,design,phone


def simulate(out):
    records=[]
    for field,angle in [(.36,THETA),(.86,-.75)]:
        pupil,t=lens(2.,field,angle)
        cut=.25*field*field
        P=design(R,cut,angle,.12,.075,32768)
        src=phone(R,cut,angle,32768)
        h=fast_fit(P,t,psfs(pupil,50,R)[1])[0]
        for scene,x in emitters().items():
            L=x.copy()
            y=conv(src,L)
            truth=center(conv(t,L),161)
            for fraction in (1.,.8,.45,.18,.05):
                clip=fraction*y.max()
                observed=np.minimum(y,clip)
                # Known support not shape, radius=10 on proposed scenes.
                # Gaussian tails outside that radius are included in support.
                mask=center((L>=0).astype(int),161)>0
                low=observed.sum()
                blind=center(observed>=clip,161)
                free=observed[observed<clip].sum()
                high=missing_bound(mask,blind,P,free)
                if high<1.-1.e-10:raise ArithmeticError('infeasible mass')
                b=center(fftconvolve(observed,h).clip(0),161)
                z=protect(b,t,mask,low,high,steps=18)
                z2=protect(b,t,mask,low,np.inf,steps=18)
                for v in [z,z2]:
                    assert np.sum((b-truth)**2-(v.image-truth)**2)>v.gain-1.e-11
                row=dict(scene=scene,field=field,threshold=fraction,
                         flux=low,upper=float(high) if np.isfinite(high) else None,
                         input=metric(b,truth),cone=metric(z2.image,truth),
                         finite=metric(z.image,truth),recovered=z.flux)
                records.append(row)
                if scene in ('dot','double','led') and field==.36:
                    np.savez_compressed(out/f'censor-{scene}-{fraction}.npz',y=observed,
                                        b=b,cone=z2.image,after=z.image,truth=truth)
    (out/'saturated.json').write_text(json.dumps(records,indent=2))
    for frac in [1.,.8,.45,.18,.05]:
        q=[v for v in records if v['threshold']==frac]
        print(frac,sum(v['upper']==None for v in q),
              np.round([np.mean([v[m] for v in q]) for m in ['flux','recovered','input','cone','finite']],6))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    simulate(p.parse_args().output)
