"""Fully censored, partially censored, and multi-colour emission."""
from pathlib import Path
import json
import argparse
import numpy as np
from scipy.signal import fftconvolve
from bokeh.chroma import lower_colour
from bokeh.matching import design,phone
from bokeh.fast import fast_fit
from bokeh.apo import psfs
from .benchmark import R,THETA
from .b2b import lens,emitters,conv


def run(d):
    x=emitters()
    rows=[]
    for i,(field,theta) in enumerate(((.36,THETA),(.86,.44))):
        cut=.25*field**2
        p=phone(R,cut,theta,65536)
        fam=design(R,cut,theta,.12,.06)
        case,t=lens(2.,field,theta)
        h=fast_fit(fam,t,psfs(case,50,R)[1])[0]
        for which in ('double','ring','bar','led','overlap','hidden'):
            for exposure in (1.2,1.85,2.7,5.2):
                a=x.get(which,x['ring'])
                rgb=a[...,None]*np.array([.29,.67,1.])
                if which=='overlap':
                    rgb+=np.roll(x['double'],5,axis=0)[...,None]*np.array([1.,.42,.23])
                if which=='hidden':
                    rgb+=x['dot'][...,None]*np.array([.35,.22,.09])
                def convolve(v,k):
                    return np.stack([fftconvolve(z,k).clip(0.) for z in v.transpose(2,0,1)],2)
                y=convolve(rgb,p)
                scale=exposure/y.max()
                y*=scale
                gt=convolve(rgb*scale,t)
                M=np.minimum(y,1.)
                r=lower_colour(M,1.,M.max(2)>.18)
                err=lambda m:float(np.sum(abs(m-y))/y.sum())
                rel=lambda m:(m.sum((0,1))-y.sum((0,1)))/y.sum((0,1))
                row=dict(field=field,source=which,power=exposure,status=r.status,
                         before=err(M),after=err(r.values),max_excess=float((r.values-y).max()),
                         original=rel(M).tolist(),recovered=rel(r.values).tolist())
                rows.append(row)
                if i==0 and exposure in (1.85,5.2):
                    np.savez_compressed(d/f'colour-{which}-{exposure}.npz',source=M,
                        before=convolve(M,h),after=convolve(r.values,h),truth=gt)
    for source in dict.fromkeys(r['source'] for r in rows):
        a=[r for r in rows if r['source']==source]
        print(source,len(a),sum(r['status']=='supported' for r in a),
             np.round([np.mean([r[k] for r in a]) for k in ['before','after']],4),
             'largest overshoot',round(max(r['max_excess'] for r in a),5))
    (d/'colour.json').write_text(json.dumps(rows,indent=1))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
