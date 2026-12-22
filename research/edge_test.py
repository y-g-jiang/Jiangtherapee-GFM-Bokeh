"""Stress an exclusion test. A rejected depth is not a new measurement."""
from pathlib import Path
import json,argparse
import numpy as np
from scipy.signal import fftconvolve
from bokeh.concentration import max_disc,conflict,disc_tv
from bokeh.matching import phone,center
from bokeh.witness import exclude


def patterns(seed):
    j,i=np.indices((96,96))
    t=i-.24*j-38.
    rng=np.random.default_rng(seed)
    return dict(step=(t>=0),fuzz=np.maximum(np.exp(-((t-3)/.66)**2),
         np.exp(-((t+2)/.44)**2)),mesh=(np.sin(t*.7)*np.sin(j*.42)>.35),
         skin=np.clip(.4+.14*np.sin(.14*i)+rng.normal(0,.08,i.shape),0,1),
         blended=.24+.35*(t>=0),textured=np.where(t>=0,.72,.05)+rng.uniform(0,.28,t.shape))


def bench():
    rng=np.random.default_rng(12308)
    results=[]
    for src in [1.2,2.,3.4,5.7,9.]:
        for cut in [0.,.15,.38]:
            for angle in [.08,1.12]:
                psfs=[phone(src*m,cut,angle) for m in (1.,1.4,2.)]
                for tag,image in patterns(int(20*src)).items():
                    y=fftconvolve(image.astype('d'),psfs[0],mode='same')[14:-14,14:-14]
                    eps=.0025
                    y+=rng.uniform(-eps,eps,y.shape)
                    scores=[float(conflict(y,k,1.,eps)) for k in psfs]
                    family=min(float(conflict(y,phone(src*2*m,c,angle),1.,eps))
                        for m in (.85,1.,1.15) for c in [cut,min(.85,cut+.10)])
                    group=[phone(src*2*m,c,angle) for m in (.85,1.,1.15)
                           for c in [cut,min(.85,cut+.10)]]
                    ps=[psfs[0],*group]
                    kernels=[center(k,max(map(len,ps))) for k in ps]
                    lower=exclude(y[12:56,12:56],kernels,eps,steps=48)
                    assert lower[0]<=eps+1e-8
                    results.append(dict(exact=float(lower[0]-eps),patch=float(lower[1:].min()-eps),r=src,cut=cut,theta=angle,kind=tag,
                        check=scores[0],large=scores[1],double=scores[2],robust=family))
    assert max(r['check'] for r in results)<1e-8
    for tag in sorted(set(r['kind'] for r in results)):
        rows=[r for r in results if r['kind']==tag]
        print(tag,len(rows),[sum(r[k]>1e-8 for r in rows) for k in ('check','large','double','robust','exact','patch')])
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    root=p.parse_args().output
    root.mkdir(exist_ok=True,parents=True)
    (root/'exclusion.json').write_text(json.dumps(bench(),indent=2))
