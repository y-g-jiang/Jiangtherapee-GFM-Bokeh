"""Uncalibrated shape constraints. Independent render and forward kernels."""
from pathlib import Path
import argparse,json
import numpy as np
from .b2b import R,THETA,lens,emitters,conv,metric,psfs,center,fast_fit,design,phone
from bokeh.footprint import constrain


def run(out):
    rows=[]
    for field,angle in [(.36,THETA),(.86,-.75)]:
        pupil,t=lens(2.,field,angle)
        truth_psf=lens(2.,field,angle,count=65536)[1]
        cut=.25*field**2
        P=design(R,cut,angle,.12,.075,16384)
        h=fast_fit(P,t,psfs(pupil,50,R)[1])[0]
        for actual,src in [('family',phone(R,cut,angle,65536)),
                           ('unseen',phone(1.18*R,cut+.10,angle,32768,1.12,.39))]:
            for scene,x in emitters().items():
                raw=conv(src,x)
                truth=center(conv(truth_psf,x),161)
                for fraction in (1.,.8,.45,.18,.05):
                    y=np.minimum(raw,fraction*raw.max())
                    before=center(conv(y,h),161)
                    g=constrain(y,before,P,t,fraction=.075,margin=.003,steps=12)
                    pred=g.image
                    rows.append(dict(scene=scene,field=field,actual=actual,threshold=fraction,
                        before=metric(before,truth),after=metric(pred,truth),gain=g.gain,status=g.status,
                        before_abs=metric(before*y.sum(),truth),after_abs=metric(pred*y.sum(),truth)))
                    if field==.36 and actual=='family' and fraction in (.18,.8):
                        np.savez_compressed(out/f'guard-{scene}-{fraction}.npz',y=y,b=before,
                                            shape=pred,truth=truth)
    (out/'guard.json').write_text(json.dumps(rows,indent=2))
    for group in ('family','unseen'):
        for threshold in [1.,.8,.45,.18,.05]:
            v=[z for z in rows if z['actual']==group and z['threshold']==threshold]
            print(group,threshold,sum(z['gain']>0 for z in v),sum(z['after']>z['before']+1.e-9 for z in v),
                    np.round([np.mean([z[k] for z in v]) for k in ('before','after','before_abs','after_abs')],6),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
