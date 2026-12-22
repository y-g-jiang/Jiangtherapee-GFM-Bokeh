"""Off-grid and mismatched point-spread functions. Never waive an abstention."""
import argparse
import json
from pathlib import Path
import numpy as np
from .b2b import lens,metric,conv,emitters
from bokeh.matching import center,phone,design
from bokeh.fast import fast_fit
from bokeh.spectral import bridge
from bokeh.apo import psfs
from .benchmark import THETA,R


def run(d):
    rows=[]
    for field,angle in ((.36,THETA),(.86,-.75)):
        cut=.25*field*field
        pupil,t=lens(2.,field,angle,count=32768)
        true_target=lens(2.,field,angle,count=65536)[1]
        for typ in ('phone','apo'):
            if typ=='phone':
                fam=design(R,cut,angle,.12,.075,32768)
                seed=psfs(pupil,50,R)[1]
                cases=[('nominal',phone(R,cut,angle,81920)),
                       ('inside',phone(R*1.079,cut+.044,angle,81920)),
                       ('reverse',phone(R*.935,cut+.046,angle,81920)),
                       ('coma',phone(R*1.06,cut+.041,angle,81920,1.14,.77)),
                       ('too_large',phone(R*1.25,cut+.11,angle,81920)),
                       ('too_small',phone(R*.72,cut,angle,81920))]
            else:
                fam=np.stack([lens(n,field,angle,count=16384)[1] for n in (3.84,4.,4.16)])
                seed=psfs(pupil,50,17.4)[1]
                cases=[(label,lens(n,field,angle,count=65536)[1]) for label,n in
                       [('nominal',4.),('inside',3.91),('reverse',4.09),
                        ('too_large',3.15),('too_small',5.)]]
            h=fast_fit(fam,t,seed)[0]
            for case,p in cases:
                for scene,L in emitters().items():
                    obs=conv(p,L)
                    truth=center(conv(true_target,L),225)
                    base=center(conv(obs,h),225)
                    y=bridge(obs,base,fam,t,.003,extra=.004)
                    row=dict(family=typ,field=field,case=case,scene=scene,
                             baseline=metric(base,truth),bridge=metric(y.image,truth),
                             accepted=y.status=='improved',why=y.status)
                    rows.append(row)
            print(typ,field,len(rows),flush=True)
            (d/'stress.json').write_text(json.dumps(rows,indent=2))
    for k in dict.fromkeys(r['case'] for r in rows):
        z=[v for v in rows if v['case']==k]
        print(k,len(z),sum(v['accepted'] for v in z),
              sum(v['bridge']>v['baseline']+1.e-8 for v in z),
              np.round([np.mean([v[x] for v in z]) for x in ('baseline','bridge')],5))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
