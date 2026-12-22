"""Same censored stimuli as the footprint experiment, multi-bin price."""
from pathlib import Path
import argparse,json
import numpy as np
from .b2b import R,THETA,lens,emitters,conv,metric,psfs,center,fast_fit,design,phone
from bokeh.footprint import constrain
from bokeh.paired import joint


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
                    clip=(y>=fraction*raw.max())&(fraction<1.)
                    before=center(conv(y,h),161)
                    g=constrain(y,before,P,t,fraction=.075,margin=.003,steps=12)
                    a=joint(y,before,P,t,clip,tolerance=.024,steps=24)
                    pred=a.image if a.gain>g.gain else g.image
                    rows.append(dict(scene=scene,field=field,actual=actual,threshold=fraction,
                        before=metric(before,truth),guard=metric(g.image,truth),after=metric(pred,truth),
                        branch="joint" if a.gain>g.gain else "guard",gain=a.gain,status=a.status,before_abs=metric(before*y.sum(),truth),
                        after_abs=metric(pred*y.sum(),truth)))
            print(field,actual,len(rows),flush=True)
    (out/'alternative.json').write_text(json.dumps(rows,indent=2))
    for group in ('family','unseen'):
        for threshold in [1.,.8,.45,.18,.05]:
            v=[z for z in rows if z['actual']==group and z['threshold']==threshold]
            print(group,threshold,sum(z['branch']=='joint' for z in v),sum(z['after']>z['guard']+1.e-9 for z in v),
                    np.round([np.mean([z[k] for z in v]) for k in ('before','guard','after','before_abs','after_abs')],6),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
