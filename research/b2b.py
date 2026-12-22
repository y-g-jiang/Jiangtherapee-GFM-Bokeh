"""Physical blur-to-blur transfer tests. No training or ground-truth-driven selection."""
from pathlib import Path
import argparse
import json
import math
import cv2
import numpy as np
from scipy.signal import fftconvolve
from .benchmark import Q,THETA,FIELD,PITCH,FOCUS,R
from bokeh.apo import table,bundle,rays,psfs
from bokeh.emitter import unit
from bokeh.matching import phone,design,center
from bokeh.fast import fast_fit
from bokeh.spectral import bridge,spectrum
from bokeh.moments import reconstruct,statistics
from bokeh.files import encode


def lens(n,field,angle,channel=1,count=32768):
    tab,info=table(FOCUS,n)
    p=rays(bundle(tab,field,count),Q,PITCH,angle)
    return p,psfs(p,50)[channel]


def emitters():
    y,x=np.mgrid[-10:11,-10:11]
    def spot(u,v,s):return np.exp(-((x-u)**2+(y-v)**2)/(2*s*s))
    return {k:unit(v) for k,v in dict(
        dot=spot(0,0,.4),double=spot(-3,-1,.7)+.75*spot(3,1,.7),
        ring=np.exp(-((np.hypot(x,y)-5)**2)/.35),
        bar=np.exp(-((x-.3*y)**2/1.9+y*y/27)),
        led=sum(spot(u,v,.55) for u in (-6,0,6) for v in (-5,0,5)),
        extended=(np.abs(y)<7)*(np.abs(x)<8)*(1+.8*np.cos(x/2))
    ).items()}


def cases():
    # Design uses a different quadrature than the independent forward render.
    for f,rot in [(.0,0.),(.36,THETA),(.86,-.75)]:
        for a,b in [(4.,2.),(2.8,2.),(2.,2.8),(2.,2.),(5.6,4.)]:
            yield f'apo{a:g}-apo{b:g}',f,rot,(a,b)
        yield 'phone-apo2',f,rot,(0.,2.)


def conv(a,b):
    return unit(fftconvolve(a,b))


def metric(a,g):
    return float(np.sum((a-g)**2)/np.sum(g*g))


def atom_case(case,out):
    label,field,theta,(src,dst)=case
    if src:
        _,p=lens(src,field,theta,count=65536)
        _,nom=lens(src,field,theta,count=16384)
        fam=np.stack([lens(src*(1+k),field,theta,count=16384)[1]
                      for k in (-.04,.0,.04)]) if src>2. else nom[None]
    else:
        p=phone(R,.25*field**2,theta,65536,half=50)
        nom=phone(R,.25*field**2,theta,16384,half=50)
        fam=center(design(R,.25*field**2,theta,.12,.06,16384),101)
    pupil,t=lens(dst,field,theta,count=32768)
    gt=lens(dst,field,theta,count=65536)[1]
    # Numerical error from two ray counts appears in the observed metrics.
    # Certificates below address the declared finite operator, not real glass.
    old=np.sqrt(2*np.trace(statistics(nom)[1]))
    seed=psfs(pupil,50,old)[1]
    h,hi,start=fast_fit(fam,t,seed)
    if abs(src-dst)<1.e-6:h=center(np.ones((1,1)),101)
    if src>0 and src<dst:h=center(np.ones((1,1)),101)
    size=225
    rows=[]
    for name,L in emitters().items():
        clean=conv(p,L)
        truth=center(conv(gt,L),size)
        truth_model=center(conv(t,L),size)
        raw=center(clean,size)
        shrink=center(conv(clean,seed),size)
        stack=center(conv(clean,t),size)
        fitted=center(conv(clean,h),size)
        # Strongly clipped samples intentionally tested separately.
        for condition in ('exact','family','noisy','clipped'):
            noise=0.
            obs=clean
            oracle=p if condition=='exact' else fam
            # For in-family simulations the true nominal member is among
            # the candidates. It is not selected or supplied as an index.
            if condition!='exact':
                obs=conv(nom,L)
                if condition=='clipped':
                    ceiling=.55*obs.max()
                    obs=unit(np.minimum(obs,ceiling))
                    # Explicit abstention on unknown flux with no upper bound.
                if condition=='noisy':
                    rng=np.random.default_rng(512)
                    obs=unit(np.maximum(0,obs+rng.uniform(-1.,1.,obs.shape)*1.e-7))
                    # max L1 change after re-normalization, for nonnegative inputs.
                    noise=2.*obs.size*1.e-7
            first=center(conv(obs,h),size)
            if condition=='clipped':
                direct,rich=first,first
                gain=0.
                crossings=0
            else:
                plain=bridge(obs,first,oracle,t,noise,directions=())
                ans=bridge(obs,first,oracle,t,noise)
                direct,rich=plain.image,ans.image
                gain=ans.gain
                crossings=ans.near_null
                assert np.sum((first-truth_model)**2-(rich-truth_model)**2)>=gain-2.e-12
            m=dict(input=center(obs,size),stack=center(conv(obs,t),size),
                  shrink=center(conv(obs,seed),size),fit=first,direct=direct,bridge=rich)
            if condition=='exact' and name in ('dot','ring','bar'):
                m['moments']=reconstruct(obs,first,t,[p],extent=10,spacing=1,
                        center_radius=.15,error=.1,steps=10,registration='chief').image
            errors={k:metric(v,truth) for k,v in m.items()}
            row=dict(lens=label,field=field,scene=name,condition=condition,crossings=crossings,
                     guarantee=gain/np.sum(truth_model**2),**errors)
            rows.append(row)
            if name in ('dot','double','ring','led') and condition in ('exact','family','clipped'):
                path=out/f'{label}-{field:.2f}-{name}-{condition}.npz'
                np.savez_compressed(path,truth=truth,**m)
    return rows


def simulate(out):
    rows=[]
    for spec in cases():
        take=atom_case(spec,out)
        rows.extend(take)
        print(spec[:2],np.round([np.mean([r[k] for r in take if r['condition']=='family'])
                 for k in ('input','shrink','fit','direct','bridge')],5),flush=True)
        (out/'summary.json').write_text(json.dumps(rows,indent=1))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--output',type=Path,required=True)
    d=a.parse_args().output/'b2b'
    d.mkdir(parents=True,exist_ok=True)
    simulate(d)
