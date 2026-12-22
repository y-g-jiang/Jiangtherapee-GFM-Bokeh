"""Independent spot tests, with off-grid geometry and out-of-family sources."""
import numpy as np
import argparse
import json
from pathlib import Path
from scipy.signal import fftconvolve
from bokeh.moments import reconstruct,statistics,kernel_image,unit
from bokeh.matching import phone
from .benchmark import THETA,R


def sim(out):
    z=np.load(out/'kernel-2.0-G.npz')
    H,S,T,P=[z[x] for x in ('h','seed','T','P')]
    X,Y=np.indices((21,21),dtype=float)-10
    def lobe(cx,cy,s):return np.exp(-((X-cx)**2+(Y-cy)**2)/(2*s*s))
    shapes=dict(dot=lobe(0,0,.01),pair=lobe(-2,1,.6)+lobe(2,-1,.6),
                strip=lobe(0,0,2.3)*(abs(X)<1.5),ring=(abs(np.hypot(X,Y)-4.)<.5).astype(float),
                wide=lobe(0,0,3.5),misplaced=lobe(3.1,1.2,1.2))
    ps=list(P[[0,4,8]])+[phone(R*.94,.088,THETA,65536),
                phone(R,.075,THETA,65536,1.18,.45),phone(R,.24,THETA,65536)]
    outdata=[]
    for shape,v in shapes.items():
        for j,p in enumerate(ps):
            latent=unit(v)
            input_light=fftconvolve(latent,p).clip(0.)
            truth=kernel_image(latent,T,115)
            b=kernel_image(input_light,H,115)
            r=reconstruct(input_light,b,T,[P],extent=10,spacing=1,steps=12,
                center_radius=.4,error=.03,registration='chief')
            a,beta=statistics(latent)
            known=j<=2 and np.max(np.hypot(X,Y)[latent>1.e-15])<=10
            f=lambda k:float(np.sum((k-truth)**2)/(truth*truth).sum())
            gain=r.gain/np.sum(truth**2)
            row=dict(scene=shape,j=j,status=r.status,in_set=bool(known),
                     guarantee=float(gain),error=[f(kernel_image(input_light,S,115)),f(b),f(r.image)])
            outdata.append(row)
            if known:assert row['error'][1]-row['error'][2]>=gain-1.e-8
        x=outdata[-len(ps):]
        print(shape,[(r['status'][:2],int(100*(1-r['error'][2]/r['error'][1]))) for r in x])
        (out/'moment-sim.json').write_text(json.dumps(outdata,indent=2))


def real(out):
    z=np.load(out/'kernel-2.0-G.npz')
    H,T,P=[z[x] for x in ('h','T','P')]
    data=[]
    for center in (803,886,1744):
        d=np.load(out/f'orig-{center}-1.npz')
        y,m=d['y'],d['mask']
        a,b=np.indices(y.shape)-21
        rr=np.hypot(a,b)
        phases=[]
        for rad in [14,15,16,17,18]:
            v=np.median(y[(rr>rad)&(rr<=rad+2)&m])
            f=(y-v).clip(0.)*(rr<rad)*m
            phases.append(f/f.sum())
        # For this sensitivity experiment use identical target and camera
        # fields to isolate the inverse. Never infer absolute saturated flux.
        L=np.mean(phases,0)
        s=np.array([statistics(f)[1] for f in phases])
        u=np.array([statistics(f)[0] for f in phases])
        var=np.max(abs(np.linalg.eigvalsh(s-statistics(L)[1])))
        delta=np.max(np.linalg.norm(u-statistics(L)[0],axis=1))
        base=kernel_image(L,H,125)
        for option,pp in [('wide',[P]),('narrow',[P[3:6]])]:
            r=reconstruct(L,base,T,pp,extent=10,spacing=1,steps=16,
                    center_radius=delta+.5,error=var+.5,registration='fixed')
            row=dict(center=center,range=option,status=r.status,noise=float(var),
                    delta=float(delta),gain=float(r.gain/(base*base).sum()),
                    change=float(abs(r.image-base).sum()/2),clip=int(((y>=1)&m).sum()))
            print(center,option,row['status'],np.round([var,delta,row['gain'],row['change']],5))
            data.append(row)
            np.savez_compressed(out/f'moments-{center}-{option}.npz',estimated=r.image,base=base)
    (out/'moment-real.json').write_text(json.dumps(data,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    d=p.parse_args().output
    sim(d)
    if (d/'orig-803-1.npz').exists():real(d)
