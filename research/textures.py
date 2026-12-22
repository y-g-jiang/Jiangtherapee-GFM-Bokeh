"""Already-defocused continuous textures, periodic and with physical linear edges."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.signal import fftconvolve
from bokeh.fast import fast_fit
from bokeh.matching import design,phone,center
from bokeh.relative import relative_kernel,Fourier,spatial
from bokeh.apo import psfs
from .benchmark import R,THETA
from .b2b import lens


def charts(n):
    # No letters or scene images supplied to the inverse filter.
    i,j=np.indices((n,n))
    ropes=np.zeros((n,n))
    for k in (.315,-.45,.82):
        ropes=np.maximum(ropes,.77*np.exp(-((np.mod(j+k*i,n/7)-n/14)/2.)**2))
    rng=np.random.default_rng(342)
    y=np.fft.fftfreq(n)
    rr=y[None,:]**2+y[:,None]**2
    field=spatial(Fourier(rng.normal(size=(n,n)))/(rr+.0005)**.7)
    field=np.clip(field/field.std()*.14+.33,.06,.89)
    return {'mesh':.04+ropes,'stone':field,
            'slats':.05+.85*((j//26+i//42)%2),
            'bars':.5+.36*np.sin(2*np.pi*j*(4+np.floor(i/(n/9))*3)/n),
            'textile':np.where(((i+j)//8%2==0)&(j//6%2==0),field,.68*field+.23)}


def report(out):
    n=315
    allrows=[]
    for field,theta in ((.36,THETA),(.86,-.75)):
        for f1,f2 in ((0.,2.),(4.,2.),(2.8,2.),(5.6,4.),(2.,2.8),(2.,2.)):
            k=f'apo{f1:g}-apo{f2:g}' if f1>0 else 'phone-apo2'
            cloud,t=lens(f2,field,theta)
            gt=lens(f2,field,theta,count=65536)[1]
            if f1:
                spec=[f1*level for level in (.96,1.,1.04) if f1*level>=2]
                family=np.stack([lens(N,field,theta,count=16384)[1] for N in spec])
                known=next(i for i,v in enumerate(spec) if v==f1)
                p=family[known]
                samples=[p,np.einsum('i,ijk->jk',np.full(len(spec),1/len(spec)),family),
                    lens(f1*1.027,field,theta,count=65536)[1],
                    lens(f1*1.27,field,theta,count=65536)[1]]
            else:
                cut=.25*field**2
                family=design(R,cut,theta,.12,.075,32768)
                p=phone(R,cut,theta,32768)
                samples=[p,family.mean(0),phone(R*.93,.019+cut,theta,65536),
                         phone(R*.825,cut+.03,theta,65536,1.205,-.21)]
            from bokeh.moments import statistics
            old=np.sqrt(2*np.trace(statistics(p)[1]))
            seed=psfs(cloud,50,old)[1]
            h=fast_fit(family,t,seed)[0]
            if f1>=2 and f1<=f2:h=center(np.ones((1,1)),101)
            # Fixed support at application, audited on the periodic lattice
            # and checked again by valid linear convolution away from edges.
            filt={}
            for how in ['capsule','pairs']:
                result=relative_kernel(family,t,center(h,129),.001,.13,method=how)
                filt[how]=result.kernel
            if f1==f2:filt={key:h for key in filt}
            xlist=charts(n)
            sdict={}
            for name,L in xlist.items():
                truth=fftconvolve(L,gt,mode='same')
                for sid,ptrue in enumerate(samples):
                    observed=fftconvolve(L,ptrue,mode='same')
                    for sigma in (0.,.005,.018):
                        y=observed+np.random.default_rng(214).normal(0,sigma,observed.shape)
                        Z=dict(input=y)
                        for method,q in dict(shrink=seed,fit=h,**filt).items():
                            Z[method]=fftconvolve(y,q,mode='same')
                        # Valid region with no truncation of either convolution.
                        sl=np.s_[115:-115,115:-115]
                        metrics={m:float(np.mean((v[sl]-truth[sl])**2)) for m,v in Z.items()}
                        allrows.append(dict(lens=k,field=field,sample=sid,scene=name,noise=sigma,**metrics))
                        if sid==2 and sigma==.005 and name in ('mesh','stone','slats'):
                            sdict[name]=np.stack([z[sl] for z in [*Z.values(),truth]])
            print(k,field,len(allrows),flush=True)
            np.savez_compressed(out/f'{k}-{field}-texture.npz',**sdict)
            (out/'textures.json').write_text(json.dumps(allrows,indent=1))
    for k in dict.fromkeys(r['lens'] for r in allrows):
        for sigma in [0.,.005,.018]:
            a=np.array([[r[m] for m in ['fit','capsule','pairs']] for r in allrows
                         if r['lens']==k and r['noise']==sigma])
            print(k,sigma,'relative',np.round(a.mean(0)/a[:,0].mean(),3),
                  'worse',np.sum(a[:,2]>a[:,0]+1.e-10))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    report(p.parse_args().output)
