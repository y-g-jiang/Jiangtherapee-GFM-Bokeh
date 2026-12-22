"""RGB f/4 to f/2 at fixed geometry. Paired ray simulation and actual renderer.
The known one-plane depth is isolated here from SHARP errors in the photo suite.
"""
import cv2
import json
import numpy as np
import argparse
from pathlib import Path
from dataclasses import replace,asdict
from .benchmark import FOCUS
from bokeh.render import render
from bokeh.optics import Settings,DEFAULT_LENS
from bokeh.apo import table,bundle,rays,psfs
from bokeh.scene import Scene
from bokeh.files import encode
from bokeh.visibility import blur
from bokeh.transport import Transport


def background(h,w):
    rng=np.random.default_rng(7113)
    y,x=np.indices((h,w),dtype='f')
    sky=np.exp(-.5*((y-.54*h)/(.26*h))**2)
    light=np.exp(-.5*((x-.4*w)/(.24*w))**2)
    a=np.stack([.009+.021*sky*light,.012+.025*sky,.029+.06*sky],axis=-1)
    for _ in range(57):
        u=int(rng.uniform(0,w))
        v=int(rng.uniform(.31,.62)*h)
        bw=int(rng.uniform(18,70))
        c=rng.uniform(.002,.016)*np.array([1.,1.1,1.6])
        cv2.rectangle(a,(u,v),(u+bw,h),c.tolist(),-1)
        for j in range(v+8,h-2,12):
            for i in range(u+3,min(u+bw-3,w-1),8):
                if rng.random()>.27:continue
                cv2.rectangle(a,(i,j),(i+3,j+4),[.105,.057,.03],-1)
    for j in range(8):
        cv2.line(a,(0,156+j*3),(w,18+j*3),(.13,.08,.065),1)
    for u,v,c,p in [(.08,.62,[1,.42,.14],.82),(.90,.75,[.2,.55,1],.68),
                    (.43,.38,[1,.32,.1],.70),(.75,.34,[.18,.78,1],.88),
                    (.57,.61,[1,.86,.53],1.48),(.22,.72,[1,.1,.4],.74)]:
        spot=np.exp(-((x-u*w)**2+(y-v*h)**2)/(2*1.22**2))
        a+=spot[...,None]*np.asarray(c)*p*18.
    text=np.zeros((h,w),'uint8')
    cv2.putText(text,'35 mm',(w//3,h*4//5),cv2.FONT_HERSHEY_SIMPLEX,1.7,255,3)
    a[text>0]=[.42,.26,.13]
    return a.astype('f')


def forward(a,N,q,focus,eq=None):
    # Partition emitters at their own image coordinates. Use normalized
    # splats at 35 independent field points and a 65,536-ray pupil.
    h,w=a.shape[:2]
    tbl,info=table(focus,N)
    pitch=np.hypot(36,24)/np.hypot(w,h)
    if eq:pitch*=info['f']/eq
    yy,xx=np.indices((h,w),dtype='f')
    y=np.zeros_like(a)
    for v in np.linspace(0,h-1,5):
        for u in np.linspace(0,w-1,7):
            weight=np.clip(1-abs((xx-u)*6/(w-1)),0,1)*np.clip(1-abs((yy-v)*4/(h-1)),0,1)
            dx,dy=u-.5*(w-1),v-.5*(h-1)
            field=2*np.hypot(dx,dy)/np.hypot(w,h)
            z=rays(bundle(tbl,field,65536),q,pitch,np.arctan2(dy,dx))
            half=int(np.ceil(max(abs(z[0]).max(),abs(z[1]).max())))+1
            kernels=psfs(z,half)
            for c,k in enumerate(kernels):y[...,c]+=blur((a[...,c]*weight).astype('f'),k)
    return y.clip(0,1),info['f']


def evaluation(root):
    h,w=672,896
    linear=background(h,w)
    rows=[]
    for tag,q in [('back',.12),('front',2.47)]:
        target,_=forward(linear,2.,q,FOCUS)
        for N in [4.,2.8]:
            src,focal=forward(linear,N,q,FOCUS)
            layers=np.zeros((2,h,w,5),'f')
            layers[1,:,:,:3]=src
            layers[1,:,:,3]=q
            layers[1,:,:,4]=1.
            scene=Scene(layers,q+.1,(.5,.5),focal)
            s=Settings(source_focus=FOCUS,focus=FOCUS,focal=focal,equiv=focal,fnumber=N,
                       source_lens=DEFAULT_LENS,aperture=2.,confidence=.93)
            bank=Transport(s,(w,h))
            assert bank.src_tab is not None
            for given in [N,N*1.13,N*.87]:
                print(tag,N,given,flush=True)
                params=replace(s,fnumber=given,confidence=.93 if given==N else .52)
                pred,stats=render(src,scene,params)
                naive=forward(src,2.,q,FOCUS)[0] if given==N else naive
                def mse(v):return float(np.mean((v[32:-32,32:-32]-target[32:-32,32:-32])**2))
                row=dict(side=tag,source=N,indicated=given,input=mse(src),stack=mse(naive),
                         output=mse(pred),**asdict(stats))
                rows.append(row)
                (root/'primes.json').write_text(json.dumps(rows,indent=2))
                print([round(10*np.log10(row[k]/row['output']),3) for k in ('input','stack')],stats.emitters,flush=True)
                d=root/f'prime-{tag}-{N}'
                d.mkdir(exist_ok=True)
                def write(k,img):cv2.imwrite(str(d/(k+'.png')),encode(img)[:,:,::-1])
                if given==N:
                    for k,v in [('input',src),('stack',naive),('result',pred),('truth',target)]:write(k,v)
                else:write('under' if given<N else 'over',pred)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    cv2.setNumThreads(3)
    evaluation(p.parse_args().output)
