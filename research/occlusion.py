"""Reference patch simulator does not use the covariance or the kernel code."""
import argparse
from pathlib import Path
import json
import cv2
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter
from .benchmark import PITCH,FOCUS
from bokeh.apo import table,bundle
from bokeh.visibility import mobile_pair,optical_pair,coupled,blur,marginal
from bokeh.matching import solve


@njit(cache=True,nogil=True)
def _reference(f,a,b,p):
    h,w=a.shape
    out=np.empty_like(a)
    for i in range(h):
        for j in range(w):
            value=0.
            for k in range(len(p)):
                # Independent per-ray alpha over, then integrate the result.
                px,py,qx,qy,weight=p[k]
                u=j-px
                v=i-py
                ix=int(np.floor(u))
                iy=int(np.floor(v))
                u-=ix
                v-=iy
                near=0.
                opacity=0.
                for s in range(2):
                    for t in range(2):
                        y=min(h-1,max(iy+s,0))
                        x=min(w-1,max(ix+t,0))
                        m=(v if s else 1.-v)*(u if t else 1.-u)
                        near+=m*f[y,x]
                        opacity+=m*a[y,x]
                u=j-qx
                v=i-qy
                ix=int(np.floor(u))
                iy=int(np.floor(v))
                u-=ix
                v-=iy
                far=0.
                for s in range(2):
                    for t in range(2):
                        y=min(h-1,max(iy+s,0))
                        x=min(w-1,max(ix+t,0))
                        far+=(v if s else 1.-v)*(u if t else 1.-u)*b[y,x]
                value+=weight*(near+(1.-opacity)*far)
            out[i,j]=value
    return out


def plates(which):
    y,x=np.indices((96,128),dtype=float)
    x-=64
    y-=48
    s=x+1.1*np.sin(y*.27)+.008*y*y
    a=np.clip(.5-s,0,1)
    color=.17+.06*np.sin(x*.23)+.04*np.cos(y*.37)
    if which in ('fuzz','rim','negative','backlight'):
        rng=np.random.default_rng(35)
        for j in range(46):
            y0=rng.uniform(-40,40)
            length=rng.uniform(3,12)
            segment=(x+.008*y0**2)/length
            yc=y0+segment*rng.normal(0,3)+2*segment**2
            coverage=np.exp(-.5*((yc-y)/.44)**2)*np.clip((1-segment)*3,0,1)
            hair=(1.-a)*coverage*.82
            color=np.where(a+hair>0,(color*a+hair*.79)/np.maximum(a+hair,1.e-6),color)
            a+=hair
    b=.055+.015*np.cos(y*.17)+.009*np.sin(x*.11)
    if which=='negative':
        b+=.83*(x<-8)
    elif which=='rim':
        b+=9.*np.exp(-((x-13)**2+(y+9)**2)/56.)
    elif which=='backlight':
        b+=1.8*((x+4*np.sin(y/10))>2)
    elif which=='flat':b[:]=.66
    else:b+=np.clip((x-3)*.2,0.,1.)*.9
    return tuple(v.astype('f') for v in (a*color,a,b))


def match(S,T,steps=100):
    r=max((len(S)-1)//2,(len(T)-1)//2)
    t=np.pad(T,r-len(T)//2)
    return solve(S[None],t,t,steps=steps)[0]


def run(out):
    theta=.28
    qf=1.318
    qb=.045
    r=lambda q:8.71**2*(FOCUS-q)/(2000*1.67*.0032*(1-.00871*FOCUS))
    ss=mobile_pair(r(qf),r(qb),theta,.01,1536)
    tab,_=table(FOCUS,2.)
    tt=optical_pair(bundle(tab,.132,1536),qf,qb,PITCH,theta)
    src=mobile_pair(r(qf),r(qb),theta,.01,192)
    dst=optical_pair(bundle(tab,.132,192),qf,qb,PITCH,theta)
    ks,kb=match(marginal(ss),marginal(tt)),match(marginal(ss,False),marginal(tt,False))
    data=[]
    for scene in ['flat','edge','fuzz','rim','backlight','negative']:
        f,a,b=plates(scene)
        y=_reference(f,a,b,ss)
        goal=_reference(f,a,b,tt)
        bs=blur(b,marginal(ss,False))
        err=lambda z:float(np.sqrt(np.mean((goal[24:72,53:74]-z[24:72,53:74])**2)))
        panels={}
        for method,A,B,proxy in [
                ('known_geometry',a,bs,b),('blurred_proxy',a,bs,None),
                ('soft_geometry',gaussian_filter(a,.92),bs,None),
                ('shifted',np.roll(a,1,axis=1),bs,None)]:
            paths=coupled(y,A,B,ks,kb,src,dst,proxy)
            row=dict(case=scene,method=method,rmse=list(map(err,paths)))
            data.append(row)
            panels[method]=np.stack(paths)
            if method in ('blurred_proxy','known_geometry'):print(scene,method,np.round(row['rmse'],5))
        np.savez_compressed(out/f'edge-{scene}.npz',y=y,a=a,goal=goal,**panels)
        (out/'occlusion.json').write_text(json.dumps(data,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.output)
