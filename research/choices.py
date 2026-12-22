"""Compute counterfactual *optical* choices for the small confidence network.
Only use training scenes. The target is passed to the error function alone.
"""
from pathlib import Path
import cv2,hashlib,json,time,argparse
import numpy as np
from bokeh.scene import Scene,resize
from bokeh.optics import Settings
from bokeh.render import render
from bokeh.evidence import register
from bokeh.plates import ramp
from bokeh.files import encode
from .archive import load
from .decision import features,gate,SHAPE


def run(base,root,name):
    assert name.startswith('train-')
    p=root/name
    dest=p/'choices.npz'
    if dest.exists():return
    start=time.perf_counter()
    rgb,truth,z,anchor=load(base,name)
    x=rgb.clip(0,1)
    record=json.loads((p/'scene.json').read_text())
    assert hashlib.sha256(encode(x).tobytes()).hexdigest()==record['sha']
    scene=Scene(np.load(p/'layers.npy',mmap_mode='r'),record['split'],anchor,35.047619)
    s=Settings(equiv=35.047619,fnumber=1.67,source_focus=1/z,focus=1/z,register=True)
    g=resize(truth.clip(0,1),(896,672))
    df={}
    def correction(image,alpha,zn,zb,bank):
        if not df:
            df['features']=features(image,alpha,zn,zb,bank)
            df['zn'],df['zb']=zn,zb
        return gate(image,alpha,df['zn'],df['zb'],bank,float(choice))
    # Reuse the *same* registered depth on all diagrams and freeze each
    # sign. Source and target are re-traced together for each candidate.
    losses=[]
    for choice in (1.,.68,.38,.10):
        if choice<1.:
            from dataclasses import replace
            s=replace(s,register=False)
        pred,st=render(x,scene,s,896,correction=correction)
        sq=np.mean((pred-g)**2,axis=-1)
        losses.append(cv2.resize(sq,SHAPE[::-1],interpolation=cv2.INTER_AREA))
    np.savez_compressed(dest,features=df['features'],losses=np.stack(losses),choices=[1.,.68,.38,.10])
    print(name,np.round(np.mean(losses,axis=(1,2))*1.e4,3),round(time.perf_counter()-start,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('keys',nargs='+')
    a=p.parse_args()
    cv2.setNumThreads(3)
    for k in a.keys:run(a.base,a.output,k)
