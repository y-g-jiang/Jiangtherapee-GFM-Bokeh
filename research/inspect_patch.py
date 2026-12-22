"""Local diagnostic for a linearized green channel and cached geometry.

The patch must lie in one layer, with bounded radiance. Do not interpret a
zero lower bound as a measurement of focus. No reference photo is required.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from bokeh.optics import Settings
from bokeh.transport import Transport
from bokeh.matching import phone, center
from bokeh.witness import exclude


def inspect(v, layers, x, y, bank, eps=.004, half=20, layer=0, cap=1.):
    if layers.ndim != 4 or layers.shape[0] != 2 or layers.shape[-1] != 5:
        raise ValueError('Expected 2 x H x W x 5 projected layers')
    h,w = v.shape
    if half < 1 or x < half or y < half or x+half>w or y+half>h:
        raise ValueError('Patch outside photo')
    roi = np.s_[y-half:y+half,x-half:x+half]
    sheet = layers[layer]
    a = cv2.resize(sheet[...,4],(w,h))[roi]
    q = cv2.resize(sheet[...,3],(w,h))[roi]/np.maximum(a,.001)
    z = q[a>.7]
    if not len(z):
        raise ValueError('No reliable samples on this layer')
    f,theta = bank.coords(x,y)
    r = float(abs(bank.pair(np.median(z))[0]))
    window = v[roi].astype('d')
    records = []
    for scale in (1.,1.6,2.):
        group = [phone(r*scale*k,c,theta) for k in (.85,1.,1.15)
                 for c in (0.,bank.s.vignette*f**2+.04)]
        extent = max(map(len,group))
        b = exclude(window,[center(p,extent) for p in group],eps,cap=cap,steps=96)
        records.append(dict(scale=scale, lower=b.tolist(), minimum=float(b.min()),
                            excluded=bool(b.min()>eps)))
    return dict(center=[x,y],half=half,nominal_radius_px=r,valid=len(z),
                eps=eps,cap=cap,layer=layer,checks=records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('photo', type=Path, help='sRGB PNG before target rendering')
    p.add_argument('layers', type=Path, help='layers.npy from research.archive')
    p.add_argument('--xy',type=int,nargs=2,required=True)
    p.add_argument('--focus-m',type=float,required=True)
    p.add_argument('--equiv',type=float,required=True)
    p.add_argument('--focal',type=float,required=True)
    p.add_argument('--aperture',type=float,required=True)
    p.add_argument('--cut',type=float,default=.27)
    p.add_argument('--eps',type=float,default=.004)
    p.add_argument('--cap',type=float,default=1.)
    p.add_argument('--half',type=int,default=20)
    p.add_argument('--layer',type=int,default=0,choices=[0,1])
    args=p.parse_args()
    if min(args.focus_m,args.equiv,args.focal,args.aperture)<=0 or not 0<=args.cut<=.85:
        p.error('Invalid capture parameters')
    im=cv2.imdecode(np.fromfile(args.photo,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim!=3 or im.dtype not in (np.uint8,np.uint16):
        p.error('Expected 8 or 16 bit sRGB')
    g=im[:,:,1].astype('f')/float(np.iinfo(im.dtype).max)
    v=np.where(g<.04045,g/12.92,((g+.055)/1.055)**2.4)
    s=Settings(equiv=args.equiv,focal=args.focal,fnumber=args.aperture,
               source_focus=1./args.focus_m,focus=1./args.focus_m,vignette=args.cut)
    scene=np.load(args.layers,mmap_mode='r')
    print(json.dumps(inspect(v,scene,*args.xy,Transport(s,v.shape[::-1]),
                             args.eps,args.half,args.layer,args.cap),indent=2))


if __name__=='__main__':
    main()
