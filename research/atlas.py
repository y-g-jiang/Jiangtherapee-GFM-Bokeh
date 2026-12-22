"""Lossless figures and a local comparison viewer for the optics experiments."""
import cv2
import json
import numpy as np
from pathlib import Path
import argparse


def grid(d):
    # Each row gets ONE linear radiance multiplier. The row maximum is never
    # normalized independently per method. Input has its own exposure only for
    # the tiny source view, as labeled in the viewer.
    paths=[('apo4-apo2',.36,'dot'),('apo2.8-apo2',.86,'ring'),
           ('apo5.6-apo4',.36,'double'),('phone-apo2',.86,'led')]
    im=[]
    for lens,t,name in paths:
        a=np.load(d/f'{lens}-{t:.2f}-{name}-family.npz')
        def show(k):
            scale=.78/np.percentile(a['truth'],99.85)
            v=a[k][56:169,56:169]*scale
            if k=='input':v=v/np.maximum(v.max(),1)*.9
            return np.rint(np.clip(v,0.,1.)*255).astype('uint8')
        im.append(np.hstack([show(k) for k in ('input','shrink','fit','direct','bridge','truth')]))
    cv2.imwrite(str(d/'table.png'),np.vstack(im))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    grid(args.output/'b2b')
