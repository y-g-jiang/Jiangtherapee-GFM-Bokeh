"""Local replay of independent scene simulations. No scene assets are redistributed."""
from pathlib import Path
import json
import time
import hashlib
import argparse
import numpy as np
import cv2
from bokeh.files import encode
from bokeh.scene import Scene,build
from bokeh.render import render,Settings
from bokeh.sharp_scene import predict


LAYER_VERSION='spatial-visibility-3'


def load(base,key):
    if key.startswith(('fresh','test-','train-','validation-')):
        d=base/('holdout' if key.startswith('fresh') else 'paired')/key
        meta=json.loads((d/('record.json' if key.startswith('fresh') else 'pair.json')).read_text())
        if 'focus_m' in meta:z=meta['focus_m']
        else:z=next(s['focus_m'] for s in json.loads((base/'plan.json').read_text()) if s['name']==key)
        def linear(name):
            file=d/(name+'.png')
            if hashlib.sha256(file.read_bytes()).hexdigest()!=meta['files'][file.name]:
                raise ValueError(key)
            c=cv2.imread(str(file),-1)[:,:,::-1].astype('f')/65535.
            return np.where(c<.04045,c/12.92,((c+.055)/1.055)**2.4)
        return linear('in'),linear('gt'),z,(.5,.5)
    import OpenEXR
    d=base/'virtual35'/'people'
    meta=json.loads((d/(key+'.json')).read_text())
    def plate(kind):
        path=d/(key+'-'+kind+'.exr')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['shots'][kind]['sha']:
            raise ValueError('simulation digest mismatch '+key)
        raw=OpenEXR.File(str(path)).channels()['RGB'].pixels.astype('f')
        if raw.shape[0]==2144:raw=raw[64:-64,64:-64]
        return np.maximum(raw,0)
    z=meta['row']['focus']
    x,y=meta['row']['center']
    return plate('phone'),plate('target'),z,(x/2688,y/2016)


def run(base,key,out,only,limit=0,align=False,tag="",register=False):
    start=time.perf_counter()
    a,b,z,anchor=load(base,key)
    # These are paired linear renders from the same scene. Clip only at
    # the simulated capture boundary; keep the unclipped oracle for analysis.
    display=encode(a)
    path=out/key
    path.mkdir(exist_ok=True)
    cache=path/'layers.npy'
    cloud=path/'ellipsoids.npy'
    digest=hashlib.sha256(display.tobytes()).hexdigest()
    state=path/'scene.json'
    def write(name,x):
        cv2.imwrite(str(path/(name+'.png')),encode(x)[:,:,::-1])
    m=json.loads(state.read_text()) if state.exists() else {}
    if not cache.exists() or not cloud.exists() or m.get('sha')!=digest or m.get('layers')!=LAYER_VERSION:
        scene=build(predict(display,35.047619,print,spatial=True),display,35.047619,anchor=anchor)
        np.save(cache,scene.layers)
        np.save(cloud,scene.cloud)
        state.write_text(json.dumps(dict(sha=digest,layers=LAYER_VERSION,split=scene.split,
                                         z=z,focus_est=scene.focus,anchor=anchor)))
        write('input',a)
        write('truth',b)
    else:
        scene=Scene(np.load(cache,mmap_mode='r'),m['split'],anchor,35.047619,np.load(cloud,mmap_mode='c'))
    print(key,'loaded',round(time.perf_counter()-start,2),'z',z,'est',1/scene.focus,flush=True)
    if only:return
    s=Settings(equiv=35.047619,fnumber=1.67,source_focus=1/z,focus=1/z,register=register)
    estimate=scene.focus
    if align:
        # Register inverse depths with the user-indicated point, not an
        # arbitrary GT depth map. On panels the center is only a proxy.
        factor=1/(z*estimate)
        scene.scale_depth(factor)
    a,b=np.clip(a,0,1),np.clip(b,0,1)
    c,st=render(a,scene,s,limit)
    if c.shape!=a.shape:
        a,b=[cv2.resize(im,c.shape[1::-1],interpolation=cv2.INTER_AREA) for im in (a,b)]
    name='preview' if limit else 'result'
    if align:name+='-anchor'
    if tag:name=tag
    write(name,c)
    err=lambda x: float(np.mean((np.clip(x,0,1)-np.clip(b,0,1))**2))
    row=dict(name=key,seconds=time.perf_counter()-start,nominal=z,estimated=1/estimate,
             backend=st.backend,pupil_views=st.pupil_views,
             scale=st.scale,votes=st.votes,agreement=st.agreement,guarded=st.guarded,bridged=st.bridged,
             measured=st.measured_n,emitters=st.emitters,mse_input=err(a),mse_result=err(c))
    print(row,flush=True)
    (path/(name+'.json')).write_text(json.dumps(row,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--only-scenes',action='store_true')
    p.add_argument('--register',action='store_true')
    p.add_argument('--tag',default='')
    p.add_argument('--align',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('keys',nargs='+')
    args=p.parse_args()
    cv2.setNumThreads(4)
    for k in args.keys:run(args.base,k,args.output,args.only_scenes,args.limit,args.align,args.tag,args.register)
