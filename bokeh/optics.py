"""Prescription-backed pupil samples and conservative, finite-family PSF matching."""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import subprocess
import cv2
import numpy as np
from .config import LENSES, NODE, ROOT, NO_WINDOW, DEFAULT_LENS

@lru_cache(1)
def catalog():
    s = (LENSES / 'data/index.js').read_text('utf8')
    return {v['id']:v for v in json.loads(s.split('index:',1)[1].split(',inline:',1)[0])}

@lru_cache(16)
def prescription(key):
    if key not in catalog(): raise KeyError(key)
    return json.loads((LENSES/'data/lenses'/(key+'.json')).read_text('utf8'))

@lru_cache(6)
def trace(key=DEFAULT_LENS,n=0.,samples=1536,config=0):
    d=prescription(key)
    if not 0<=config<max(1,len(d.get('cfgs',[]))): raise ValueError('镜头结构编号无效')
    cmd=[NODE,ROOT/'tools/trace.cjs',LENSES,key,str(n),str(samples),str(config)]
    r=subprocess.run(cmd,capture_output=True,timeout=120,creationflags=NO_WINDOW)
    if r.returncode: raise RuntimeError(r.stderr.decode('utf8',errors='replace')[:460])
    obj=json.loads(r.stdout)
    for field in obj['fields']:
        field['cloud']=np.asarray(field['cloud'],np.float32)
        field['stops']=np.asarray(field['stops'],np.float32)
    return obj

@dataclass(frozen=True)
class Settings:
    lens: str=DEFAULT_LENS
    aperture: float=0.        # zero selects measured maximum aperture
    config: int=0
    focal: float=8.71         # physical input focal length, mm
    equiv: float=35.          # 35mm equivalent of the actual crop
    fnumber: float=1.7        # source f-number
    source_focus: float=1.    # captured plane in inverse m
    focus: float=1.           # desired plane
    confidence: float=.55     # from approximate to measured
    vignette: float=.27       # fractional off-axis pupil cut
    source_lens: str=''       # optional actual source prescription
    strength: float=1.
    local: bool=True
    register: bool=False    # use only with an independent capture distance
    spatial: bool=True      # integrate the full SHARP cloud where available
    ml_radius_mm: float | None=None  # 0 matches the selected lens's defocus slope
    ml_samples: int=512

    def source_uncertainty(self):
        return .025+.25*(1.-self.confidence)

def sensor_pitch(diagonal_px,f,equiv):
    return f*math.hypot(36,24)/(equiv*diagonal_px)

def shift(f,qf,q):
    return f*f*(qf-q)/(1000*max(.10,1-f*.001*qf))

def radii(s,profile,q,diag):
    src=shift(s.focal,s.source_focus,q)/(2*s.fnumber*sensor_pitch(diag,s.focal,s.equiv))
    dst=shift(profile['f'],s.focus,q)*s.strength*diag/(2*profile['n']*math.hypot(36,24))
    return src,dst

# All probabilities are cell masses. Work on the same pixel lattice for every PSF.
def normalize(x):
    a=np.maximum(x,0)
    return a/max(float(a.sum()),1e-15)

def raster(x,y,half,sigma=.45):
    side=2*half+1
    u=np.clip(x+half,0,side-1.00001)
    v=np.clip(y+half,0,side-1.00001)
    i=u.astype(np.int32); j=v.astype(np.int32)
    p=j*side+i
    u=u-i; v=v-j
    z=np.zeros(side**2)
    for k,w in [(0,(1-u)*(1-v)),(1,u*(1-v)),(side,(1-u)*v),(side+1,u*v)]:
        z+=np.bincount(p+k,w,minlength=z.size)
    z=z.reshape(side,side).astype('f')
    if sigma: z=cv2.GaussianBlur(z,(0,0),sigma,borderType=cv2.BORDER_CONSTANT)
    return normalize(z)

def delta(half):
    x=np.zeros((2*half+1,)*2,'f')
    x[half,half]=1
    return x

def pupil(profile,field,r,scale,half):
    """Return normalized PSFs for RGB, in a frame with y pointing radially out."""
    fields=profile['fields']
    k=min(len(fields)-1,max(1,int(np.searchsorted([a['t'] for a in fields],field))))
    a,b=fields[k-1:k+1]
    t=min(1.,max(0.,(field-a['t'])/(b['t']-a['t'])))
    out=0.
    for f,w in [(a,1-t),(b,t)]:
        if w<1e-5:continue
        c=f['cloud']
        # Do not displace the optical axis when switching prescriptions.
        off=c[:,2:4]*float(r*2*profile['n'])
        sig=min(.75,.17+abs(r)*.04)
        colors=[]
        for j in ([4,0,6] if c.shape[1]>=8 else [0,0,0]):
            pos=c[:,j:j+2]*scale+off
            colors.append(raster(*pos.T,half,sig))
        out=out+np.stack(colors)*w
    return out
