"""Out-of-sample stress tests with no real photograph or fitted emitter mask.

Run python -m research.raw_lights. The reference is created from continuous
finite objects, independent phone pupils and the target lens. The estimator
sees just the clipped camera measurements, no target or light parameters.
"""
import numpy as np
from scipy.signal import fftconvolve
from bokeh.highlights import lift, camera_range
from bokeh.lights import inverse
from bokeh.matching import phone
from bokeh.optics import Settings
from bokeh.transport import Transport
from bokeh.fast import fast_fit


def convolution(x, psfs):
    return np.stack([fftconvolve(c,p,mode='same') for c,p in zip(x.transpose(2,0,1),psfs)],2)


def scene(rng, name, r, side=151):
    """All coordinates and powers used here are withheld from the estimator."""
    y,x = np.indices((side,side),dtype='f') - side//2
    image = np.full((side,side,3), [.01,.02,.009], 'f')
    if name == 'texture':
        image += rng.uniform(0,.3,(side,side,1)) * [.5,1,.6]
        image += ((np.sin(.35*x+.12*y)+1.)*.1)[...,None] * [.35,.42,1.]
    elif name == 'edge':
        image += (x > .16*y)[...,None] * [.3,.56,.22]
    else:
        count = {'single':1, 'crowded':rng.integers(2,8), 'censored':3,
                 'extended':rng.integers(1,4)}[name]
        for _ in range(count):
            a,b = rng.normal(0,r,size=2)
            size = r*rng.uniform(.55,1.2) if name=='extended' else rng.uniform(.65,2.2)
            t = rng.uniform(0, np.pi)
            u = ((x-a)*np.cos(t)+(y-b)*np.sin(t))/size
            v = (-(x-a)*np.sin(t)+(y-b)*np.cos(t))/(size*rng.uniform(.6,1.4))
            profile = np.exp(-.5*(abs(u)**rng.uniform(1.5,4)+abs(v)**rng.uniform(1.5,4)))
            power = (rng.uniform(1.5,6) if name=='censored' else
                     np.exp(rng.uniform(np.log(.07),np.log(.92))))
            colour = rng.uniform(.25,1.,3)
            image += profile[...,None]/profile.sum()*(colour/colour.max())*power*(np.pi*r*r)
    return image


def run(seed=190271, repeats=12):
    rng = np.random.default_rng(seed)
    s = Settings(equiv=28.,focal=9.,fnumber=1.75,source_focus=1.45,focus=1.45,confidence=.75)
    bank = Transport(s,(2560,1920))
    print('scene n matched-error recovered-error inverse-error worse-vs-matched')
    for group in ('single','crowded','extended','censored','texture','edge'):
        rows = []
        for _ in range(repeats):
            q = rng.uniform(.04,.53)
            f,a = rng.uniform(.02,.95),rng.uniform(-np.pi,np.pi)
            r,_ = bank.pair(q)
            x = scene(rng,group,r)
            actual = phone(r*rng.uniform(.83,1.19),bank.pupil_cut(f),a,23089,
                           stretch=rng.uniform(.94,1.06),tilt=rng.normal(0,.08))
            y = convolution(x,[actual]*3)
            dev = np.sqrt(y.clip(0)*rng.uniform(.00001,.0003)+rng.uniform(.0002,.003)**2)
            y = np.clip(y + rng.standard_normal(y.shape)*dev,0,1).astype('f')
            goal,initial = bank.target(q,f,a)
            truth = camera_range(convolution(x,goal))
            # Preserve the historical TV-fit control independently of the
            # current foreground coverage kernel.
            matched = np.stack([fast_fit(p,t,h)[0] for p,t,h in
                                zip(bank.source(q,f,a),goal,initial)])
            restored = lift(y)
            latent = inverse(restored,bank.source(q,f,a)[:1].mean(1),20)
            results = (convolution(y,matched),convolution(restored,matched),convolution(latent,goal))
            # Central, common valid field. No ROIs selected from the result.
            region = np.s_[44:-44,44:-44]
            errors = [abs(camera_range(z)[region]-truth[region]).mean() for z in results]
            rows.append(errors)
        rows = np.array(rows)
        print(group,len(rows),*rows.mean(0).round(7),np.sum(rows[:,2]>rows[:,0]))


if __name__ == '__main__':
    run()
