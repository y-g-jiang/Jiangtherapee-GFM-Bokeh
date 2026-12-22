"""Cross-validate the spatial distribution of light in the observed pupil.
The fit describes the image. It is not a calibration of the phone's prescription.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from .fitlight import fit,score,holdout,background
from .benchmark import R
from bokeh.emitter import stamps,grid


def apodized(r,cut,t,params,half=18):
    """Smooth effective pupil. A tilt plus bounded second and third harmonics.
    Pixel integration by a fixed midpoint rule. Axis ratio is area preserving.
    """
    params=np.pad(np.asarray(params),(0,10-len(params)))
    scale,ell,skew,c1,s1,c2,s2,g,c3,s3=params
    # Continuous pupil coordinates evaluated on a fixed supersampled grid.
    n=3
    k=2*half+1
    ii=(np.arange(k*n)+.5)/n-k/2
    y,x=ii[:,None],ii[None,:]
    u=(x*np.sin(t)-y*np.cos(t))/(r*(1+scale))
    v=-(x*np.cos(t)+y*np.sin(t))/(r*(1+scale))
    u,v=u*np.exp(ell)+skew*v,v*np.exp(-ell)
    rho=u*u+v*v
    pupil=np.sqrt(u*u+(np.abs(v)+cut)**2)
    mass=np.clip((1-pupil)*(r*n)+.5,0.,1.)
    profile=c1*u+s1*v+c2*(u*u-v*v)+s2*2*u*v+g*rho+c3*u*(3*rho-2)+s3*v*(3*rho-2)
    p=(mass*np.exp(np.clip(profile,-3,3))).reshape(k,n,k,n).sum((1,3))
    p=gaussian_filter(p,.52)
    return p/p.sum()


def fit_pupil(y,mask,noise,theta,r=R,cut=.035,fold=0,mode=8,span=3,rad=6):
    coords=grid(rad,2)
    n=len(coords)
    train,val=holdout(y.shape,mask,fold)
    bg=background(len(y),span)
    sd=np.sqrt(np.maximum(.006,y)*noise[0]+noise[1])
    p=np.zeros(mode)
    cap=np.array([.16,.13,.19,.62,.62,.48,.48,.50,.28,.28])[:mode]
    # Variable projection: every optical iterate re-solves nonnegative emitter
    # and nuisance background. Holdout data never enters the minimization.
    def simulate(params):
        k=apodized(r,cut,theta,params)
        M=np.c_[stamps(k,len(y),coords),bg]
        x,pred,e=fit(M,y,mask,noise,train)
        return x,pred,e
    def cost(params):
        x,pred,e=simulate(params)
        z=np.where(y>=1,np.minimum(1,pred),pred)-y
        return np.r_[z[train]/sd[train],params/cap*1.5]
    if mode:
        p=least_squares(cost,p,bounds=(-cap,cap),max_nfev=18,ftol=1.e-5).x
    x,pred,e=simulate(p)
    return dict(parameters=p,train=score(e,train),test=score(e,val),
                energy=x[:n].sum(),bg=bg@x[n:],prediction=pred,error=e,x=x[:n])


def sweep(y,mask,noise,theta):
    for mode in (1,3,5,8,10):
        f=fit_pupil(y,mask,noise,theta,mode=mode)
        print(mode,np.round([f['train'],f['test'],f['energy']],2),np.round(f['parameters'],3))
