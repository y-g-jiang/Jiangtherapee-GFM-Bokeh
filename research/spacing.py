"""Separate on-grid, crop, quadrature and inter-grid errors for signed kernels."""
import argparse,json
import numpy as np
from pathlib import Path
from .textures import charts,THETA,R,psfs,center,design,lens,relative_kernel,Fourier,spatial,fast_fit
from bokeh.moments import statistics


def report(out):
    rows=[]
    n=315
    signals=charts(n)
    crop=np.s_[115:-115,115:-115]
    for field,angle in [(.36,THETA),(.86,-.75)]:
        bundle,t=lens(2.,field,angle)
        G=Fourier(center(lens(2.,field,angle,count=65536)[1],n))
        T=Fourier(center(t,n))
        for f in [0.,4.]:
            fam=(design(R,.25*field**2,angle,.12,.075,32768) if f==0 else
                np.stack([lens(f*a,field,angle,count=16384)[1] for a in [.96,1,1.04]]))
            ps=fam[0 if f==0 else 1]
            r=np.sqrt(2*np.trace(statistics(ps)[1]))
            h=fast_fit(fam,t,psfs(bundle,50,r)[1])[0]
            large=relative_kernel(fam,t,center(h,n),.001,.13,method='pairs')
            small=relative_kernel(fam,t,center(h,129),.001,.13,method='pairs')
            H=Fourier(large.baseline)
            V=Fourier(large.kernel)
            S=Fourier(center(small.kernel,n))
            for j,p in enumerate([ps,fam.mean(0)]):
                P=Fourier(center(p,n))
                for name,scene in signals.items():
                    X=Fourier(scene)
                    Y=X*P
                    base=spatial(H*Y-T*X)
                    goal=spatial(V*Y-T*X)
                    lower=float(np.sum(abs(X)**2*large.lower)/(n*n))
                    decrease=float(np.sum(base**2-goal**2))
                    if decrease+1.e-8<lower:raise ArithmeticError((j,name,lower,decrease))
                    def ratio(s,b):return float(np.sum(s*s)/np.sum(b*b))
                    actual=spatial(Y*S-G*X)
                    control=spatial(Y*H-G*X)
                    rows.append(dict(illum=field,f=f,j=j,name=name,lower=lower,decrease=decrease,
                        periodic=ratio(goal,base),crop=ratio(goal[crop],base[crop]),
                        interpolated=ratio(spatial(Y*S-T*X),base),
                        final_crop=ratio(actual[crop],control[crop])))
            print(f,field,len(rows),flush=True)
    (out/'spacing.json').write_text(json.dumps(rows,indent=1))
    for k in ['periodic','crop','interpolated','final_crop']:
        s=np.array([v[k] for v in rows])
        print(k,len(s),int((s>1+1.e-8).sum()),round(float(s.max()),6),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    report(p.parse_args().output)
