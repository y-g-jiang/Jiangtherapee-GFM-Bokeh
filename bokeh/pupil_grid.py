"""Coherent pupil samples for parallel, field-dependent Gaussian projection.

Each grid entry represents one ray, parameterized by its displacement a*q+b
in pixels and a quadrature weight. A sample index follows the same pupil
azimuth across the entire frame, including across the optical axis.
"""
import numpy as np


def _finite(bank,field,radial,tangent):
    from scipy.ndimage import map_coordinates
    tab=bank.tab
    _,H,J,K,_=tab.shape
    polar=np.stack([np.broadcast_to(field,radial.shape)*(H-1),
                    np.arctan2(abs(tangent),radial)*((J-1)/np.pi),
                    np.hypot(radial,tangent)*(K-1)])
    p=np.empty((3,*radial.shape,5),'f')
    for c in range(3):
        for j in range(5):
            map_coordinates(tab[c,...,j],polar,output=p[c,...,j],order=1,mode='nearest')
    p[...,1:4:2]*=np.where(tangent>=0,1.,-1.)[...,None]
    p[...,:4]*=bank.s.strength/bank.pitch
    return p


def _generic(bank,field,radial,tangent):
    from scipy.spatial import cKDTree
    fields=bank.lens['fields']
    sample=np.stack([-tangent,radial],-1)
    out=np.zeros((3,*radial.shape,5),'f')
    # Interpolate in actual stop coordinates. The surviving list of ray IDs
    # shortens off axis, so equal array indices would not represent one view.
    z0=bank.pair(0.)[1]*2*bank.lens['n']
    slope=bank.pair(1.)[1]*2*bank.lens['n']-z0
    nodes=np.array([item['t'] for item in fields])
    for index,item in enumerate(fields):
        basis=np.interp(field,nodes,np.eye(len(nodes))[index])
        active=basis>0
        if not active.any():continue
        stops=item['stops']
        # A heavily vignetted field can have exactly three valid rays.
        dist,idx=cKDTree(stops).query(sample[:,active],k=min(4,len(stops)))
        # Locally affine fit with a constant extrapolation of the residual
        # aberration outside the sampled pupil. Integrate only passing rays.
        weights=1./np.maximum(1.e-8,dist**2)
        weights/=weights.sum(-1,keepdims=True)
        radius=np.sqrt(np.pi/len(fields[0]['cloud']))
        passing=np.clip(1.5-dist[...,0]/radius,0.,1.)
        rays=item['cloud']
        coeff=np.linalg.lstsq(stops,rays,rcond=None)[0]
        values=sample[:,active]@coeff+np.sum((rays[idx]-stops[idx]@coeff)*weights[...,None],axis=-2)
        scale=basis[active]
        # Lens Bench axes: +Y radial and +X clockwise tangential.
        for c,k in enumerate((4,0,6)):
            channel=out[c]
            channel[:,active,0]+=values[...,3]*(slope*scale)
            channel[:,active,1]-=values[...,2]*(slope*scale)
            channel[:,active,2]+=(values[...,k+1]/bank.pitch+values[...,3]*z0)*scale
            channel[:,active,3]-=(values[...,k]/bank.pitch+values[...,2]*z0)*scale
        out[:,:,active,4]+=passing*scale
    return out


def grids(bank,count,side):
    """Return [wavelength, sample, y, x, (ax, ay, bx, by, weight)]."""
    w,h=bank.wh
    y,x=np.mgrid[0:side,0:side]/(side-1)-.5
    angle=np.arctan2(y*h,x*w)
    field=np.minimum(1.,2*np.hypot(x*w,y*h)/bank.diag)
    i=np.arange(count)[:,None,None]
    theta=i*(np.pi*(3.-np.sqrt(5.)))-angle
    radius=np.sqrt((i+.5)/count)
    trace=_finite if bank.tab is not None else _generic
    p=trace(bank,field,radius*np.cos(theta),radius*np.sin(theta))
    c,s=np.cos(angle),np.sin(angle)
    for j in (0,2):
        r,t=p[...,j],p[...,j+1]
        p[...,j],p[...,j+1]=c*r-s*t,s*r+c*t
    total=p[...,4].sum(1,keepdims=True)
    if not np.isfinite(p).all() or total.min()<=0:raise ValueError('invalid pupil samples')
    p[...,4]/=total
    return p
