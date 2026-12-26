"""Finite-aperture projection of the complete SHARP ellipsoids on CUDA."""
import ctypes as ct
from pathlib import Path
import numpy as np

from .cuda_edges import compile_kernels, _check


def disc(count, slope, focus, offset=0.):
    """Parallel sensor planes with the principal-point shift at focus."""
    i=np.arange(count)
    angle=i*np.pi*(3-np.sqrt(5))
    xy=slope*np.sqrt(i/count)[:,None]*np.stack((np.cos(angle),np.sin(angle)),1)
    rays=np.column_stack((-xy,xy*focus+offset,np.ones(count))).astype('f')
    return np.broadcast_to(rays[:,None,None,:],(count,2,2,5)).copy()


class Rasterizer:
    def __init__(self,cloud,wh,split=0.):
        import torch
        from .accelerate import _tensor
        if cloud.ndim!=2 or cloud.shape[1]!=13 or len(cloud)==0:
            raise ValueError('expected nonempty spatial Gaussian cloud')
        if not np.isfinite(cloud).all() or np.any(np.diff(cloud[:,2])>0):
            raise ValueError('expected finite front-to-back Gaussians')
        self.points=_tensor(cloud)
        self.relative=torch.zeros_like(self.points[:,:4],memory_format=torch.contiguous_format)
        self.relative[:,0]=self.points[:,2]
        self.relative[:,1]=1.
        self.w,self.h=map(int,wh)
        if min(self.w,self.h)<2 or self.w*self.h>=2**30 or len(cloud)>=2**31//13:
            raise ValueError('unsupported spatial frame dimensions')
        self.cols,self.rows=((n+7)//8 for n in (self.w,self.h))
        self.n=len(cloud)
        self.bounds=torch.empty((self.n,4),dtype=torch.int32,device='cuda')
        self.counts=torch.empty_like(self.bounds[:,0],memory_format=torch.contiguous_format)
        self.ellipses=torch.empty((self.n,8),device='cuda',dtype=torch.float32)
        self.spans=torch.empty((self.rows*self.cols,2),device='cuda',dtype=torch.int32)
        self.split=float(split)
        self.depth_slope=0.
        self.receivers=(None,None)
        self.blocked=torch.zeros((self.h,self.w,2),device='cuda',dtype=torch.float32) if split>0 else None
        # Each aligned surface contains premultiplied RGBA and four moments.
        self.output=torch.empty((2 if split>0 else 1,self.h,self.w,8),device='cuda',dtype=torch.float32)
        source=Path(__file__).with_name('splat.cu').read_bytes()
        self.driver,self.functions=compile_kernels(torch.cuda.current_device(),source,
                                                   ('project','tiles','ranges','splat','integrate'))

    def launch(self,name,grid,*values):
        import torch
        def arg(x):
            if x is None:return ct.c_void_p()
            if type(x) is int:return ct.c_int(x)
            if type(x) is float:return ct.c_float(x)
            return ct.c_void_p(x.data_ptr())
        args=[arg(x) for x in values]
        params=(ct.c_void_p*len(args))(*(ct.addressof(x) for x in args))
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        gx,gy,threads=grid if isinstance(grid,tuple) else ((grid+127)//128,1,128)
        _check(self.driver.cuLaunchKernel(self.functions[name],gx,gy,1,threads,1,1,0,stream,params,None))

    def view(self,grid,filter_variance=0.,limit=1.e6):
        """The returned tensor is valid until the next call on this rasterizer."""
        import torch
        side=len(grid)
        if (side<2 or grid.shape!=(side,side,5) or not grid.is_contiguous()
                or grid.dtype!=torch.float32 or grid.device!=self.points.device):
            raise ValueError('invalid optical ray grid')
        self.launch('project',self.n,self.points,grid,self.relative,self.ellipses,self.bounds,self.counts,
                    self.n,self.w,self.h,side,float(filter_variance),float(limit))
        ends=torch.cumsum(self.counts,0,dtype=torch.int64)
        size=int(ends[-1])
        if not size:
            if self.blocked is not None:self.blocked.zero_()
            return self.output.zero_()
        if size>=2**31:raise OverflowError('too many Gaussian/tile intersections')
        keys=torch.empty(size,device='cuda',dtype=torch.int32)
        ids=torch.empty_like(keys)
        self.launch('tiles',self.n,self.bounds,ends.int(),keys,ids,self.n,self.cols)
        # Pupil translations are parallel to the sensor. Depth order cannot
        # change, but the candidate list in each tile changes for every ray.
        sorted_keys,order=torch.sort(keys,stable=True)
        self.launch('ranges',size,sorted_keys,self.spans.zero_(),size)
        self.launch('splat',(self.cols,self.rows,64),self.points,self.ellipses,ids,order,
                    self.spans,self.output,self.w,self.h,self.split,*self.receivers,self.depth_slope,self.blocked)
        return self.output


def circular(cloud,wh,slope,focus,count=512,offset=0.,progress=None):
    """Linear, black-background reference with the original SHARP colours."""
    import torch
    from .accelerate import _tensor
    if type(count) is not int or count<1:raise ValueError('圆瞳采样数必须是正整数。')
    with torch.inference_mode():
        raster=Rasterizer(cloud,wh)
        total=torch.zeros((wh[1],wh[0],3),device='cuda',dtype=torch.float32)
        for i,grid in enumerate(_tensor(disc(count,slope,focus,offset))):
            if progress and i%8==0:progress(f'ML-Bokeh · 圆瞳积分 {i+1} / {count}')
            total.add_(raster.view(grid)[0,...,:3])
        return (total/count).cpu().numpy()


def reference(scene,wh,s,stats,progress,display_matrix):
    """ML-Bokeh convention, including its half-pixel principal-point offset."""
    focal_px=s.equiv*np.hypot(*wh)/np.hypot(36.,24.)
    radius=stats.ml_radius_mm
    if not np.isfinite(radius) or radius<=0:
        raise ValueError('圆瞳半径必须是正数。')
    cloud=scene.cloud
    if stats.scale!=1.:
        cloud=scene.scaled_cloud(stats.scale)
    image=circular(cloud,wh,radius*.001*focal_px,s.focus,s.ml_samples,-.5,progress)
    if display_matrix is not None:
        image=(image@np.linalg.inv(display_matrix).T).clip(min=0).astype('f')
    stats.measured_n=s.equiv/(2.*radius)
    stats.backend='CUDA · ML-Bokeh 圆瞳'
    stats.pupil_views=s.ml_samples
    return image


def _transfer(raster,rays,bank,offsets):
    """Use the full pupil after inversion and limit unresolved refocus.

    For a disk with radius R, twice the trace of its covariance is R².
    Evaluate that trace as a quadratic in q from the actual green rays.
    Where the observation cannot be inverted, contraction stays constant
    across each Gaussian, including its opacity and projected axes.
    """
    import torch
    from .accelerate import _tensor
    xy=raster.points[:,:2].mul(2.).sub_(1.)[None,None]

    def at_centers(field, *, ray_grid):
        # Optical grid endpoints sit at the sensor edges. Measured depth
        # values instead sit half a pixel inside the sensor.
        return torch.nn.functional.grid_sample(field[None],xy,padding_mode='border',align_corners=ray_grid)[0,:,0]

    q=raster.relative[:,0]
    if offsets is not None:
        # Corrections describe the imaged surface, not the geometry hidden
        # behind it. Preserve the original ray order and Gaussian covariance.
        for front,(before,after) in enumerate(offsets):
            if before is after:continue
            base,delta=at_centers(_tensor(np.stack((before,after/bank.stats.scale-before))),ray_grid=False)
            delta*=((raster.points[:,2]>=raster.split)==(front==0))
            slope=abs(bank.pair(1.)[1]-bank.pair(0.)[1])*bank.stats.scale
            q.add_(delta/(1.+((q-base)*slope).square())).clamp_min_(0.)
    a,b,weight=rays.split([2,2,1],dim=-1)
    ma=(a*weight).sum(0)
    mb=(b*weight).sum(0)
    a,b=a-ma,b-mb
    def moment(x,y):return 2.*(weight*x*y).sum((0,3))
    terms=torch.stack([moment(a,a),2*moment(a,b),moment(b,b),*ma.unbind(-1),*mb.unbind(-1)])
    aa,ab,bb,ax,ay,bx,by=at_centers(terms,ray_grid=True)
    radius2=((aa*q+ab)*q+bb).clamp_min_(0.)
    r0=bank.pair(0.)[0]
    old=(q*bank.stats.scale*(bank.pair(1.)[0]-r0)+r0).abs()
    # The per-axis variance of one sensor cell is 1/12. Below that
    # sampling floor the source radius is not a resolvable measurement.
    shrink=(1.-old.square()/(radius2+1./3.)).clamp_min_(0.).sqrt_()
    # Measured radiance has already been inverted where the aperture
    # expands. Use the actual target ray for both geometry and radiance.
    dst0=bank.pair(0.)[1]
    dst=(q*bank.stats.scale*(bank.pair(1.)[1]-dst0)+dst0).abs()
    shrink.masked_fill_((dst>old)&(old>.28),1.)
    raster.relative[:,1]=shrink
    raster.relative[:,2]=(1.-shrink)*(ax*q+bx)
    raster.relative[:,3]=(1.-shrink)*(ay*q+by)
    bank.stats.inverse_limited+=int((shrink==0.).any())


def _resolve(integral,near,far,channel):
    """Condition the dense exposure on the observed pupil transmission.

    For one background surface, E[T*B]/E[B] is the fraction of light
    surviving occlusion. It can modulate a high sample count, source-PSF
    corrected exposure without blurring its highlights a second time.
    Competing depths can scatter one bright plane over a dark occluder.
    Condition its dense flux on the transmission up to the emitting depth.
    When the light itself spans depths, retain ordered Gaussian radiance.
    """
    import torch
    target_near,depth_near,_,near_emitter=near
    target_far,depth_far,_,far_emitter=far
    (front,front_loss,trans,visible,visible_loss,opened,mismatch,support,error,coverage,
     near_seen,near_open,far_seen,far_open,near_square,far_square)=integral.unbind(-1)

    def condition(light,loss,target,emitter,seen,unobstructed,square):
        # In a depth mixture a single radiant plane can still be identifiable.
        # Integrate transmission up to that plane, including occluders inside
        # its own group. Its dense flux already includes source coverage.
        # Fraction of a pupil occupied by the light, from its effective
        # sample size. Constant radiance retains the normalized area estimate.
        extent=unobstructed.square()/square.clamp_min(1.e-20)
        gain=torch.where(square>0,emitter[...,1]*(1.-extent.clamp(0,1)),0.)
        fraction=(seen/unobstructed.clamp_min(1.e-20)).clamp(0,1)
        flux=target[...,channel]*emitter[...,2]*fraction
        return torch.lerp(light,flux,gain),torch.lerp(loss,flux*target[...,3],gain)

    # A fully covered plane receives exactly its recovered PSF. In a depth
    # mixture retain the directly ordered radiance of the projected splats.
    confidence=coverage/(coverage+error).clamp_min(1.e-8)
    confidence.masked_fill_(depth_near<0,0.)
    conditioned=target_near[...,channel]*coverage
    front=torch.lerp(front,conditioned,confidence)
    front_loss=torch.lerp(front_loss,conditioned*target_near[...,3],confidence)
    ratio=torch.where(opened>0,visible/opened.clamp_min(1.e-20),trans).clamp(0,1)
    trust=1./(1.+mismatch/support.clamp_min(1.e-6))
    trust.masked_fill_(depth_far<0,0.)
    transmitted=target_far[...,channel]*ratio
    background=torch.lerp(visible,transmitted,trust)
    lost=torch.lerp(visible_loss,transmitted*target_far[...,3],trust)
    front,front_loss=condition(front,front_loss,target_near,near_emitter,near_seen,near_open,near_square)
    background,lost=condition(background,lost,target_far,far_emitter,far_seen,far_open,far_square)
    return front+background,front_loss+lost


def integrate(scene,bank,fore,back,alpha,near_depth,far_depth,progress,clipping,display_matrix,offsets):
    import torch
    from .accelerate import _tensor,exposure
    from .render import _planes
    from .pupil_grid import grids
    w,h=bank.wh
    if (scene.split<=0 or not np.isfinite(scene.split) or any(p.shape!=(h,w) for p in (alpha,near_depth,far_depth))
            or any(rgb.shape!=(h,w,3) for rgb in (fore,back))):
        raise ValueError('invalid spatial scene or plate dimensions')
    near_loss=clipping.near if clipping else None
    rear_loss=clipping.rear if clipping else None
    progress('近景 · 反演拍摄光瞳')
    near=exposure(fore,near_depth,bank,progress,_planes(near_depth,alpha,bank),near_loss,alpha)
    progress('远景 · 反演拍摄光瞳')
    far=exposure(back,far_depth,bank,progress,_planes(far_depth,1-alpha,bank),rear_loss)
    count,side=(32,11) if bank.preview else (192,21)
    progress('追踪三维光瞳 · 计算视场光线')
    rays=_tensor(grids(bank,count,side))
    if rays.ndim!=5 or rays.shape[:2]!=(3,count) or rays.shape[2]!=rays.shape[3] or rays.shape[4]!=5:
        raise ValueError('invalid pupil dimensions')
    cloud,split=scene.cloud,scene.split
    if bank.stats.near_slope!=1.:
        from .evidence import map_near
        cloud=cloud.copy()
        focus=bank.s.source_focus
        slope=bank.stats.near_slope
        closer=cloud[:,2]>focus
        cloud[:,2]=map_near(cloud[:,2],focus,slope)
        cloud[closer,10:12]*=slope
        cloud[closer,12]*=slope*slope
        split=map_near(split,focus,slope)
    raster=Rasterizer(cloud,bank.wh,split)
    if display_matrix is not None:
        # SHARP predicts linear display primaries. A hidden point has no
        # sensor observation: invert the same matrix used for prediction.
        transform=_tensor(np.linalg.inv(display_matrix))
        color=raster.points[:,3:6]
        color.copy_((color@transform.T).clamp_min_(0))
    # Global distance registration is a change of units in the affine ray,
    # keeping the sorted cloud and all six of its moments immutable.
    rays[...,:2]*=bank.stats.scale
    slope=float(abs(bank.pair(1.)[1]-bank.pair(0.)[1])*bank.stats.scale)
    # Preserve the actual transmittance. Broadening each ellipse by the
    # sensor footprint here would increase opacity at every intersection.
    reference=raster.view(torch.zeros_like(rays[0,0])).clone()
    raster.receivers=(near[3],far[3])
    raster.depth_slope=slope
    _transfer(raster,rays[1],bank,offsets)
    channels=[]
    lost=torch.zeros((h,w),device='cuda')
    for channel in range(3):
        integral=torch.zeros((h,w,16),device='cuda')
        for i,grid in enumerate(rays[channel]):
            if i%8==0:progress(f'三维高斯光瞳积分 · {channel*count+i+1} / {3*count}')
            sample=raster.view(grid,limit=bank.limit)
            raster.launch('integrate',w*h,sample,reference,grid,near[2],far[2],
                          near[1],far[1],far[0],*raster.receivers,raster.blocked,integral,
                          raster.w,raster.h,len(grid),channel,slope)
        light,marked=_resolve(integral,near,far,channel)
        channels.append(light)
        lost+=marked
        del integral
    out=torch.stack(channels,-1).cpu().numpy()
    if not np.isfinite(out).all():raise ArithmeticError('non-finite spatial light')
    if clipping:
        from .clipping import light_fraction
        fraction=light_fraction(out,lost.cpu().numpy())
        clipping.cells=np.rint(255*fraction).astype('u1')
        clipping.near=clipping.rear=None
    bank.stats.pupil_views=count
    bank.stats.backend='CUDA · 三维高斯'
    return out
