"""Bilinear shared-pupil covariance. Use the NVRTC shipped with CUDA PyTorch.

No toolkit or host compiler required. One thread integrates both pupils for
one pixel of the swept silhouette, using the same local ray table as the CPU.
"""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import numpy as np

_SOURCE = br"""
struct Pixel { int i; float u, v; };
__device__ inline Pixel coords(int x, int y, float dx, float dy, int w, int h) {
    // Form the fractional part before adding the potentially large coordinate.
    int ax = __float2int_rd(-dx), ay = __float2int_rd(-dy);
    int i = x+ax, j = y+ay;
    float u = i<0 ? 0.f : (i>=w-1 ? 1.f : -dx-ax);
    float v = j<0 ? 0.f : (j>=h-1 ? 1.f : -dy-ay);
    return {min(max(i,0),w-2) + w*min(max(j,0),h-2),u,v};
}
template<int S> __device__ inline float readp(const float *a, Pixel k, int w) {
    a += k.i*S;
    float upper = a[0]*(1-k.u)+a[S]*k.u;
    a += w*S;
    float lower = a[0]*(1-k.u)+a[S]*k.u;
    return upper*(1-k.v)+lower*k.v;
}
extern "C" __global__ void joint(const float *alpha, const float *bg,
    const int *pixels, const int *offset, const float *pairs,
    float *As, float *src, float *dst, int count, int w, int h, int tile) {
    int t = blockIdx.x*blockDim.x + threadIdx.x;
    if(t>=count) return;
    int p=pixels[t], x=p%w, y=p/w;
    offset += 3*((y/tile)*((w+tile-1)/tile)+x/tile);
    for(int k=0; k<2; ++k) {
        float A=0, B[3]={0,0,0}, AB[3]={0,0,0};
        for(int j=offset[k]; j<offset[k+1]; ++j) {
            const float *q = pairs+j*5;
            float a = readp<1>(alpha,coords(x,y,q[0],q[1],w,h),w);
            Pixel pt=coords(x,y,q[2],q[3],w,h);
            A+=a*q[4];
            #pragma unroll
            for(int c=0;c<3;++c) {
                float f=readp<3>(bg+c,pt,w)*q[4];
                B[c]+=f;
                AB[c]+=a*f;
            }
        }
        if(k==0) As[p]=fminf(fmaxf(A,0.f),1.f);
        for(int c=0;c<3;++c) (k ? dst : src)[3*p+c]=AB[c]-A*B[c];
    }
}
"""


def _check(result):
    if result:raise RuntimeError('CUDA kernel error '+str(result))


@lru_cache(4)
def compile_kernels(device,source,names):
    import torch
    major,minor=torch.cuda.get_device_capability(device)
    if os.name=='nt':
        libs=Path(torch.__file__).parent/'lib'
        rtc=ct.WinDLL(str(next(libs.glob('nvrtc64_*.dll'))))
        driver=ct.WinDLL('nvcuda.dll')
    else:
        libs=Path(torch.__file__).parents[1]/'nvidia'/'cuda_nvrtc'/'lib'
        rtc=ct.CDLL(str(next(libs.glob('libnvrtc.so*'),'libnvrtc.so')))
        driver=ct.CDLL('libcuda.so.1')
    prog=ct.c_void_p()
    _check(rtc.nvrtcCreateProgram(ct.byref(prog),source,b'bokeh.cu',0,None,None))
    try:
        arch=f'--gpu-architecture=compute_{major}{minor}'.encode()
        opts=(ct.c_char_p*2)(arch,b'--std=c++14')
        size=ct.c_size_t()
        if rtc.nvrtcCompileProgram(prog,len(opts),opts):
            _check(rtc.nvrtcGetProgramLogSize(prog,ct.byref(size)))
            msg=ct.create_string_buffer(size.value)
            _check(rtc.nvrtcGetProgramLog(prog,msg))
            raise RuntimeError(msg.value.decode())
        _check(rtc.nvrtcGetPTXSize(prog,ct.byref(size)))
        code=ct.create_string_buffer(size.value)
        _check(rtc.nvrtcGetPTX(prog,code))
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(prog))
    module=ct.c_void_p()
    _check(driver.cuModuleLoadData(ct.byref(module),code))
    functions={}
    for name in names:
        fun=ct.c_void_p()
        _check(driver.cuModuleGetFunction(ct.byref(fun),module,name.encode()))
        functions[name]=fun
    return driver,functions


def integrate(alpha,bg,band,tile,blocks):
    import torch
    from .accelerate import _tensor
    h,w=alpha.shape
    pixels=np.flatnonzero(band).astype(np.int32)
    if not len(pixels):return alpha.copy(),np.zeros_like(bg),np.zeros_like(bg)
    offset=np.zeros(((h+tile-1)//tile,(w+tile-1)//tile,3),np.int32)
    pairs=[]
    pos=0
    for by,bx,y,x,s,t in blocks:
        offset[by,bx]=pos,pos+len(s),pos+len(s)+len(t)
        pairs.extend((s,t))
        pos+=len(s)+len(t)
    a,b=_tensor(alpha),_tensor(bg)
    As,src,dst=a.clone(),torch.zeros_like(b),torch.zeros_like(b)
    tensors=[a,b,torch.as_tensor(pixels,device='cuda'),torch.as_tensor(offset,device='cuda'),
             _tensor(np.concatenate(pairs)),As,src,dst]
    args=[ct.c_void_p(t.data_ptr()) for t in tensors]+[ct.c_int(v) for v in (len(pixels),w,h,tile)]
    params=(ct.c_void_p*len(args))(*(ct.addressof(x) for x in args))
    driver,functions=compile_kernels(torch.cuda.current_device(),_SOURCE,('joint',))
    fun=functions['joint']
    stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
    _check(driver.cuLaunchKernel(fun,(len(pixels)+127)//128,1,1,128,1,1,0,stream,params,None))
    return As.cpu().numpy(),src.cpu().numpy(),dst.cpu().numpy()
