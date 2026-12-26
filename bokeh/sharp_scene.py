"""Optional Apple SHARP provider. Keep native NDC ellipsoids, avoid SVD and PLY quantization."""
import sys
import os
import io
import threading
import time
import numpy as np
from .config import HOME, WEIGHTS, SHARP_SHA


_model = None
_lock = threading.Lock()


def _stream(path, dest, report):
    """Read monotonically instead of faulting the checkpoint in tensor order."""
    n = path.stat().st_size
    if not n:
        raise ValueError("SHARP 权重为空，请重新安装模型。")
    start = last = time.monotonic()
    done = 0
    report(f"顺序读取 SHARP · 0 / {n/(1<<20):.0f} MiB")
    with path.open("rb", buffering=0) as src:
        while done < n:
            data = src.read(min(n-done, 8 << 20))
            if not data:
                raise EOFError("SHARP 权重读取不完整，请检查存储设备。")
            dest.write(data)
            done += len(data)
            now = time.monotonic()
            if now - last >= .4 or done == n:
                report(f"顺序读取 SHARP · {done/(1<<20):.0f} / {n/(1<<20):.0f} MiB"
                       f" · {done/max(.001, now-start)/(1<<20):.0f} MiB/s")
                last = now
    dest.seek(0)


def _signature():
    stat=WEIGHTS.stat()
    return (str(WEIGHTS.resolve()),stat.st_size,stat.st_mtime_ns,SHARP_SHA)


def _state(torch, report):
    compact=HOME/'cache'/'sharp-compact-v1.pt'
    if (compact.is_file() and os.getenv('BOKEH_COMPACT','1')!='0'
            and torch.cuda.is_available()):
        try:
            with io.BytesIO() as buf:
                _stream(compact,buf,report)
                obj=torch.load(buf,map_location='cpu',weights_only=True)
            if obj['source']==_signature():
                report("SHARP 紧凑权重已读取")
                return obj['state']
            del obj
        except Exception as e:
            print('SHARP compact cache:',e,flush=True)
        report("改用 SHARP 原始权重")
    return _original_state(torch,report)


def _original_state(torch,report):
    # Allow for both checkpoint bytes and uncompressed tensor storage. On
    # low-memory Windows hosts avoid an additional 2.6 GiB in the pagefile.
    if sys.platform == "win32":
        import ctypes
        mem = (ctypes.c_uint64 * 8)()
        mem[0] = ctypes.sizeof(mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            if mem[2] < 2*WEIGHTS.stat().st_size + (2 << 30):
                report("可用内存较少，正在分段载入 SHARP")
                return torch.load(WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
    with io.BytesIO() as buf:
        _stream(WEIGHTS, buf, report)
        report("正在解包 SHARP 张量")
        return torch.load(buf, map_location="cpu", weights_only=True)


def model(progress=lambda _: None):
    global _model
    with _lock:
        if _model is None:
            start = time.monotonic()
            def report(message):
                print(f"[SHARP {time.monotonic()-start:.1f}s] {message}", flush=True)
                progress(message)
            _model = _load(report)
            report("SHARP 已就绪 · " + _model[1].upper())
        return _model


def release():
    """Drop the resident SHARP model before the separate FullE GPU process."""
    global _model
    with _lock:
        if _model is None:return
        _model=None
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()


def _load(report):
    if not WEIGHTS.is_file():
        raise FileNotFoundError("缺少 SHARP 权重。请先运行安装程序。")
    report("正在初始化 SHARP 运行环境")
    import torch
    if (HOME / "ml-sharp" / "src" / "sharp").is_dir():
        sys.path.insert(0, str(HOME / "ml-sharp" / "src"))
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch
    torch.set_num_threads(min(8,torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The sequential read is independent of importing timm and constructing
    # the predictor. Never allow inference until every parameter is present.
    with ThreadPoolExecutor(1) as reader:
        pending=reader.submit(_state,torch,report)
        from sharp.models import create_predictor, PredictorParams
        from timm.models.vision_transformer import VisionTransformer
        report("正在建立 SHARP 网络")
        with patch.object(VisionTransformer,"init_weights",lambda *args,**kwargs:None):
            net=create_predictor(PredictorParams())
        state=pending.result()
    del pending
    try:
        net.load_state_dict(state,strict=True,assign=True)
    except (KeyError,RuntimeError,TypeError):
        if not any(t.dtype==torch.float16 for t in state.values()):raise
        report("紧凑权重不匹配，重新读取原始 SHARP")
        state=_original_state(torch,report)
        net.load_state_dict(state,strict=True,assign=True)
    del state
    net.eval().requires_grad_(False)
    if device == "cuda":
        report("正在将 SHARP 载入显存")
        net.to(device=device,dtype=torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = True
    return net, device

def project(g, frame=(.5,.5), *, spatial=True):
    """Express a 3D Gaussian in (image fraction u,v, inverse metres q).

    frame = (fx/width, fy/height) for metric camera coordinates, or (.5,.5)
    for SHARP's NDC. The full Jacobian is invertible at positive depth.
    The last three entries are cov(u,q), cov(v,q), var(q). They are needed
    even when the centre of the ellipsoid lies exactly on the focal plane.
    """
    import torch
    from sharp.utils.linalg import rotation_matrices_from_quaternions
    v = g.mean_vectors[0]
    z = v[:,2].clamp(min=.01)
    uv = v[:,:2]/z[:,None]
    R = rotation_matrices_from_quaternions(g.quaternions[0])
    focal = v.new_tensor(frame)
    axes = R*g.singular_values[0,:,None,:]/z[:,None,None]
    tangent = (axes[:,:2,:]-uv[:,:,None]*axes[:,2:,:])*focal[:,None]
    if spatial:
        tangent = torch.cat((tangent,-axes[:,2:,:]/z[:,None,None]),dim=1)
    cov = tangent @ tangent.transpose(1,2)
    columns = [uv*focal+.5,1/z[:,None],g.colors[0],g.opacities[0].reshape(-1,1),
               cov[:,0,:2],cov[:,1,1:2]]
    if spatial:columns.append(cov[:,:,2])
    p = torch.cat(columns,dim=1).float().cpu().numpy()
    good = np.isfinite(p).all(axis=1) & (p[:,6]>1/255) & (p[:,2]>0)
    if spatial:good &= v[:,2].detach().cpu().numpy()>.01
    p = p[good]
    if not len(p):raise ValueError("SHARP 没有返回可见结构")
    return np.ascontiguousarray(p[np.argsort(-p[:,2],kind="stable")])


def predict(srgb, focal35, progress=lambda _:None, *, spatial=False):
    import torch
    from torch.nn.functional import interpolate
    net, device = model(progress)
    h,w = srgb.shape[:2]
    scale = np.hypot(w,h) * float(focal35) / np.hypot(36.,24.) / w
    progress("正在预测三维高斯 · " + device.upper())
    with torch.inference_mode():
        x = torch.as_tensor(np.ascontiguousarray(srgb), device=device).float()
        x = interpolate(x.permute(2,0,1)[None]/255, size=(1536,1536),mode="bilinear",align_corners=True)
        f = torch.tensor([scale],dtype=torch.float32,device=device)
        return project(net(x, f),spatial=spatial)

if __name__=="__main__":
    import cv2
    t=time.monotonic()
    img=cv2.imdecode(np.fromfile(sys.argv[1],np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
    table=predict(img,float(sys.argv[2]),lambda s:print(s,flush=True))
    print(table.shape, np.median(table,0),time.monotonic()-t)
    np.save(sys.argv[3], table)
