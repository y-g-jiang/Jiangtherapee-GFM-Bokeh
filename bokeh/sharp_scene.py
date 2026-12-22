"""Optional Apple SHARP provider. Keep native NDC ellipsoids, avoid SVD and PLY quantization."""
import sys
from functools import lru_cache
from pathlib import Path
import time
import numpy as np
from .config import HOME, WEIGHTS

@lru_cache(maxsize=1)
def model():
    if not WEIGHTS.is_file():
        raise FileNotFoundError("缺少 SHARP 权重。请先运行安装程序。")
    import torch
    if (HOME / "ml-sharp" / "src" / "sharp").is_dir():
        sys.path.insert(0, str(HOME / "ml-sharp" / "src"))
    from sharp.models import create_predictor, PredictorParams
    torch.set_num_threads(min(8,torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
    # State loading is strict and replaces every trained tensor.
    # Avoid initializing the two ViT-L encoders twice with random weights.
    from unittest.mock import patch
    from timm.models.vision_transformer import VisionTransformer
    with patch.object(VisionTransformer,"init_weights",lambda *args,**kwargs:None):
        net = create_predictor(PredictorParams())
    net.load_state_dict(state, strict=True, assign=True)
    del state
    net.eval().requires_grad_(False)
    if device == "cuda":
        net.to(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    return net, device

def predict(srgb, focal35, progress=lambda _:None):
    import torch
    from torch.nn.functional import interpolate
    progress("正在载入 SHARP")
    net, device = model()
    h,w = srgb.shape[:2]
    scale = np.hypot(w,h) * float(focal35) / np.hypot(36.,24.) / w
    progress("正在预测三维高斯 · " + device.upper())
    with torch.inference_mode():
        x = torch.as_tensor(np.ascontiguousarray(srgb), device=device).float()
        x = interpolate(x.permute(2,0,1)[None]/255, size=(1536,1536),mode="bilinear",align_corners=True)
        f = torch.tensor([scale],dtype=torch.float32,device=device)
        g = net(x, f)
        from sharp.utils.linalg import rotation_matrices_from_quaternions
        v = g.mean_vectors[0]
        z = v[:,2].clamp(min=.01)
        uv = v[:,:2]/z[:,None]
        R = rotation_matrices_from_quaternions(g.quaternions[0])
        # Project covariance via J=(I | -uv)/z, stored in normalized frame coordinates.
        JRS = (R[:,:2,:]-uv[:,:,None]*R[:,2:,:])*g.singular_values[0,:,None,:]/(2*z[:,None,None])
        cov = JRS @ JRS.transpose(1,2)
        p = torch.cat(((uv+1)/2,1/z[:,None],g.colors[0],
                       g.opacities[0].reshape(-1,1),cov[:,0,:],cov[:,1,1:]),dim=1)
        p = p.float().cpu().numpy()
    good = np.isfinite(p).all(axis=1) & (p[:,6]>1/255) & (p[:,2]>0)
    p = p[good]
    if not len(p):raise ValueError("SHARP 没有返回可见结构")
    return np.ascontiguousarray(p[np.argsort(-p[:,2],kind="stable")])

if __name__=="__main__":
    import cv2
    t=time.monotonic()
    img=cv2.imdecode(np.fromfile(sys.argv[1],np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
    table=predict(img,float(sys.argv[2]),lambda s:print(s,flush=True))
    print(table.shape, np.median(table,0),time.monotonic()-t)
    np.save(sys.argv[3], table)
