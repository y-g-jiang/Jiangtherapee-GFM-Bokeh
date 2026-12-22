"""Split Apple SHARP into bounded-memory ONNX graphs. Run locally only."""
from pathlib import Path
import os,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bokeh.sharp_scene import model
from bokeh.config import HOME
import torch
from torch import nn
import numpy as np
import json
from unittest.mock import patch
out=HOME/'mobile'/'graphs'
out.mkdir(parents=True,exist_ok=True)

def save(name,net,*args,input_names=None):
    net.eval()
    with torch.no_grad():
        result=net(*args)
        path=out/(name+'.onnx')
        r=list(result) if isinstance(result,tuple) else [result]
        keys=input_names or ['x'+str(i) for i in range(len(args))]
        output_names=['y'+str(i) for i in range(len(r))]
        torch.onnx.export(net,args,str(path),opset_version=17,do_constant_folding=True,
                        input_names=keys,output_names=output_names,dynamo=False)
        print(name,tuple(int(x.numel()) for x in r),path.stat().st_size,flush=True)
        return result

class Tokens(nn.Module):
    def __init__(self,e):
        super().__init__()
        self.e=e
    def forward(self,x):
        return self.e.norm_pre(self.e.patch_drop(self.e._pos_embed(self.e.patch_embed(x))))

class Tail(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
    def forward(self,rgb,focal,tokens,a,b,image):
        e=self.net.monodepth_model.monodepth_predictor.encoder
        ids=e.patch_intermediate_features_ids
        def pf(x):
            return e.patch_encoder.reshape_feature(e.patch_encoder.norm(tokens)),{ids[0]:a,ids[1]:b}
        def im(x):
            return e.image_encoder.reshape_feature(e.image_encoder.norm(image)),{}
        if rgb.shape[-1] in (768,512):
            def fast(x):
                f=e.patch_encoder.reshape_feature
                patches=f(e.patch_encoder.norm(tokens))
                img=e.image_encoder.reshape_feature(e.image_encoder.norm(image))
                # Four non-overlapping 384 crops, one overview, and a pooled
                # version of the same overview at the lowest pyramid level.
                def join(y):
                    t=y[:4].reshape(2,2,1024,24,24)
                    return t.permute(2,0,3,1,4).reshape(1,1024,48,48)
                def half(y):return torch.nn.functional.avg_pool2d(y,2)
                def resize(t):
                    if rgb.shape[-1]==768:return t
                    return torch.nn.functional.interpolate(t,size=(t.shape[-1]*2//3,)*2,mode='bilinear',align_corners=False)
                low=e.upsample2(resize(half(patches[-1:])))
                global_image=e.upsample_lowres(resize(half(img)))
                return [e.upsample_latent0(resize(join(f(a)))),e.upsample_latent1(resize(join(f(b)))),
                    e.upsample0(resize(join(patches))),e.upsample1(resize(patches[-1:])),
                    e.fuse_lowres(torch.cat((low,global_image),dim=1))]
            with patch.object(e,'forward',fast):
                g=self.net(rgb,focal)
            return g.mean_vectors,g.singular_values,g.quaternions,g.opacities,g.colors
        with patch.object(e.patch_encoder,'forward',pf),patch.object(e.image_encoder,'forward',im):
            g=self.net(rgb,focal)
        return g.mean_vectors,g.singular_values,g.quaternions,g.opacities,g.colors

def export():
    net,dev=model()
    e=net.monodepth_model.monodepth_predictor.encoder
    print('encoders',e.patch_intermediate_features_ids,e.use_patch_overlap,dev,flush=True)
    x=torch.zeros(1,3,384,384,device=dev)
    sd=net.monodepth_model.monodepth_predictor.normalizer
    print(sd,sd.state_dict())
    from sharp.models.encoders.spn_encoder import split
    img=torch.rand(1,3,1536,1536,device=dev)
    rgb=sd(img)
    xs=[split(rgb,overlap_ratio=.25,patch_size=384),
        split(torch.nn.functional.interpolate(rgb,scale_factor=.5,mode='bilinear',align_corners=False),overlap_ratio=.5,patch_size=384),
        torch.nn.functional.interpolate(rgb,scale_factor=.25,mode='bilinear',align_corners=False)]
    assert e.use_patch_overlap and [z.shape[0] for z in xs]==[25,9,1]
    if 'fast' in sys.argv or 'quick' in sys.argv:
        img=torch.nn.functional.interpolate(img,scale_factor=.5,mode='bilinear',align_corners=False)
        if 'quick' in sys.argv:img=torch.nn.functional.interpolate(img,size=(512,512),mode='bilinear',align_corners=False)
        v=torch.zeros(5,577,1024,device=dev)
        args=img,torch.tensor([.8],device=dev),v,v.clone(),v.clone(),v[:1].clone()
        with torch.no_grad():save('quick' if 'quick' in sys.argv else 'fast',Tail(net),*args)
        return
    if 'tail' in sys.argv:
        print('tail',flush=True)
        with torch.no_grad():
            def run(e,x):
                y=Tokens(e)(x)
                maps=[]
                for i,block in enumerate(e.blocks):
                    y=block(y)
                    if e.intermediate_features_ids and i in e.intermediate_features_ids:maps.append(y)
                return y,maps
            p,mm=run(e.patch_encoder,torch.cat(xs))
            i,_=run(e.image_encoder,xs[-1])
            args=img,torch.tensor([.8],device=dev),p,*mm[:2],i
            result=save('tail',Tail(net),*args)
            g=net(*args[:2])
            print('tail delta',[(a-b).abs().max().item() for a,b in zip(result,(g.mean_vectors,g.singular_values,g.quaternions,g.opacities,g.colors))])
        return
    data={'encoders':[],'normalization':[sd(torch.full_like(x,v))[0,:,0,0].tolist() for v in (0.,1.)]}
    for prefix,enc in [('patch',e.patch_encoder),('image',e.image_encoder)]:
        tok=save(prefix+'0',Tokens(enc),x)
        print('token shape',tok.shape)
        cuts=[0]+sorted(set([k+1 for k in ((enc.intermediate_features_ids or [])[:2] if prefix=='patch' else [])]+list(range(4,len(enc.blocks)+1,4))))
        names=[]
        for start,end in zip(cuts,cuts[1:]):
            name=prefix+str(end)
            tok=save(name,enc.blocks[start:end],tok)
            names.append(name)
        data['encoders'].append([prefix,cuts,names,enc.intermediate_features_ids])
    (out/'layout.json').write_text(json.dumps(data))

if __name__=='__main__':export()
