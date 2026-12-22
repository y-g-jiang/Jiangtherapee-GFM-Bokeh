"""Learn a bounded decision on signed defocus. No access to candidate images
or GT at inference. Labels are errors obtained by re-integrating the pupil.
"""
from pathlib import Path
import argparse,json,time,hashlib
import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
import cv2
from bokeh.files import encode
from bokeh.scene import Scene,resize
from bokeh.render import render
from bokeh.optics import Settings
from .decision import features,gate,SHAPE
from .archive import load
from .confidence import TRAIN,VAL,HELD,OTHER


def create():
    return nn.Sequential(nn.Conv2d(14,16,1),nn.SiLU(),
        nn.Conv2d(16,16,3,padding=1),nn.SiLU(),
        nn.Conv2d(16,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,4,1))


def fit(root,epochs=240):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(703)
    x=[]
    y=[]
    for k in TRAIN:
        data=np.load(root/k/'choices.npz')
        x.append(data['features'])
        y.append(data['losses'])
        assert np.allclose(data['choices'],[1.,.68,.38,.10])
    x=torch.tensor(np.stack(x),device=device)
    y=torch.tensor(np.stack(y),device=device)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():raise ValueError('non finite')
    mu=x.mean((0,2,3),keepdim=True)
    std=x.std((0,2,3),keepdim=True).clamp_min(.03)
    x=(x-mu)/std
    net=create().to(device)
    print('parameters',sum(p.numel() for p in net.parameters()),flush=True)
    # Train against *risk*, not argmin labels. Average over small physical
    # neighborhoods to reduce position bias at shifted edges. Keep a weak
    # identity preference to discourage changing uninformative regions.
    scale=y.mean((1,2,3),keepdim=True).clamp_min(.00015)
    cost=F.avg_pool2d(y/scale,3,1,1,count_include_pad=False)
    base=cost.mean((0,2,3))
    alt=torch.tensor([1.,.68,.38,.10],device=device).view(1,4,1,1)
    gap=cost-cost.min(1,keepdim=True).values
    regret=1.5*torch.log1p(gap/1.5)+.018*(1.-alt)**2
    print('global',base,'cost',regret.mean((0,2,3)),flush=True)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.007,weight_decay=.006)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs,eta_min=.00025)
    for n in range(epochs):
        dims=tuple(j for j in (2,3) if n&(1<<(j-2)))
        logits=torch.flip(net(torch.flip(x,dims)),dims)
        p=logits.log_softmax(dim=1)
        z=(p.exp()*alt).sum(1)
        tv=(torch.abs(z[:,1:]-z[:,:-1]).mean()+torch.abs(z[:,:,1:]-z[:,:,:-1]).mean())
        loss=((regret+.016*p)*p.exp()).sum(1).mean()+.014*tv
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        sched.step()
        if (n+1)%40==0:print(n+1,float(loss.detach()),float(z.mean().detach()),flush=True)
    state=dict(mu=mu.cpu(),std=std.cpu(),weights=net.cpu().state_dict(),seed=703,
               epochs=epochs,fixed=float(alt.ravel()[base.argmin()]))
    torch.save(state,root/'decision.pt')
    return state


def controller(state,directory=None,constant=None):
    net=create()
    net.load_state_dict(state['weights'])
    net.eval()
    def decide(image,alpha,zn,zb,bank):
        if constant is not None:return gate(image,alpha,zn,zb,bank,constant)
        f=features(image,alpha,zn,zb,bank)
        with torch.no_grad():
            x=(torch.tensor(f)[None]-state['mu'])/state['std']
            p=net(x).softmax(1)
            v=(p*torch.tensor([1.,.68,.38,.10]).view(1,4,1,1)).sum(1)[0].numpy()
        if directory is not None:
            cv2.imwrite(str(directory/'optical-gate.png'),np.rint(np.clip(v,0,1)*255).astype('uint8'))
        return gate(image,alpha,zn,zb,bank,v)
    return decide


def test(root,base,name,state,limit=896,compare=False):
    path=root/name
    x,g,z,anchor=load(base,name)
    x=x.clip(0,1)
    record=json.loads((path/'scene.json').read_text())
    assert hashlib.sha256(encode(x).tobytes()).hexdigest()==record['sha']
    scene=Scene(np.load(path/'layers.npy',mmap_mode='r'),record['split'],anchor,35.047619)
    s=Settings(equiv=35.047619,fnumber=1.67,source_focus=1/z,focus=1/z,register=True)
    t=time.perf_counter()
    methods={'physical':None,'fixed':controller(state,constant=state['fixed']),
             'decision':controller(state,path)}
    if compare:methods.pop('decision')
    elif not limit:methods={'decision':methods['decision']}
    data={}
    for mode,method in methods.items():
        if mode=='fixed' and state['fixed']==1.:
            data[mode]=data['physical']
            continue
        y,stats=render(x,scene,s,limit,correction=method)
        wh=y.shape[1::-1]
        goal=resize(g.clip(0,1),wh)
        data[mode]=float(np.mean((y-goal)**2))
        data['input']=float(np.mean((resize(x,wh)-goal)**2))
        cv2.imwrite(str(path/(mode+('-preview' if limit else '')+'.png')),encode(y)[:,:,::-1])
    if not limit and not compare:data['physical']=json.loads((path/'result.json').read_text())['mse_result']
    print(name,'s',round(time.perf_counter()-t,2),
        {k:round(10*np.log10(data['input']/v),3) for k,v in data.items()},flush=True)
    (path/('reference.json' if compare else 'decision-preview.json' if limit else 'decision.json')).write_text(json.dumps(data,indent=2))
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train',action='store_true')
    p.add_argument('--compare',action='store_true')
    p.add_argument('--group',choices=['val','all','none'],default='val')
    p.add_argument('--limit',type=int,default=896)
    p.add_argument('keys',nargs='*')
    args=p.parse_args()
    root=args.output
    torch.set_num_threads(2)
    cv2.setNumThreads(3)
    if args.train:state=fit(root)
    else:state=torch.load(root/'decision.pt',weights_only=True,map_location='cpu')
    print('frozen',hashlib.sha256((root/'decision.pt').read_bytes()).hexdigest(),'fixed',state['fixed'],flush=True)
    names=args.keys or dict(val=VAL,all=HELD+OTHER,none=[])[args.group]
    for k in names:test(root,args.base,k,state,args.limit,args.compare)
