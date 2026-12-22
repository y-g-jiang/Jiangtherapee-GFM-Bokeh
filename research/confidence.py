"""Learn a local confidence for the physical hypothesis. No RGB synthesis.

All image arguments are [0,1] in linear light. The classifier has one scalar
output per cell. The training objective uses sufficient statistics, so that
the fitted scalar cannot paint new patterns at the pixel frequency.
"""
import argparse
import json
from pathlib import Path
import hashlib
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

TRAIN=['train-%02d'%i for i in range(24)]
VAL=['validation-%02d'%i for i in range(4)]
HELD=['fresh-%02d'%i for i in range(16,20)]+['test-%02d'%i for i in range(8,12)]
OTHER=['full-validation2','fiber-full-train2','full-train17','fiber-train71','validation7']
W,H=896,672
SHAPE=(H//8,W//8)


def load(p):
    x=cv2.imread(str(p),-1)
    if x is None:raise FileNotFoundError(p)
    x=x[:,:,::-1].astype('f')/(65535. if x.dtype==np.uint16 else 255.)
    return np.where(x<.04045,x/12.92,((x+.055)/1.055)**2.4)


def shrink(a):
    return cv2.resize(a,(W,H),interpolation=cv2.INTER_AREA) if a.shape[:2]!=(H,W) else a


def avg(x):
    return cv2.resize(x,SHAPE[::-1],interpolation=cv2.INTER_AREA)


def features(x,y):
    # No labels, coordinates, masks, scene identifiers or exposure metadata.
    x,y=shrink(x),shrink(y)
    gx,gy=(cv2.cvtColor(z,cv2.COLOR_RGB2GRAY) for z in (x,y))
    scale=.02+avg(gx)
    r=avg((gx-gy)**2)
    hp=[]
    for s in (.66,1.5,3.5,7.5):
        for g in (gx,gy):
            diff=g-cv2.GaussianBlur(g,(0,0),s)
            hp.append(np.log1p(140*np.sqrt(np.maximum(avg(diff*diff),0))/scale))
    high=cv2.dilate(x.max(2),np.ones((11,11),'uint8'))[4::8,4::8]
    h=[scale,high,avg(x.min(2)),np.log1p(140*np.sqrt(r)/scale),
       (avg(gx)-avg(gy))/(scale+.05)]
    return np.stack(h+hp).astype('f')


def stats(x,y,g):
    x,y,g=map(shrink,(x,y,g))
    diff=y-x
    goal=g-x
    A=avg(np.mean(diff*diff,2))
    B=avg(np.mean(goal*diff,2))
    C=avg(np.mean(goal*goal,2))
    return np.stack([A,B,C])


def sample(root,key,version='candidate'):
    path=root/key
    cache=path/(version+'-stats.npz')
    if cache.exists() and cache.stat().st_mtime>max((path/(k+'.png')).stat().st_mtime
                                                  for k in ('input','truth',version)):
        data=np.load(cache)
        return data['f'],data['s']
    x=shrink(load(path/'input.png'))
    y=shrink(load(path/(version+'.png')))
    g=shrink(load(path/'truth.png'))
    f=features(x,y)
    s=stats(x,y,g)
    np.savez_compressed(cache,f=f,s=s)
    return f,s


def model(d=13):
    return nn.Sequential(nn.Conv2d(d,16,1),nn.SiLU(),nn.Conv2d(16,16,3,padding=1),
                         nn.SiLU(),nn.Conv2d(16,8,3,padding=1),nn.SiLU(),
                         nn.Conv2d(8,1,1),nn.Sigmoid())


def loss(gates,energy):
    a,b,c=energy.unbind(1)
    return (a*gates**2-2*b*gates+c).mean((1,2)).clamp_min(1.e-12)


def data(root,names,device):
    return [torch.tensor(np.stack(v),device=device) for v in zip(*(sample(root,k) for k in names))]


def train(root,epochs=280):
    # Fixed seed and schedule. None of the test images are read by this function.
    torch.manual_seed(681932)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    x,y=data(root,TRAIN,device)
    mu=x.mean((0,2,3),keepdim=True)
    std=x.std((0,2,3),keepdim=True).clamp_min(.03)
    x=(x-mu)/std
    base=loss(0.,y)
    weight=1./base.clamp_min(.0001)
    alpha=float(torch.clip((weight*y[:,1].mean((1,2))).sum()/
                       (weight*y[:,0].mean((1,2))).sum(),0,1))
    print('constant',alpha,'device',device,flush=True)
    net=model().to(device)
    print('parameters',sum(p.numel() for p in net.parameters()),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.004)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.0002)
    history=[]
    for i in range(epochs):
        # Exhaust all images at each step. Reflection preserves the optical
        # decision. All channels are scalars and transform the same way.
        dims=tuple(j for j in [2,3] if (i>>(j-2))&1)
        z=net(torch.flip(x,dims))
        gates=torch.flip(z,dims)[:,0]
        err=loss(gates,y)*weight
        penalty=(abs(gates[:,1:]-gates[:,:-1]).mean()+abs(gates[:,:,1:]-gates[:,:,:-1]).mean())
        objective=err.mean()+.025*penalty
        opt.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        sched.step()
        if (i+1)%40==0 or i==0 or i+1==epochs:
            history.append([i+1,float(objective.item()),float(err.max().item())])
            print(history[-1],flush=True)
    state=dict(weights=net.cpu().state_dict(),mean=mu.cpu(),std=std.cpu(),alpha=alpha,
               history=history,seed=681932,epochs=epochs)
    torch.save(state,root/'confidence.pt')
    return state


def predict(state,x,y):
    net=model()
    net.load_state_dict(state['weights'])
    net.eval()
    with torch.no_grad():
        f=torch.from_numpy(features(x,y))[None]
        v=(f-state['mean'])/state['std']
        gate=net(v)[0,0].numpy()
    return gate


def evaluate(root,state,names,part,version='candidate'):
    from bokeh.files import encode
    rows=[]
    for name in names:
        path=root/name
        def crop(n):
            im=load(path/(n+'.png'))
            return shrink(im) if version=='candidate' else im
        y=crop(version)
        x=crop('input')
        g=crop('truth')
        gate=predict(state,x,y)
        w=cv2.resize(gate,x.shape[1::-1],interpolation=cv2.INTER_LINEAR)
        z=x+w[...,None]*(y-x)
        def mse(p):return float(np.mean((p-g)**2))
        a=mse(x)
        b=mse(y)
        const=mse(x+state['alpha']*(y-x))
        oracle=np.clip(float(np.sum((y-x)*(g-x))/np.sum((y-x)**2)),0.,1.)
        best=mse(x+oracle*(y-x))
        c=mse(z)
        rows.append(dict(name=name,baseline=a,physical=b,constant=const,learned=c,
                         best_global=best,oracle=float(oracle),gate=np.percentile(w,[10,50,90]).tolist()))
        cv2.imwrite(str(path/('learned-'+version+'.png')),encode(z)[:,:,::-1])
        cv2.imwrite(str(path/('confidence-'+version+'.png')),np.rint(w*255).astype('uint8'))
    def gains(key):
        return np.array([10*np.log10(r['baseline']/r[key]) for r in rows])
    fields=['physical','constant','learned','best_global']
    print(part,'mean gains over input',np.round([gains(k).mean() for k in fields],3),flush=True)
    for name,*scores in zip(names,*map(gains,fields)):
        print(name,np.round(scores,2),flush=True)
    (root/('reliability-'+part+'.json')).write_text(json.dumps(rows,indent=1))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evaluate',action='store_true')
    parser.add_argument('--holdout',action='store_true')
    args=parser.parse_args()
    root=args.output
    cv2.setNumThreads(3)
    torch.set_num_threads(3)
    if args.evaluate:state=torch.load(root/'confidence.pt',weights_only=True,map_location='cpu')
    else:state=train(root)
    print('frozen SHA256',hashlib.sha256((root/'confidence.pt').read_bytes()).hexdigest(),flush=True)
    evaluate(root,state,VAL,'validation')
    if args.holdout:
        evaluate(root,state,HELD,'held','result')
        evaluate(root,state,OTHER,'portraits','result')


if __name__=='__main__':main()
