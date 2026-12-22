"""Build an offline viewer. Source photographs and results stay in the experiment directory."""
from pathlib import Path
import numpy as np
import cv2
import json
import argparse
import math
from bokeh.files import encode

TITLES={
    'full-validation2':'侧脸与街景','fiber-full-train2':'逆光绒毛与灯串','full-train17':'眼镜与草地',
    'fiber-train71':'树荫下的半身像','validation7':'室内逆光',
    'fresh-16':'细绳与字牌','fresh-17':'暗色球与遮挡','fresh-18':'灯串与前景球',
    'fresh-19':'玻璃与斜光','test-08':'发光点与纱线','test-09':'交叉丝线',
    'test-10':'绳网与字牌','test-11':'高反差围栏'}


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def db(d):
    return 10*math.log10(d['mse_input']/d['mse_result'])


def science(root):
    data=read(root/'b2b/summary.json')
    result=[]
    for k in ['apo4-apo2','apo2.8-apo2','apo5.6-apo4','phone-apo2','apo2-apo2.8','apo2-apo2']:
        a=[v for v in data if v['lens']==k and v['condition']=='family']
        result.append([k.replace('apo','ƒ/').replace('phone','手机').replace('-',' → '),
                       *['%.5f'%np.mean([v[col] for v in a]) for col in ['shrink','fit','direct','bridge']]])
    lamps=read(root/'guard.json')
    report=[]
    for f in (1.,.8,.45,.18,.05):
        a=[v for v in lamps if v['actual']=='family' and v['threshold']==f]
        report.append(['%.0f%%'%(100*f),
                       *['%.5f'%np.mean([v[col] for v in a]) for col in ['before','after','before_abs','after_abs']]])
    grids=[]
    for name in ['dot','double','bar','led']:
        q=np.load(root/f'guard-{name}-0.18.npz')
        scale=.8/np.quantile(q['truth'],.998)
        imgs=[q['y']/q['y'].max()*.8,*[q[k]*scale for k in ['b','shape','truth']]]
        grids.append(np.hstack([canvas(x,113) for x in imgs]))
    cv2.imwrite(str(root/'guard-table.png'),np.uint8(np.clip(np.vstack(grids)*255,0,255)))
    return result,report


def canvas(a,n):
    r=(len(a)-n)//2
    return a[r:r+n,r:r+n] if r>=0 else np.pad(a,-r)[:n,:n]


def generate(root,photo):
    cv2.setNumThreads(3)
    rows=[]
    for key,title in TITLES.items():
        p=root/key
        if not (p/'result.json').exists():continue
        old=read(p/'old.json')
        new=read(p/'result.json')
        assert abs(new['mse_input']-old['mse_input'])<1.e-8
        row=dict(id=key,name=title,old=db(old),gain=db(new),diff=db(new)-db(old),
                 scale=new['scale'],focus=new['nominal'],anchor=read(p/'scene.json')['anchor'])
        if (p/'decision.json').exists():
            opt=read(p/'decision.json')
            row['decision']=10*math.log10(opt['input']/opt['decision'])
        if (p/'reference.json').exists():
            ctl=read(p/'reference.json')
            assert abs(new['mse_input']-ctl['input'])<1.e-8
            for key2 in ['physical','fixed']:
                row[key2]=10*math.log10(ctl['input']/ctl[key2])
        rows.append(row)
        if not (p/'thumb.jpg').exists():
            im=cv2.imread(str(p/'input.png'))
            cv2.imwrite(str(p/'thumb.jpg'),cv2.resize(im,(224,168),interpolation=cv2.INTER_AREA))
    if photo:
        src=cv2.imread(str(photo),-1)
        if src is None:raise FileNotFoundError(photo)
        cv2.imwrite(str(root/'camera.png'),np.uint8(np.rint(src/257.)))
    experiments,guard=science(root)
    primes=[]
    if (root/'primes.json').exists():
        for v in read(root/'primes.json'):
            N=v['source']
            if v['indicated']!=N:continue
            key=f"prime-{v['side']}-{N}"
            p=root/key
            if not all((p/(s+'.png')).is_file() for s in ('under','over','stack','result','input','truth')):continue
            im=cv2.imread(str(p/'input.png'))
            cv2.imwrite(str(p/'thumb.jpg'),cv2.resize(im,(224,168),interpolation=cv2.INTER_AREA))
            primes.append(dict(id=key,name=('焦后' if v['side']=='back' else '焦前')+f' · ƒ/{N:g} → ƒ/2',
                gain=10*math.log10(v['input']/v['output']),diff=10*math.log10(v['stack']/v['output']),
                anchor=[.57,.61],n=N))
    ref=[]
    portrait=(root/'refocus-portrait.json').exists()
    records=read(root/('refocus-portrait.json' if portrait else 'refocus-pattern.json'))
    for cm in sorted(set(r['cm'] for r in records)):
        ref.append(['%g cm'%cm,*['%.3f'%a['snr_gain'] for a in records if a['cm']==cm]])
    edge=[]
    if (root/'exclusion.json').exists():
        trials=read(root/'exclusion.json')
        for tag,title in [('step','高反差边缘'),('fuzz','两条绒毛'),('mesh','绳网'),('textured','纹理边缘'),('blended','低反差过渡'),('skin','皮肤状纹理')]:
            sample=[s for s in trials if s['kind']==tag]
            edge.append([title,len(sample),sum(s['robust']>1e-8 for s in sample),
                         sum(s['patch']>1e-8 for s in sample),
                         sum(max(s['patch'],s['robust'])>1e-8 for s in sample)])
    same=[]
    if (root/'ambiguity.json').exists():
        trials=read(root/'ambiguity.json')
        for tag,title in [('aperture','ƒ/3.84 与 ƒ/4.16'),('phone-radius','手机半径 ±12%'),('phone-cut','手机口径蚀'),('phone-depth','离焦量减小 12%')]:
            hits=[s for s in trials if s['tag']==tag]
            same.append([title]+['%.2f%%'%(100*s['target_gap']) for s in hits])
    payload=dict(rows=rows,research=experiments,guard=guard,primes=primes,focus=ref,portrait=portrait,
        edge=edge,same=same,mix=(root/'real-mix.png').is_file(),
        photos=all((root/(k+'.png')).exists() for k in ('camera','rev1','rev3','rev4')),
        learned=(root/'real-optical.png').exists())
    (root/'metrics.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    src=Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
    (root/'index.html').write_text(src.replace('/* INSERT */',json.dumps(payload,ensure_ascii=False)),encoding='utf-8')
    print(len(rows),'scenes')
    if rows:
        print('better than input, old',sum(x['gain']>0 for x in rows),sum(x['diff']>0 for x in rows))
        print('mean dB',np.mean([x['gain'] for x in rows]),np.mean([x['old'] for x in rows]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--photo',type=Path)
    args=p.parse_args()
    generate(args.output,args.photo)
