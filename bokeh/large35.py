"""Single-shot 35mm FullE without a second camera transform or post SR."""
from pathlib import Path
from dataclasses import replace
import tempfile, subprocess, os, sys, json, hashlib
import numpy as np
import cv2
from .files import DEFAULT_JPEG_QUALITY, load
from .finish import Pipeline, save_codes
from . import jtl
from .config import HOME, NO_WINDOW

WORKER=Path(os.environ.get('BOKEH_LARGE_WORKER',HOME/'large'/'full_e_infer.py'))


def crop_pixels(image,crop,shape):
    x,y,cw,ch=crop
    h,w=shape[:2]
    roi=image[y:y+ch,x:x+cw]
    if (cw,ch)==(w,h):return roi.copy()
    return cv2.resize(roi,(w,h),interpolation=cv2.INTER_AREA if cw>w else cv2.INTER_CUBIC)


def crop35(photo,equiv=None):
    if not photo.template: raise ValueError('Large 35 mm 需要相机 RAW 或 Adobe Linear DNG。')
    eq=float(equiv or photo.info.get('equiv') or 0)
    if not (0<eq<=35): raise ValueError('需要有效且不超过 35 mm 的原片等效焦距。')
    h,w=photo.linear.shape[:2]
    # Match FullE training. Keep the original 17 Ultra sensor grid at 1:1.
    out_w,out_h=(2688,2016) if w>=h else (2016,2688)
    scale=min(w/out_w,h/out_h)*eq/35
    if abs(scale-1)<.005: scale=1.
    cw,ch=min(w,round(out_w*scale)),min(h,round(out_h*scale))
    if min(cw,ch)<32: raise ValueError('原片尺寸不足。')
    x,y=(w-cw)//2,(h-ch)//2
    crop=(x,y,cw,ch)
    roi=crop_pixels(photo.linear,crop,(out_h,out_w))
    return replace(photo,linear=roi,info=dict(photo.info,equiv=35.,crop=crop,full_shape=(h,w)))


def front(photo,look,progress):
    if look.target not in jtl.SPECTRAL:raise ValueError('Large 仅支持 M9 和 M10-R。')
    flow=Pipeline(photo,m9=look.target=='m9')
    original=flow.original(progress)
    codes,ev,desc,backend=flow.studio.develop(original,original,replace(look,strength=0),progress,
                                             missing=flow.studio.evidence)
    camera=flow.studio.meters[look.target].camera
    return codes,dict(target=look.target,auto_gain=look.auto_gain,ev=ev,compensation=look.compensation,
                      body=desc,gains=list(map(int,camera.auto)),backend=backend,crop=photo.info['crop'],
                      matrix_source=photo.info.get('matrix_source'),matrix_detail=photo.info.get('matrix_detail'),
                      input_digest=hashlib.sha256(original).hexdigest(),rgb16_digest=hashlib.sha256(codes).hexdigest())


def relight(source,codes,strength,progress):
    if not strength:return codes
    engine,_=jtl.native()
    class Relight(engine.Engine):
        def _compose(self,photo,grade,frame,candidate,dest,missing,cancelled,*,inspect=False):
            # FullE already produced camera colour. Use only the signed local EV residual.
            curve=engine.m9.global_tone(frame,candidate,None)
            for y in range(0,len(dest),128):
                rows=slice(y,y+128)
                base,transfer=frame.crop(rows).display_range()
                prediction=engine.decode(candidate[rows].astype('f')/65535)
                dest[rows]=engine.codes16(engine.m9.relight(base,base,prediction,curve,
                                                            grade.strength,None,transfer))
    model=Relight()
    work=engine.decode(codes.astype('f')/65535)
    photo,work=jtl._photo(engine,source,work,None,spectral=False,missing=None)
    grade=engine.darkroom.Grade(target='vivid',ev=0,chroma=0,grain=0,strength=strength,shoulder=0)
    controls=jtl.controls_only(engine,model,photo,grade)
    dest=np.empty_like(codes)
    model.tiles(photo,grade,controls,work,True,dest,lambda n,d:progress('JTL 局部重打光 %d%%'%round(100*n/d)),
                lambda:False,speed=model.interactive,scratch=HOME/'tmp')
    return dest


def run_model(photo,look,progress,*,keep=None):
    if not WORKER.is_file():raise FileNotFoundError('未配置 Large E10240 推理环境。')
    codes,report=front(photo,look,progress)
    with tempfile.TemporaryDirectory(dir=HOME/'tmp') as folder:
        base=Path(keep or folder)
        if keep:base.mkdir(parents=True,exist_ok=True)
        src=base/'front.png'
        dst=base/'e10240.png'
        if not cv2.imwrite(str(src),codes[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,1]):raise OSError(src)
        progress('Large · 正在分析空间、人眼并生成 35 AA 虚化')
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',TEMP=folder,TMP=folder)
        r=subprocess.run([sys.executable,'-B',WORKER,src,dst],cwd=WORKER.parent,env=env,capture_output=True,
                         encoding='utf8',errors='replace',creationflags=NO_WINDOW,timeout=600)
        if r.returncode:raise RuntimeError((r.stdout+'\n'+r.stderr)[-1800:])
        result=cv2.imread(str(dst),cv2.IMREAD_UNCHANGED)
        if result is None or result.shape!=codes.shape or result.dtype!=np.uint16:raise ValueError('Large 成片异常。')
        report['large']=json.loads(dst.with_suffix('.json').read_text(encoding='utf8'))
        report['light']=look.strength
        if keep:(base/'pipeline.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    return codes,result[:,:,::-1].copy(),report


class Session:
    def __init__(self,photo):
        self.photo=photo
        self.cache=None
        self.key=None

    def render(self,look,progress,keep=None):
        # Local light is downstream of the network and never affects its input.
        key=replace(look,strength=0)
        if self.key!=key or self.cache is None:
            self.cache=run_model(self.photo,look,progress,keep=keep)
            self.key=key
        codes,raw,report=self.cache
        out=relight(self.photo,raw,look.strength,progress)
        return codes,out,dict(report,light=look.strength)


def process(path,out,look,progress=print,*,equiv=None,keep=None,jpeg_quality=DEFAULT_JPEG_QUALITY):
    if Path(path).resolve()==Path(out).resolve():raise ValueError('请另存，原片受保护。')
    photo=crop35(load(path,progress),equiv)
    _,codes,report=Session(photo).render(look,progress,keep)
    save_codes(photo,out,codes,jpeg_quality=jpeg_quality)
    progress('已保存 '+str(out))
    return report
