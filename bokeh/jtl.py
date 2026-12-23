"""Jiangtherapee-to-Leica 1.3.5, downstream of optical integration.

The source meter is fixed for a photograph and target. The learned controls
are evaluated on the actual optical result, and never fed back to SHARP.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import tifffile

from .config import HOME, JTL, JTL_DEPS
from .files import main_image
from . import raw_profile
from .clipping import measured, scaled
from .scene import resize, size

VERSION = '1.3.5'
URL = 'https://github.com/y-g-jiang/Jiangtherapee-To-Leica'
MODES = {'m9':'M9', 'm10r':'M10-R', 'vivid':'徕卡生动', 'off':'仅光学'}
SPECTRAL = ('m9','m10r')


@dataclass(frozen=True)
class Look:
    target: str = 'm9'
    strength: int = 100
    compensation: int = 0  # hundredths of a stop relative to the locked meter
    chroma: int = 30
    shoulder: int = 50
    auto_gain: bool = True

    def __post_init__(self):
        if self.target not in MODES or not -300 <= self.compensation <= 300:
            raise ValueError('显影模式或曝光补偿无效。')
        if not all(0<=v<=100 for v in (self.strength,self.chroma,self.shoulder)):
            raise ValueError('显影强度应为 0–100%。')


def available():
    return (JTL/'engine.py').is_file()


def _check_model():
    folder = JTL/'assets'/'vivid'
    manifest = json.loads((folder/'model.json').read_bytes())
    files = {name:manifest['models'][name] for name in ('paired.bin','tile.onnx')}
    files.update(manifest['metering'])
    files.update(manifest['edge_sampling'])
    for name,expected in files.items():
        sha = hashlib.sha256()
        with (folder/name).open('rb') as f:
            for block in iter(lambda:f.read(1<<20),b''):
                sha.update(block)
        if sha.hexdigest()!=expected:
            raise ValueError('JTL 模型校验失败 · '+name)


@lru_cache(maxsize=1)
def native():
    # The standalone JTL tree uses absolute imports (including engine,
    # highlights and tools). Use a single, explicit source root for its lifetime.
    if not available():
        raise FileNotFoundError('未找到 JTL 1.3.5。请配置 BOKEH_JTL 或运行 setup.cmd。')
    for path in (JTL_DEPS,JTL):
        if path and str(path) not in sys.path:
            sys.path.insert(0,str(path))
    for name in ('engine','sensor','m9','m9_spectral','m9_awb','m10r','linear_dng',
                 'capture','pipeline','highlights','adobe_input','raw_profile','adobe_highlights','darkroom','release_info','texture',
                 'raw_core','edge_sampling','full_speed','evidence_grid','auto_exposure'):
        module = sys.modules.get(name)
        if module is not None and Path(getattr(module,'__file__','')).resolve().parent!=JTL:
            raise ImportError('JTL 模块路径冲突 · '+name)
    import release_info
    if release_info.VERSION!=VERSION:
        raise ValueError('当前显影适配需要 JTL '+VERSION)
    _check_model()
    threads=cv2.getNumThreads()
    try:
        import engine
    finally:
        cv2.setNumThreads(threads)
    print(f'Jiangtherapee-to-Leica {VERSION} · {engine.ort.__version__} · {JTL}',flush=True)
    return engine,engine.Engine()


def _basis(source,spectral):
    if not source.template:
        return None
    if source.profile is None:
        # In-memory/test callers can construct a Photo without going through load.
        with tifffile.TiffFile(source.template) as doc:
            source.profile=raw_profile.resolve(source.path,source.template,*main_image(doc))
    return source.profile.matrix(spectral)


def _photo(engine,source,image,matrix,*,spectral,missing):
    """Build JTL's native meter from an upright, unquantized optical frame.
    A decoded RGB file is already linear sRGB. No RAW recovery is run here.
    """
    raw = matrix is not None
    if missing is not None and (not raw or missing.shape!=image.shape[:2] or missing.dtype!=np.uint8):
        raise ValueError('原始通道置信度与显影画面不匹配。')
    work = (engine.sensor.to_working(image,matrix,None,lambda:False)
            if raw else image)
    h,w=work.shape[:2]
    # Mirror engine.adobe_pixels(quick=True). Interpolation and the camera
    # transform differ in float rounding, which changes local-light controls.
    master=engine.fit_edge(image,1600)
    if raw:
        master=work if master is image else engine.sensor.to_working(master,matrix,None,lambda:False)
    mh,mw=master.shape[:2]
    tw,th=(512,384) if w>=h else (384,512)
    scale=min(tw/mw,th/mh)
    sw,sh=max(1,round(mw*scale)),max(1,round(mh*scale))
    left,top=(tw-sw)//2,(th-sh)//2
    small=cv2.resize(master,(sw,sh),interpolation=cv2.INTER_AREA)
    proxy=cv2.copyMakeBorder(small,top,th-sh-top,left,tw-sw-left,cv2.BORDER_REPLICATE)
    p=engine.Photo(source.path,(),proxy,(slice(top,top+sh),slice(left,left+sw)),
        full_scale=max(w,h)/max(sw,sh),method='Linear RGB' if raw else 'RGB',
        preview_master=master if raw else None,scene_referred=raw,
        spectral_raw=spectral if raw else None,clipping=missing,
        proxy_clipping=engine.evidence_grid.preview_evidence(missing,(sw,sh)))
    return p,work


@dataclass
class Meter:
    camera: object
    ev: int | None
    matrix: object
    label: str


def _gpu_session(engine,model,direction):
    # A separate control-only session leaves native AE and exports unchanged.
    key=direction+'_control'
    path=model.folder/(key+'.onnx')
    expected=json.loads((model.folder/'model.json').read_bytes())['metering'][path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('JTL 模型校验失败 · '+path.name)
    opts=engine.ort.SessionOptions()
    opts.enable_mem_pattern=False
    opts.intra_op_num_threads=2
    opts.log_severity_level=3
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    session=engine.ort.InferenceSession(str(path),opts,providers=['DmlExecutionProvider','CPUExecutionProvider'])
    if 'DmlExecutionProvider' not in session.get_providers():raise RuntimeError('DirectML unavailable')
    session.disable_fallback()
    return session


def controls_only(engine,model,photo,grade,preview=False):
    """Use the upstream part of JTL 1.3.5 export_controls.

    _analysis also renders a complete proxy for the standalone editor. Here
    only the four controls feed tiles; the proxy candidate is never read.
    """
    if not grade.strength:return None
    frame=engine.analysis_scene(photo,grade)
    if preview and model.interactive.gpu and os.getenv('BOKEH_GPU')!='0':
        direction='landscape' if frame.rgb.shape[1]==512 else 'portrait'
        if not hasattr(model,'_preview_sessions'):model._preview_sessions={}
        sessions=model._preview_sessions
        if sessions.get(direction,True) is not None:
            try:
                if direction not in sessions:
                    sessions[direction]=_gpu_session(engine,model,direction)
                    print('JTL preview controls · DirectML ·',direction,flush=True)
                inputs={'linear_rgb':engine.nchw(frame.model_input())}
                fine,prior,g1,g2=sessions[direction].run(['fine','prior','grid1','grid2'],inputs)
                if not all(np.isfinite(x).all() for x in (fine,prior,g1,g2)):
                    raise ArithmeticError('non-finite controls')
                return engine.hwc(fine),engine.hwc(prior),g1,g2
            except Exception as e:
                print('DirectML controls unavailable, using CPU:',e,flush=True)
                sessions[direction]=None
    return model._controls(frame,None)[0]


class Studio:
    """Single worker, one photo. Only hold calibration, meter and last proxy."""
    def __init__(self,photo):
        self.source=photo
        self.meters={}
        self.last=None
        self.comparison=None
        self._evidence=None

    @property
    def evidence(self):
        if self._evidence is None:
            self._evidence=(measured(self.source.linear) if self.source.template else None,)
        return self._evidence[0]

    def meter(self,target,original,progress,auto_gain=True):
        if target in self.meters and (not auto_gain or self.meters[target].ev is not None):
            return self.meters[target]
        progress('正在加载 Jiangtherapee-to-Leica')
        engine,model=native()
        if target=='m9' and not hasattr(engine.m9.sp,'m9_response'):
            raise ValueError('当前 JTL 缺少 M9 机身 D65 标定。请重新运行 setup.cmd 或更新自选的 JTL 源码。')
        if target=='m10r':
            import m10r
            if not hasattr(m10r,'firmware_response') or not hasattr(m10r,'CALIBRATION'):
                raise ValueError('当前 JTL 缺少 M10-R 固件双光源和机身标定。请重新运行 setup.cmd 或更新自选的 JTL 源码。')
        spectral=target in SPECTRAL
        matrix=_basis(self.source,spectral)
        progress('JTL · 原片测光与'+MODES[target]+'显影')
        # Use the native long-edge master for the exact same field as the
        # editor. Work at scene linear precision before any display transform.
        master=resize(original,size(original.shape,1600))
        source,_=_photo(engine,self.source,master,matrix,spectral=spectral,
                        missing=scaled(self.evidence,master.shape[1::-1]))
        grade=engine.darkroom.Grade(target=target,grain=0)
        camera=engine.m9.camera(source,target) if spectral else None
        match=model.auto_exposure(source,grade=grade) if auto_gain else None
        label=camera.label if camera else ('拍摄白平衡' if matrix is not None else 'sRGB 输入')
        value=Meter(camera,match.ev if match else None,matrix,label)
        self.meters[target]=value
        print('JTL meter',target,label,match,camera.auto if camera else None,flush=True)
        return value

    def develop(self,image,original,look,progress=lambda _:None,*,preview=False,cancelled=lambda:False,missing=None,comparison=False):
        if look.target=='off':
            raise ValueError('仅光学模式无需 JTL 显影。')
        started=time.monotonic()
        meter=self.meter(look.target,original,progress,look.auto_gain)
        engine,model=native()
        if cancelled():raise InterruptedError('已更改显影参数')
        ev=int(np.clip((meter.ev if look.auto_gain else 0)+look.compensation,-300,300))
        grade=engine.darkroom.Grade(target=look.target,grain=0,ev=ev,strength=look.strength,
                                    chroma=look.chroma,shoulder=look.shoulder)
        cached=self.comparison if comparison else self.last
        if preview and cached and cached[0] is image and cached[1]==look.target and cached[2] is missing:
            _,_,_,photo,work=cached
        else:
            photo,work=_photo(engine,self.source,image,meter.matrix,spectral=grade.spectral,missing=missing)
            # Never reuse source-image network controls on a re-apertured image.
            if meter.camera is not None:
                photo.record[look.target]=meter.camera
            if preview:
                cached=(image,look.target,missing,photo,work)
                if comparison:self.comparison=cached
                else:self.last=cached
        progress('JTL · 分析原片' if comparison else 'JTL · 分析虚化后的画面')
        basic=engine.pipeline.Basic.from_grade(grade)
        reusable=getattr(photo,'_controls',None) if preview else None
        if grade.strength and reusable and reusable[0]==basic:
            controls=reusable[1]
        else:
            controls=controls_only(engine,model,photo,grade,preview)
            if preview and controls is not None:photo._controls=(basic,controls)
        if cancelled():raise InterruptedError('已更改显影参数')
        dest=np.empty(image.shape,'uint16')
        speed=model.interactive
        scratch=HOME/'tmp'
        scratch.mkdir(exist_ok=True,parents=True)
        def status(n,d):
            progress(f'JTL · {MODES[look.target]} 显影   {round(100*n/d)}%')
        model.tiles(photo,grade,controls,work,True,dest,status,cancelled,speed=speed,scratch=scratch)
        backend=('OpenCL' if speed.compute is not None else
                 'DirectML' if speed.sessions else 'CPU')
        desc=meter.camera.description if meter.camera else meter.label
        print('JTL',look,dest.shape,backend,model.compute_error,round(time.monotonic()-started,3),'s',flush=True)
        return dest,ev,desc,backend
