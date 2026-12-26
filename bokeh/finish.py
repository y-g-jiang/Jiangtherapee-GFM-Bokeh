"""Single-photo desktop pipeline. Called serially by the editor worker."""
from dataclasses import dataclass
from pathlib import Path
import os
import uuid

import numpy as np
from PIL import ImageCms
import tifffile

from . import jtl
from .files import DEFAULT_JPEG_QUALITY, save_jpeg
from .clipping import Clipping, scaled
from .highlights import lift, camera_range
from .render import render
from .scene import resize, size


def rgb8(codes):
    return ((codes.astype('uint32')+128)//257).astype('uint8')


def save_codes(source, path, codes, *, jpeg_quality=DEFAULT_JPEG_QUALITY):
    """JTL output is already encoded. Never apply a camera matrix or OETF here."""
    path=Path(path).absolute()
    if source.path.resolve()==path.resolve():
        raise ValueError('请另存为新文件，原片受保护。')
    ext=path.suffix.lower()
    if ext not in ('.tif','.tiff','.jpg','.jpeg','.png'):
        raise ValueError('请使用 TIFF、JPEG 或 PNG 保存显影成片。')
    if codes.dtype!=np.uint16 or codes.shape!=source.linear.shape:
        raise ValueError('JTL 输出精度或尺寸不匹配。')
    profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    temp=path.with_name('.'+uuid.uuid4().hex+ext)
    try:
        if ext in ('.tif','.tiff'):
            tifffile.imwrite(temp,codes,photometric='rgb',metadata=None,
                             extratags=[(34675,7,len(profile),profile,False)])
        elif ext=='.png':
            import imagecodecs
            from PIL.PngImagePlugin import putchunk
            import zlib
            # Keep all 16 bits per channel. Insert iCCP immediately after IHDR.
            encoded=imagecodecs.png_encode(codes)
            with temp.open('wb') as f:
                f.write(encoded[:33])
                putchunk(f,b'iCCP',b'sRGB\0\0'+zlib.compress(profile))
                f.write(encoded[33:])
        else:
            save_jpeg(temp,rgb8(codes),profile,jpeg_quality)
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)
    return path


@dataclass
class Frame:
    light: np.ndarray
    stats: object
    registration: object
    missing: object = None


class Pipeline:
    def __init__(self,source,*,m9=True):
        self.source=source
        self.m9=m9
        self.studio=jtl.Studio(source)
        self._original=None
        self._key=None
        self._frames={}
        self._before=None
        self._comparison=None
        self._plates={}
        self._export=None

    def original(self,progress):
        if self._original is None:
            image=self.source.linear
            if self.source.template:
                progress('从原始通道估计高光颜色')
                if jtl.available() and image.max()>.970:
                    engine,_=jtl.native()
                    fixed=jtl._basis(self.source,True,m9=self.m9)
                    image=engine.adobe_highlights.recover(image,fixed)
                else:
                    image=lift(image)
            self._original=image
        return self._original

    def optics(self,scene,settings,edge,progress):
        # The scene stays alive while cached, so a freshly estimated scene
        # can never hit a recycled object id. Do not retain multiple full shots.
        if self._key is None or self._key[0] is not scene or self._key[1]!=settings:
            self._frames.clear()
            self._export=None
            self.studio.last=None
            self._key=(scene,settings)
        if edge in self._frames:return self._frames[edge]
        data=[]
        def track(image,alpha,a,b,bank):
            data.clear()  # A failed spatial render can restart in layer mode.
            if edge and (settings.register or bank.stats.near_slope!=1.):data.append((a,b,alpha))
            return a,b
        camera=self.source.template is not None
        cells=scaled(self.studio.evidence,size(self.source.linear.shape,edge or max(self.source.linear.shape)))
        clipping=Clipping(cells) if cells is not None and cells.any() else None
        result,stats=render(self.source.linear,scene,settings,edge,progress,camera,
                            correction=track,recovered=self.original(progress),unbounded=True,clipping=clipping,
                            display_matrix=self.source.display_matrix(self.m9) if camera and (settings.spatial or settings.ml_radius_mm is not None) and getattr(scene,'cloud',None) is not None else None,
                            cache=self._plates if edge else None)
        # The optical identity shortcut returns unprocessed sensor values.
        # Development still needs the same single source recovery as the meter.
        if camera and not stats.measured_n:
            result=resize(self.original(progress),size(result.shape,max(result.shape)))
        if edge and stats.ml_radius_mm and stats.scale!=1.:
            near,far=scene.layers
            def depth(layer):return layer[...,3]*stats.scale/np.maximum(layer[...,4],1.e-6)
            data.append((depth(near),depth(far),near[...,4]))
        if edge:
            for old in list(self._frames):
                if old:del self._frames[old]
        frame=Frame(result,stats,data[0] if data else None,clipping.cells if clipping else None)
        self._frames[edge]=frame
        return frame

    def bounded(self,frame,edge):
        if self.source.template:
            if not frame.stats.measured_n:
                return resize(self.source.linear,size(self.source.linear.shape,edge or max(self.source.linear.shape)))
            return camera_range(frame.light)
        return frame.light

    def preview(self,scene,settings,look,progress,cancelled=lambda:False,*,comparison=True):
        def check(message):
            if cancelled():raise InterruptedError('已更改光学参数')
            progress(message)
        try:
            frame=self.optics(scene,settings,960,check)
        except InterruptedError:
            if cancelled():return None
            raise
        if cancelled():return None
        details=''
        if look.target=='off':
            view=self.source.display(self.bounded(frame,960),truncate=bool(frame.stats.ml_radius_mm))
        else:
            try:
                out,ev,wb,backend=self.studio.develop(frame.light,self.original(progress),look,progress,
                                                        preview=True,cancelled=cancelled,missing=frame.missing)
            except InterruptedError:
                if cancelled():return None
                raise
            view=rgb8(out)
            details=('自动增益  ' if look.auto_gain else '手动曝光  ')+f'{ev/100:+.2f} EV   ·   {backend}\n{wb}'
        before=None
        if comparison:
            before=self.reference(look,progress,cancelled)
        elif self._before is not None and self._before[0]==look:
            before=self._before[1]
        if cancelled():return None
        return view,frame.stats,frame.registration,details,before

    def reference(self,look,progress,cancelled=lambda:False):
        before=None
        if look.target!='off':
            if self._before is None or self._before[0]!=look:
                if cancelled():return None
                progress('JTL · 在同一显影设置下生成原片对照')
                if self._comparison is None:
                    light=self.original(progress)
                    light=resize(light,size(light.shape,960))
                    self._comparison=(light,scaled(self.studio.evidence,light.shape[1::-1]))
                light,cells=self._comparison
                try:
                    src,*_=self.studio.develop(light,self.original(progress),look,progress,cancelled=cancelled,
                                               missing=cells,preview=True,comparison=True)
                except InterruptedError:
                    if cancelled():return None
                    raise
                self._before=(look,rgb8(src))
            before=self._before[1]
        return before

    @property
    def export_stats(self):
        return self._frames[0].stats

    def save(self,path,scene,settings,look,progress,*,jpeg_quality=DEFAULT_JPEG_QUALITY):
        p=Path(path).absolute()
        if p.resolve()==self.source.path.resolve():
            raise ValueError('请另存为新文件，原片受保护。')
        dng=p.suffix.lower()=='.dng'
        if dng and not self.source.template:raise ValueError('只有 RAW 可以导出 DNG。')
        frame=self.optics(scene,settings,0,progress)
        if dng or look.target=='off':
            return self.source.save(p,self.bounded(frame,0),progress,jpeg_quality=jpeg_quality,
                                    truncate=bool(frame.stats.ml_radius_mm))
        if self._export is not None and self._export[0]==look:
            codes=self._export[1]
        else:
            self._export=None
            codes,*_=self.studio.develop(frame.light,self.original(progress),look,progress,missing=frame.missing)
            if codes.nbytes<=96*1024*1024:self._export=(look,codes)
        progress('写入 JTL 显影成片')
        return save_codes(self.source,p,codes,jpeg_quality=jpeg_quality)
