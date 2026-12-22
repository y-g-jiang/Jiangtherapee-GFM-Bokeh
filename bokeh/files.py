"""Linear RAW roundtrip through Adobe DNG Converter, retaining the camera color basis."""
from pathlib import Path
import io
import os
import shutil
import struct
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageCms
import tifffile as tf
from .config import ADC, HOME, NO_WINDOW
from .scene import size,resize

JPEGS={'.jpg','.jpeg','.jpe','.png','.webp'}
RAWS={'.dng','.arw','.sr2','.nef','.nrw','.cr2','.cr3','.crw','.orf','.orf2','.rw2','.pef','.raf','.rwl','.3fr','.iiq','.erf','.srw','.raw','.mos','.dcr','.mrw','.x3f','.mef','.fff'}

def encode(x):
    x=np.clip(x,0,1)
    return np.rint(np.where(x<.0031308,x*12.92,1.055*x**(1/2.4)-.055)*255).astype('uint8')

def decode(rgb):
    x=rgb.astype('f')/255
    return np.where(x<.04045,x/12.92,((x+.055)/1.055)**2.4)

def numbers(v):
    if isinstance(v,(float,int)):return np.asarray([v],dtype='f')
    a=np.asarray(v,dtype='f').ravel()
    return a[::2]/np.maximum(1.e-10,a[1::2]) if len(a)%2==0 else a

def tag(page,key,default):
    p=page.tags.get(key)
    return p.value if p else default

def orientation(img,n):
    if n in (5,6,7,8):img=img.swapaxes(0,1)
    if n in (2,3,6,7):img=img[:,::-1]
    if n in (3,4,7,8):img=img[::-1]
    return np.ascontiguousarray(img)

def exif_info(data):
    def num(key):
        n=data.get(key)
        if n is None:return None
        try:
            v=float(n[0])/float(n[1]) if isinstance(n,tuple) else float(n)
            return v if 0<v<10000 else None
        except (TypeError,ValueError,ZeroDivisionError):return None
    return dict(focal=num('FocalLength'),equiv=num('FocalLengthIn35mmFilm'),fnumber=num('FNumber'),distance=num('SubjectDistance'))

def adobe(src,out,linear):
    if not ADC.is_file():raise FileNotFoundError('请先安装 Adobe DNG Converter，或设置 BOKEH_ADC。')
    out.mkdir(parents=True,exist_ok=False)
    flags=['-u','-l','-p0'] if linear else ['-c','-p2']
    result=subprocess.run([ADC,*flags,'-d',out,src],capture_output=True,timeout=240,creationflags=NO_WINDOW)
    files=list(out.glob('*.dng'))
    if result.returncode or len(files)!=1:raise RuntimeError('Adobe DNG Converter 转换失败，请检查格式和版本。')
    return files[0]

def main_image(t):
    root=t.pages[0]
    candidates=[root]+list(root.pages or [])
    raw=max(candidates,key=lambda x:x.imagewidth*x.imagelength)
    if int(raw.photometric)!=34892 or raw.samplesperpixel!=3 or raw.dtype!=np.uint16 or raw.planarconfig!=1:
        raise ValueError('需要三通道 16 位 Linear DNG，当前 RAW 未能可靠转换。')
    return root,raw

def _matrix(root):
    neutral=numbers(tag(root,50728,(1,1,1)))[:3]
    wb=np.diag(1./np.maximum(neutral,.01))
    xyz=np.array([[3.133856,-1.616867,-.490615],[-.978768,1.916142,.033454],[.071945,-.228991,1.405243]])
    fm=tag(root,50965,tag(root,50964,None))
    cm=tag(root,50722,tag(root,50721,None))
    if fm is not None:
        transform=xyz@numbers(fm).reshape(3,3)@wb
    elif cm is not None:
        transform=xyz@np.linalg.pinv(numbers(cm).reshape(3,3))
        transform/=np.maximum(transform@neutral,.02)[:,None]
    else:transform=wb
    ev=float(numbers(tag(root,50730,(0,1)))[0])
    return np.asarray(transform*2**np.clip(ev,-2,3),'f')

def _replace_ifd(f,offset,drop):
    # Classic TIFF IFD. Keep every referenced offset, including subdirectories,
    # intact. ADC will issue fresh identifiers, digests and thumbnails.
    f.seek(offset)
    n=struct.unpack('<H',f.read(2))[0]
    entries=[f.read(12) for _ in range(n)]
    tail=f.read(4)
    keep=[a for a in entries if struct.unpack('<H',a[:2])[0] not in drop]
    f.seek(offset)
    f.write(struct.pack('<H',len(keep))+b''.join(keep)+tail+b'\0'*(12*(n-len(keep))))

@dataclass
class Photo:
    path:Path
    linear:np.ndarray
    info:dict
    template:Path=None
    matrix:np.ndarray=None
    ori:int=1
    black:object=0
    white:object=65535
    workspace:object=None

    def display(self,x=None,limit=0):
        v=self.linear if x is None else x
        if limit:v=resize(v,size(v.shape,limit))
        return encode(cv2.transform(v,self.matrix) if self.matrix is not None else v)

    def save(self,out,linear,progress=lambda _:None):
        out=Path(out).absolute()
        if out.resolve()==self.path.resolve():raise ValueError('请另存为新文件，原片受保护。')
        if out.suffix.lower()=='.dng':
            if not self.template:raise ValueError('只有 RAW 可以导出 DNG。')
            return self.save_dng(out,linear,progress)
        if out.suffix.lower() not in ('.jpg','.jpeg','.png'):raise ValueError('请使用 JPEG、PNG 或 DNG 扩展名。')
        tmp=out.with_name('.'+uuid.uuid4().hex+out.suffix)
        try:
            profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            Image.fromarray(self.display(linear)).save(tmp,quality=97,subsampling=0,icc_profile=profile)
            os.replace(tmp,out)
        finally:tmp.unlink(missing_ok=True)
        return out

    def save_dng(self,out,linear,progress):
        if linear.shape!=self.linear.shape or not np.isfinite(linear).all():raise ValueError('导出尺寸或像素无效。')
        progress('写入三通道线性像素')
        with tempfile.TemporaryDirectory(dir=HOME/'tmp') as td:
            d=Path(td)
            src=d/'Bokeh.dng'
            shutil.copyfile(self.template,src)
            x=orientation(linear,{6:8,8:6}.get(self.ori,self.ori))
            expected=np.rint(np.clip(x,0,1)*(self.white-self.black)+self.black).clip(0,65535).astype('<u2')
            with tf.TiffFile(src) as t:
                root,raw=main_image(t)
                if t.is_bigtiff or t.byteorder!='<' or not raw.is_contiguous or raw.compression!=1 or raw.is_tiled:
                    raise ValueError('不支持该 Adobe 中间布局，未改写源文件。')
                if expected.nbytes!=sum(raw.databytecounts) or expected.shape!=raw.shape:raise ValueError('RAW 布局不匹配')
                offset=raw.dataoffsets[0]
                ifds=set((root.offset,raw.offset))
                color={k:tag(root,k,None) for k in [50708,50721,50722,50728,50964,50965,274]}
            with src.open('r+b') as f:
                f.seek(offset)
                f.write(memoryview(expected))
                for at in ifds:_replace_ifd(f,at,{50781,50972,51111,50969})
            progress('Adobe 正在重建预览和校验值')
            pack=adobe(src,d/'pack',False)
            progress('逐像素校验新 DNG')
            with tf.TiffFile(pack) as t:
                root,raw=main_image(t)
                actual=raw.asarray()
                if actual.shape!=expected.shape or not np.array_equal(expected,actual):
                    raise ValueError('压缩后像素不一致，未保存。')
                for key,val in color.items():
                    if val is not None and tag(root,key,None)!=val:raise ValueError('Adobe 改变了相机色彩或方向标签 '+str(key))
            tmp=out.with_name('.'+uuid.uuid4().hex+'.dng')
            try:
                shutil.copyfile(pack,tmp)
                os.replace(tmp,out)
            finally:tmp.unlink(missing_ok=True)
            return out

def load(path,progress=lambda _:None):
    path=Path(path).absolute()
    if path.suffix.lower() in JPEGS:
        with Image.open(path) as im:
            exif=im.getexif()
            ex=exif.get_ifd(34665) if 34665 in exif else exif
            info=exif_info({k:ex.get(j) for j,k in [(37386,'FocalLength'),(41989,'FocalLengthIn35mmFilm'),
                                                 (33437,'FNumber'),(37382,'SubjectDistance')]})
            icc=im.info.get('icc_profile')
            im=ImageOps.exif_transpose(im).convert('RGB')
            if icc:
                try:im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(icc)),ImageCms.createProfile('sRGB'))
                except ImageCms.PyCMSError:pass
            return Photo(path,decode(np.asarray(im)),info)
    if path.suffix.lower() not in RAWS:raise ValueError('请选择 JPEG、PNG 或相机 RAW 文件。')
    progress('Adobe 正在解码 RAW')
    (HOME/'tmp').mkdir(exist_ok=True,parents=True)
    tmp=tempfile.TemporaryDirectory(dir=HOME/'tmp')
    try:
        template=adobe(path,Path(tmp.name)/'linear',True)
        with tf.TiffFile(template) as t:
            root,raw=main_image(t)
            black=numbers(tag(raw,50714,0))
            white=np.asarray(tag(raw,50717,65535),dtype='f')
            if black.size not in (1,3) or white.size not in (1,3) or np.any(white<=black):
                raise ValueError('不支持此黑电平重复模式。')
            x=(raw.asarray().astype('f')-black)/(white-black)
            ori=int(tag(root,274,1))
            info=exif_info(tag(root,34665,{}))
            return Photo(path,orientation(x,ori),info,template,_matrix(root),ori,black,white,tmp)
    except Exception:
        tmp.cleanup()
        raise
