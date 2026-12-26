"""Linear RAW roundtrip through Adobe DNG Converter, retaining the camera color basis."""
from pathlib import Path
import io
import os
import shutil
import struct
import tempfile
import uuid
from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageCms
import tifffile as tf
from .config import ADC, HOME
from . import adobe_input, raw_profile
from .adobe_input import main_image, orient as orientation
from .scene import size,resize

JPEGS={'.jpg','.jpeg','.jpe','.png','.webp'}
RAWS={'.dng','.arw','.sr2','.nef','.nrw','.cr2','.cr3','.crw','.orf','.orf2','.rw2','.pef','.raf','.rwl','.3fr','.iiq','.erf','.srw','.raw','.mos','.dcr','.mrw','.x3f','.mef','.fff'}

DEFAULT_JPEG_QUALITY=90

def save_jpeg(path,rgb,profile,quality=DEFAULT_JPEG_QUALITY):
    if type(quality) is not int or not 1<=quality<=100:
        raise ValueError('JPEG 质量应为 1 到 100 之间的整数。')
    Image.fromarray(rgb).save(path,'JPEG',quality=quality,subsampling=0,icc_profile=profile)

def encode(x,*,truncate=False):
    x=np.clip(x,0,1)
    codes=np.where(x<.0031308,x*12.92,1.055*x**(1/2.4)-.055)*255
    return (codes if truncate else np.rint(codes)).astype('uint8')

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
    if linear: return adobe_input.linear(src,out.parent,ADC,layout=True)
    return adobe_input.convert(src,out,['-c','-p2'],ADC)

def _matrix(root):
    """Legacy helper for callers holding an open, unconverted root IFD."""
    return raw_profile.working_matrix(root.tags)[0]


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

# Keep the chosen calibration in exported Linear DNGs. ADC may otherwise
# promote its own primary profile while recompressing the image. A private
# copy gets a new root IFD. Pixel offsets and other directories never move.
_PROFILE_EXTRAS = {50933,50934,50937,50938,50939,50940,50941,50942,
                   50981,50982,51107,51108,51109,51110,52525,52537,
                   50725,50726,52538,52533,52534,52535}


def _profile_entry(f,key,t):
    kind=t.dtype
    if kind==2:
        payload=t.value.encode('utf8')+b'\0'
        n=len(payload)
    else:
        items=np.atleast_1d(t.value).ravel().tolist()
        n=len(items)//(2 if kind in (5,10) else 1)
        fmt={3:'H',4:'I',5:'I',8:'h',9:'i',10:'i',11:'f',12:'d'}[kind]
        payload=struct.pack('<'+fmt*len(items),*items)
    if len(payload)>4:
        offset=f.tell()
        f.write(payload)
        if f.tell()&1:f.write(b'\0')
        payload=struct.pack('<I',offset)
    return struct.pack('<HHI4s',key,kind,n,payload)


def install_profile(path,profile):
    """Only call on an unpublished optical DNG, never on the user's RAW."""
    if profile is None or profile.source=='adc':
        return
    with tf.TiffFile(path) as doc:
        if doc.is_bigtiff or doc.byteorder!='<':
            raise ValueError('无法在此 DNG 布局中保留原机标定。')
        root,raw=main_image(doc)
        root_offset,raw_offset=root.offset,raw.offset
    remove=raw_profile.FIELDS|_PROFILE_EXTRAS
    tags=dict(profile.tags)
    tags[50936]=raw_profile.Field(2,'Embedded')
    # DNG requires the first color slot. Compact gaps without ever moving
    # a calibration or a forward transform independently of its illuminant.
    slots=[slot for slot in raw_profile.SLOTS if slot[0] in tags]
    write={k:t for k,t in tags.items() if not any(k in s for s in raw_profile.SLOTS)}
    for src,dst in zip(slots,raw_profile.SLOTS):
        for a,b in zip(src,dst):
            if a in tags:write[b]=tags[a]
    with Path(path).open('r+b') as f:
        if raw_offset!=root_offset:
            _replace_ifd(f,raw_offset,remove)
        f.seek(root_offset)
        count,=struct.unpack('<H',f.read(2))
        entries={}
        for _ in range(count):
            entry=f.read(12)
            key,=struct.unpack('<H',entry[:2])
            if key not in remove:entries[key]=entry
        next_ifd=f.read(4)
        f.seek(0,2)
        if f.tell()&1:f.write(b'\0')
        for key,t in write.items():
            entries[key]=_profile_entry(f,key,t)
        offset=f.tell()
        f.write(struct.pack('<H',len(entries)))
        for k in sorted(entries):f.write(entries[k])
        f.write(next_ifd)
        f.seek(4)
        f.write(struct.pack('<I',offset))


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
    profile:raw_profile.Profile=None

    @property
    def baseline_ev(self):
        return float(raw_profile.values(self.profile.tags,50730,0)[0]) if self.profile else 0.

    def display_matrix(self,m9=False):
        matrix=self.matrix
        if m9 and self.baseline_ev:
            tags={k:t for k,t in self.profile.tags.items() if k!=50730}
            matrix=(raw_profile.working_matrix(tags)[0] if self.profile.display is not None
                    else raw_profile.fixed_matrix(tags,baseline=False))
        return matrix

    def display(self,x=None,limit=0,*,m9=False,truncate=False):
        v=self.linear if x is None else x
        if limit:v=resize(v,size(v.shape,limit))
        matrix=self.display_matrix(m9)
        return encode(cv2.transform(v,matrix) if matrix is not None else v,truncate=truncate)

    def save(self,out,linear,progress=lambda _:None,*,jpeg_quality=DEFAULT_JPEG_QUALITY,truncate=False):
        out=Path(out).absolute()
        if out.resolve()==self.path.resolve():raise ValueError('请另存为新文件，原片受保护。')
        if out.suffix.lower()=='.dng':
            if not self.template:raise ValueError('只有 RAW 可以导出 DNG。')
            return self.save_dng(out,linear,progress)
        if out.suffix.lower() not in ('.jpg','.jpeg','.png'):raise ValueError('请使用 JPEG、PNG 或 DNG 扩展名。')
        tmp=out.with_name('.'+uuid.uuid4().hex+out.suffix)
        try:
            profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            rgb=self.display(linear,truncate=truncate)
            if out.suffix.lower()=='.png':
                Image.fromarray(rgb).save(tmp,'PNG',icc_profile=profile)
            else:
                save_jpeg(tmp,rgb,profile,jpeg_quality)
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
            install_profile(src,self.profile)
            progress('Adobe 正在重建预览和校验值')
            pack=adobe(src,d/'pack',False)
            native=self.profile is not None and self.profile.source!='adc'
            if native:
                install_profile(pack,self.profile)
            progress('逐像素校验新 DNG')
            with tf.TiffFile(pack) as t:
                root,raw=main_image(t)
                actual=raw.asarray()
                if actual.shape!=expected.shape or not np.array_equal(expected,actual):
                    raise ValueError('压缩后像素不一致，未保存。')
                if native:
                    used=raw_profile.resolve(pack,pack,root,raw)
                    if used.source=='adc' or not np.array_equal(used.fixed,self.profile.fixed) or not np.array_equal(used.display,self.profile.display):
                        raise ValueError('导出 DNG 丢失了原机矩阵，未保存。')
                    color={k:v for k,v in color.items() if k in (50708,274)}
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
            x,ori,black,white=adobe_input.samples(root,raw)
            info=exif_info(tag(root,34665,{}))
            profile=raw_profile.resolve(path,template,root,raw)
            info.update(matrix_source=profile.source,matrix_detail=profile.detail)
            print('RAW matrix',profile.detail,flush=True)
            # Never pre-balance the sensor samples. The preview transform is
            # separate from the fixed basis used by the target cameras.
            preview=profile.display if profile.display is not None else profile.fixed
            return Photo(path,x,info,template,preview,ori,black,white,tmp,profile)
    except Exception:
        tmp.cleanup()
        raise
