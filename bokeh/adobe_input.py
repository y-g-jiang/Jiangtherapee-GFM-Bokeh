"""Camera samples only. Never apply a display profile, as-shot WB or exposure."""
from pathlib import Path
import os
import shutil
import struct
import subprocess
import numpy as np
import tifffile as tf


def value(page, key, default=None):
    tag = page.tags.get(key)
    return tag.value if tag is not None else default


def main_page(doc):
    root = doc.pages[0]
    raws = [p for p in [root, *list(root.pages or [])]
            if int(p.photometric) in (32803,34892) and not int(p.subfiletype) & 1]
    if not raws:
        raise ValueError('DNG 内没有可用的 RAW 主图。')
    return root, max(raws, key=lambda p:p.imagewidth * p.imagelength)


def main_image(doc):
    root, raw = main_page(doc)
    if int(raw.photometric)!=34892 or raw.samplesperpixel!=3 or raw.dtype!=np.uint16 or raw.planarconfig!=1:
        raise ValueError('需要三通道 16 位 Linear DNG，当前 RAW 未能可靠转换。')
    return root, raw


def orient(a,n):
    if n in (5,6,7,8): a=a.swapaxes(0,1)
    if n in (2,3,6,7): a=a[:,::-1]
    if n in (3,4,7,8): a=a[::-1]
    return np.ascontiguousarray(a)


def levels(page, key, default):
    t = page.tags.get(key)
    if t is None: return np.array([default],dtype='f')
    x = np.asarray(t.value,dtype='f').ravel()
    if int(t.dtype) in (5,10):
        if np.any(x[1::2]==0): raise ValueError('DNG 电平分母为零。')
        x=x[::2]/x[1::2]
    if len(x) not in (1,3) or not np.all(np.isfinite(x)):
        raise ValueError('不支持此黑白电平重复模式。')
    return x


def samples(root,raw):
    black=levels(raw,50714,0)
    white=levels(raw,50717,65535)
    if np.any(white<=black): raise ValueError('DNG 白电平必须高于黑电平。')
    image=raw.asarray().astype('f')
    image-=black
    image/=white-black
    ori=int(value(root,274,1))
    return orient(image,ori),ori,black,white


def without_vignette(data):
    """Keep the other DNG opcodes byte-for-byte, including their order."""
    count, = struct.unpack_from('>I',data)
    pos=4
    keep=[]
    for _ in range(count):
        op,version,flags,length=struct.unpack_from('>4I',data,pos)
        end=pos+16+length
        if end>len(data):raise ValueError('DNG OpcodeList3 长度无效')
        if op!=3:  # FixVignetteRadial
            keep.append(data[pos:end])
        pos=end
    if pos!=len(data):raise ValueError('DNG OpcodeList3 长度无效')
    if len(keep)==count:return None
    return struct.pack('>I',len(keep))+b''.join(keep)


def wb_mosaic(path,folder):
    """Only the AWB pass gets a private copy with radial correction disabled."""
    if path.suffix.lower()!='.dng':return None
    with tf.TiffFile(path) as doc:
        root,raw=main_page(doc)
        if int(raw.photometric)!=32803:return None
        opcode=raw.tags.get(51022)
        if opcode is None:return None
        filtered=without_vignette(opcode.value)
        if filtered is None:return None
    tmp=folder/path.name
    shutil.copyfile(path,tmp)
    with tf.TiffFile(tmp,mode='r+') as doc:
        main_page(doc)[1].tags[51022].overwrite(filtered)
    return tmp


def nikon_white(limit):
    # Express 15892 in the incoming code scale, never a normalized RGB scale.
    if 2048 <= limit <= 4095: return 3973
    if 4096 <= limit <= 8191: return 7946
    if 8192 <= limit <= 16383: return 15892
    return None


def nikon(root):
    return any(str(value(root,k,'')).strip().upper().startswith('NIKON') for k in (271,272,50708))


def calibrate_mosaic(src,folder):
    """Apply the policy only to an unprocessed CFA. Always edit a private copy."""
    with tf.TiffFile(src) as t:
        root,raw=main_page(t)
        if not nikon(root) or int(raw.photometric)!=32803: return src
        white=raw.tags.get(50717)
        if white is None: raise ValueError('尼康 CFA 缺少 WhiteLevel，无法确定码值范围。')
        old=np.atleast_1d(white.value)
        target=nikon_white(int(old.max()))
        if not target or np.all(old==target): return src
        count=white.count
    folder.mkdir(exist_ok=False,parents=True)
    tmp=folder/src.name
    shutil.copyfile(src,tmp)
    with tf.TiffFile(tmp,mode='r+') as t:
        main_page(t)[1].tags[50717].overwrite(target if count==1 else (target,)*count)
    return tmp


def converter():
    return Path(os.environ.get('JTL_ADC') or os.environ.get('BOKEH_ADC') or
                r'C:\Program Files\Adobe\Adobe DNG Converter\Adobe DNG Converter.exe')


def convert(src,dest,flags,exe):
    if not exe.is_file(): raise FileNotFoundError('请安装 Adobe DNG Converter 或指定转换器路径。')
    dest.mkdir(parents=True,exist_ok=False)
    r=subprocess.run([exe,*flags,'-d',dest,src],capture_output=True,timeout=240,
                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    files=list(dest.glob('*.dng'))
    if r.returncode or len(files)!=1: raise RuntimeError('Adobe DNG Converter 转换失败，请检查格式和版本。')
    return files[0]


def inspect(src):
    if src.suffix.lower()!='.dng': return 'raw'
    with tf.TiffFile(src) as t:
        try: root,raw=main_page(t)
        except ValueError: return 'other'
        if int(raw.photometric)==32803: return 'nikon' if nikon(root) else 'raw'
        if str(value(root,305,'')).startswith('Adobe DNG Converter') and raw.samplesperpixel==3:
            if raw.is_contiguous and not raw.is_tiled and raw.compression==1 and t.byteorder=='<' and not t.is_bigtiff:
                return 'direct'
            return 'packed'
        return 'other'


def linear(src,folder,exe=None,*,layout=False):
    src=Path(src).absolute()
    mode=inspect(src)
    if mode=='direct' or (mode=='packed' and not layout): return src
    exe=exe or converter()
    if src.suffix.lower() in ('.nef','.nrw'):
        src=convert(src,folder/'mosaic',['-u','-p0'],exe)
        mode='nikon'
    if mode=='nikon':
        src=calibrate_mosaic(src,folder/'calibrated')
    return convert(src,folder/'linear',['-u','-l','-p0'],exe)
