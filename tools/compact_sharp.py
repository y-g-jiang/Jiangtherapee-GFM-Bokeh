"""Prepare a local SHARP inference copy. Never modify the original."""
from pathlib import Path
import hashlib
import io
import os
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bokeh.config import HOME, WEIGHTS, SHARP_SHA
from bokeh.sharp_scene import _stream, _signature


def build():
    path=HOME/'cache'/'sharp-compact-v1.pt'
    path.parent.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(min(6,torch.get_num_threads()))
    signature=_signature()
    with io.BytesIO() as buf:
        _stream(WEIGHTS,buf,print)
        if hashlib.sha256(buf.getbuffer()).hexdigest()!=SHARP_SHA:
            raise ValueError('Unexpected source checkpoint. Original file unchanged.')
        state=torch.load(buf,map_location='cpu',weights_only=True)
    # Preserve normalization, biases and small matrices. Expand large weights
    # back to FP32 on the device; do not run geometry or optics in half.
    for name,v in state.items():
        if v.dtype==torch.float32 and v.numel()>=65536 and 'weight' in name:
            value=v.half()
            if not torch.isfinite(value).all():raise ArithmeticError(name)
            state[name]=value
    # A normal temporary file on NTFS can fragment into thousands of tiny
    # extents. Preallocate a regular file before sequential writes.
    import uuid
    tmp=path.with_name('sharp-'+uuid.uuid4().hex+'.tmp')
    try:
        with io.BytesIO() as buf:
            torch.save(dict(source=signature,state=state),buf)
            payload=buf.getbuffer()
            with tmp.open('xb',buffering=0) as dst:
                dst.truncate(len(payload))
                for i in range(0,len(payload),16<<20):
                    block=payload[i:i+(16<<20)]
                    if dst.write(block)!=len(block):raise OSError('short write')
                os.fsync(dst.fileno())
                del block
            del payload
        if signature!=_signature():raise RuntimeError('Source changed during conversion')
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
    print(path,path.stat().st_size)


if __name__=='__main__':build()
