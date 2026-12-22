"""Attach finite-distance, green light ray tables for the default 35mm lens.
Uses the same off-axis table integration as the Windows renderer.
"""
from pathlib import Path
import math, json, sys, struct
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bokeh.config import HOME,DEFAULT_LENS
from bokeh.apo import table,bundle

def generate(root):
    rows=json.loads((root/'lenses.json').read_text(encoding='utf8'))
    row=next(r for r in rows if r[0]==DEFAULT_LENS)
    if len(row)>6:
        # Rebuilding must be idempotent. Read the end of the last simple profile.
        with (root/'pupils.bin').open('rb') as f:
            f.seek(rows[-1][2]+8)
            for _ in range(3):f.seek(struct.unpack('<i',f.read(4))[0]*16,1)
            end=f.tell()
        if row[6]!=end:raise ValueError('unexpected index')
    else:end=(root/'pupils.bin').stat().st_size
    q=[.001,.25,.5,.75,1.,1.25,1.44,1.56,1.639]
    aperture=[2.,2.8,4.,5.6,8.,11.,16.,22.]
    part=root/'finite.part'
    with part.open('wb') as fout:
        fout.write(struct.pack('<iiii',len(q),len(aperture),13,384))
        fout.write(np.array(q+aperture,'<f').tobytes())
        for f in q:
            for n in aperture:
                tab,info=table(f,n,16,24,12)
                for v in np.linspace(0.,1.,13):
                    a=bundle(tab,v,384)[1].copy()
                    # Store tangent, radial displacement at focus and their
                    # derivatives with respect to disparity. Units mm and mm/D.
                    a[:,2:4]+=f*a[:,:2]
                    z=a[:,[3,2,1,0,4]]
                    if not np.isfinite(z).all() or abs(z[:,4].sum()-1)>1e-4:raise ValueError('rays')
                    fout.write(z.astype('<f').tobytes())
            print('D',f,flush=True)
    with (root/'pupils.bin').open('r+b') as f:
        f.seek(end)
        f.write(part.read_bytes())
        f.truncate()
    row[6:]=[end]
    (root/'lenses.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
    part.unlink()

if __name__=='__main__':generate(HOME/'mobile'/'assets')
