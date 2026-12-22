"""Numeric ray bundles for Android. Requires the same pinned Lens Bench checkout."""
from pathlib import Path
import json,sys,subprocess,struct,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bokeh.config import LENSES,ROOT,HOME,NODE
from bokeh.optics import catalog

out=HOME/'mobile'/'assets'
out.mkdir(exist_ok=True,parents=True)
rows=[]
with (out/'pupils.bin').open('wb') as fout:
    proc=subprocess.Popen([NODE,ROOT/'tools/trace.cjs',LENSES,'*','0','96'],stdout=subprocess.PIPE)
    for line in proc.stdout:
        d=json.loads(line)
        assert 'error' not in d,d
        key=d['key']
        entry=catalog()[key]
        row=[key,entry['brand']+'  ·  '+entry['name'],fout.tell(),d['f'],d['n'],any(f['fraction']<1 for f in d['fields'])]
        rows.append(row)
        fout.write(struct.pack('<ff',d['f'],d['n']))
        for f in d['fields']:
            cloud=f['cloud']
            fout.write(struct.pack('<i',len(cloud)))
            for point in cloud:fout.write(struct.pack('<ffff',*point[:4]))
    assert proc.wait()==0 and len(rows)==len(catalog())
(out/'lenses.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
print(len(rows),'lenses',sum(row[-1] for row in rows),'narrowed')
