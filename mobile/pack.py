"""Package only the user's local SHARP export. Keep its manifest inside the APK."""
import hashlib,json,sys,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bokeh.config import HOME
root=HOME/'mobile'
manifest={}
names=['patch'+str(x) for x in [0,4,6,8,12,16,20,24]]+['image'+str(x) for x in [0,4,8,12,16,20,24]]+['quick','fast','tail']
dest=root/'GFM-SHARP.zip'
with zipfile.ZipFile(dest,'w',allowZip64=True) as out:
    for key in names:
        f=root/'graphs'/(key+'.onnx')
        digest=hashlib.sha256()
        with out.open(f.name,'w') as z,f.open('rb') as src:
            while chunk:=src.read(2**20):
                digest.update(chunk)
                z.write(chunk)
        manifest[f.name]=[f.stat().st_size,digest.hexdigest()]
(root/'assets'/'graphs.json').write_text(json.dumps(manifest),encoding='utf8')
with zipfile.ZipFile(dest) as z:assert not z.testzip()
print(dest.name,dest.stat().st_size,len(manifest))
