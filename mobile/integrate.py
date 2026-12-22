"""Build an isolated experimental APK from a user-owned JCam 11.3 APK.
This project does not distribute JCam, Android SDK, ORT, QNN or model binaries.
"""
import argparse,hashlib,os,shutil,struct,subprocess,sys,zipfile,copy
from pathlib import Path
SRC=Path(__file__).resolve().parent
CAM='smali/com/prismraw/camera'
def run(*args):
    r=subprocess.run(list(map(str,args)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(r.stdout.decode('utf8',errors='replace')[-1800:])
    return r.stdout.decode('utf8',errors='replace')

def manifest(src,old='11.3',version=82):
    buf=bytearray(src)
    def replace(old,new):
        b=(old+'\0').encode('utf-16le')
        a=(new+'\0').encode('utf-16le')
        if len(a)!=len(b) or buf.count(b)!=1:raise RuntimeError('Unexpected AndroidManifest string '+old)
        buf[:]=buf.replace(b,a)
    replace('com.jcam.camera.beta','com.jcam.camera.gfmt')
    replace('JCam '+old,'JCam GFM1')
    replace(old,'11.4')
    ids=[];index=8;changed=0
    while index<len(buf):
        kind,h,n=struct.unpack_from('<HHI',buf,index)
        if not 8<=h<=n<=len(buf)-index:raise ValueError('manifest chunk')
        if kind==384:ids=struct.unpack_from('<%dI'%((n-h)//4),buf,index+h)
        if kind==258:
            start,size,num=struct.unpack_from('<HHH',buf,index+h+8)
            for j in range(num):
                pos=index+h+start+size*j
                name=struct.unpack_from('<I',buf,pos+4)[0]
                if name<len(ids) and ids[name]==0x0101021b:
                    if struct.unpack_from('<I',buf,pos+16)[0]!=version:raise ValueError('Expected JCam 11.3')
                    struct.pack_into('<I',buf,pos+16,83);changed+=1
        index+=n
    if changed!=1:raise ValueError('versionCode')
    return bytes(buf)

def hook(text):
    owner='Lcom/prismraw/camera/GfmEditor;'
    if owner in text:raise ValueError('already integrated')
    def inject(s,name,match,code):
        x=s.index(name);y=s.index('.end method',x)
        region=s[x:y]
        if region.count(match)!=1:raise ValueError('Unexpected JCam method '+name)
        return s[:x]+region.replace(match,match+'\n\n    '+code)+s[y:]
    s=inject(text,'.method private renderDevelop()V',
        'invoke-virtual {v2, v0, v1}, Landroid/widget/LinearLayout;->addView(Landroid/view/View;Landroid/view/ViewGroup$LayoutParams;)V',
        'invoke-static {p0, v2}, '+owner+'->attach(Landroid/app/Activity;Landroid/widget/LinearLayout;)V')
    return inject(s,'.method protected onActivityResult(',
        'invoke-super {p0, p1, p2, p3}, Landroid/app/Activity;->onActivityResult(IILandroid/content/Intent;)V',
        'invoke-static {p0, p1, p2, p3}, '+owner+'->result(Landroid/app/Activity;IILandroid/content/Intent;)V')

def build(a):
    w=a.work
    if w.exists() and any(w.iterdir()):
        raise FileExistsError('Choose an empty build directory to avoid overwriting a previous build')
    w.mkdir(exist_ok=True,parents=True)
    java=[a.jdk/'java.exe','-Djava.io.tmpdir='+str(w),'-XX:ActiveProcessorCount=4','-Xmx768m']
    apktool=[*java,'-jar',a.apktool]
    def decode(file,to):run(*apktool,'d','-f','-r','--no-assets','-p',w/'fw','-o',w/to,file)
    with zipfile.ZipFile(a.apk) as base:
        xml=manifest(base.read('AndroidManifest.xml'))
        with zipfile.ZipFile(w/'mini.apk','w') as z:
            for n in ('classes.dex','AndroidManifest.xml','resources.arsc'):z.writestr(n,base.read(n))
        decode(w/'mini.apk','decoded')
        folder=w/'decoded'/CAM
        gallery=folder/'GalleryActivity.smali'
        gallery.write_text(hook(gallery.read_text('utf8')),encoding='utf8')
        cls=w/'classes';cls.mkdir(exist_ok=True)
        run(a.jdk/'javac.exe','-J-Djava.io.tmpdir='+str(w),'-encoding','UTF-8','-source','8','-target','8','-cp',a.platform,'-d',cls,SRC/'src/GfmEditor.java')
        run(*java,'-cp',a.tools/'lib/d8.jar','com.android.tools.r8.D8','--min-api','29','--lib',a.platform,'--output',w/'new.jar',*cls.rglob('GfmEditor*.class'))
        with zipfile.ZipFile(w/'new.jar') as z,zipfile.ZipFile(w/'new.apk','w') as q:
            q.writestr('classes.dex',z.read('classes.dex'))
        decode(w/'new.apk','addon')
        for f in (w/'addon'/CAM).glob('GfmEditor*.smali'):shutil.copyfile(f,folder/f.name)
        run(*apktool,'b','-f','-p',w/'fw','-o',w/'integrated.apk',w/'decoded')
        decode(w/'integrated.apk','verify')
        verified=(w/'verify'/CAM/'GalleryActivity.smali').read_text('utf8')
        assert verified.count('GfmEditor;->attach(')==verified.count('GfmEditor;->result(')==1
        assert (w/'verify'/CAM/'GfmEditor.smali').exists()
        with zipfile.ZipFile(w/'integrated.apk') as z:dex=z.read('classes.dex')
        print('Gallery hooks and DEX verified',flush=True)
        with zipfile.ZipFile(w/'raw.apk','w',compression=8,compresslevel=1) as out:
            for i in base.infolist():
                if i.filename.startswith('META-INF/') and i.filename.endswith(('.RSA','.SF','.DSA','.MF','.EC')):continue
                info=copy.copy(i);info.extra=b''
                if i.filename=='classes.dex':out.writestr(info,dex)
                elif i.filename=='AndroidManifest.xml':out.writestr(info,xml)
                else:
                    with base.open(i) as src,out.open(info,'w') as dst:shutil.copyfileobj(src,dst,1<<20)
            for name in ['libgfmworker.so','libgfmlens.so']:out.write(a.bundle/name,'lib/arm64-v8a/'+name)
            for name in ['lenses.json','pupils.bin','graphs.json']:out.write(a.bundle/'assets'/name,'assets/gfm/'+name)
            for k in ['onnxruntime','QnnSystem','QnnHtp','QnnHtpPrepare','QnnHtpV75Skel','QnnHtpV75Stub','QnnHtpV81Skel','QnnHtpV81Stub']:
                name='lib'+k+'.so'
                out.write(a.rt/name,'assets/gfm/rt/'+name)
    run(a.tools/'zipalign.exe','-f','-P','16','4',w/'raw.apk',w/'stage.apk')
    # Disposable local test identity. Never open the production key.
    import secrets
    os.environ['GFM_TEMP_KEYPASS']=secrets.token_hex(24)
    key=w/'ephemeral.jks'
    if key.exists():raise RuntimeError('Choose a fresh build folder')
    try:
        run(a.jdk/'keytool.exe','-genkeypair','-storetype','PKCS12','-keystore',key,'-storepass:env','GFM_TEMP_KEYPASS',
            '-alias','lab','-keyalg','RSA','-keysize','3072','-validity','900','-dname','CN=GFM Local Research')
        signer=[*java,'-jar',a.tools/'lib/apksigner.jar']
        result=w/'JCam-GFM-11.4-lab.apk'
        run(*signer,'sign','--ks',key,'--ks-pass','env:GFM_TEMP_KEYPASS','--out',result,w/'stage.apk')
        run(*signer,'verify','--verbose',result)
        run(a.tools/'zipalign.exe','-c','-P','16','4',result)
        with zipfile.ZipFile(result) as z:
            assert z.testzip() is None and z.read('classes.dex')==dex
        print(run(a.tools/'aapt.exe','dump','badging',result).splitlines()[0])
        print(result,hashlib.sha256(result.read_bytes()).hexdigest())
    finally:
        os.environ.pop('GFM_TEMP_KEYPASS',None)
        key.unlink(missing_ok=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('apk','work','jdk','platform','tools','apktool','bundle','rt'):
        ap.add_argument('--'+key,required=True,type=lambda p:Path(p).resolve())
    build(ap.parse_args())
