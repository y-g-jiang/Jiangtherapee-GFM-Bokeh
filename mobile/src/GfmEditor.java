package com.prismraw.camera;

import android.app.*;
import android.content.*;
import android.content.res.ColorStateList;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.*;
import android.provider.MediaStore;
import android.view.*;
import android.widget.*;
import org.json.*;
import java.io.*;

import java.security.MessageDigest;
import java.util.*;
import java.util.concurrent.*;
import java.util.zip.*;

/** Gallery integration. No photo access before an explicit system picker selection. */
public final class GfmEditor {
    private static final int PHOTO=0x672,WEIGHTS=0x673;
    static final int BG=0xff15191b, BASE=0xff252b2e, LIME=0xffc8eb91,FG=0xffeef2f2,MUTED=0xffa4afb5;
    static final ExecutorService queue=Executors.newSingleThreadExecutor();
    static final WeakHashMap<Activity,GfmEditor> editors=new WeakHashMap<>();
    static volatile boolean loaded;
    static native long read(String path);
    static native void free(long f);
    static native float depth(long f,float x,float y);
    static native void render(long f,String profiles,int offset,int[] in,int[] out,int w,int h,float[] options,int taps);
    final Activity host;
    final Dialog dialog;
    final File base,dir,libs;
    final Handler handler=new Handler(Looper.getMainLooper());
    TextView status,lens,focus,save,modeButton,aperture;
    SeekBar slider;
    ImageView image;
    View finder;
    JSONArray profiles,selected;
    Bitmap original,preview,after;
    volatile boolean closed,busy;
    volatile java.lang.Process worker;
    long scene;
    int mode=2;
    volatile int revision;
    float anchor=1,target=1,fl=8.71f,eq=35,sourceN=1.7f,n=0,cut=.27f;
    float fx=.5f,fy=.5f,ax=.5f,ay=.5f;
    boolean guessed;
    public static void attach(Activity a,LinearLayout bar){
        TextView t=make(a,"景深实验室",14,0xff172118,LIME);
        LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(-2,dp(a,42));
        p.leftMargin=dp(a,9);bar.addView(t,p);
        t.setOnClickListener(v->{
            try{new GfmEditor(a).show();}
            catch(Exception e){Toast.makeText(a,"无法打开景深实验室  "+e.getMessage(),Toast.LENGTH_LONG).show();}
        });
    }
    public static void result(Activity a,int request,int result,Intent data){
        if(request!=PHOTO&&request!=WEIGHTS)return;
        GfmEditor editor=editors.get(a);
        if(editor==null||editor.closed||result!=Activity.RESULT_OK||data==null||data.getData()==null)return;
        if(request==PHOTO)editor.open(data.getData());else editor.importPack(data.getData());
    }
    static int dp(Context a,float x){return Math.round(a.getResources().getDisplayMetrics().density*x);}
    int d(float x){return dp(host,x);}
    static TextView make(Context a,String title,int size,int color,int bg){
        TextView t=new TextView(a);t.setText(title);t.setTextSize(size);t.setTextColor(color);
        t.setGravity(Gravity.CENTER);t.setPadding(dp(a,10),dp(a,7),dp(a,10),dp(a,7));
        if(bg!=0){
            GradientDrawable g=new GradientDrawable();g.setColor(bg);g.setCornerRadius(dp(a,12));
            t.setBackground(g);
        }
        return t;
    }
    TextView btn(String title,View.OnClickListener l){
        TextView t=make(host,title,14,FG,BASE);t.setOnClickListener(l);t.setMinHeight(d(43));return t;
    }
    LinearLayout row(LinearLayout root,View... views){
        LinearLayout l=new LinearLayout(host);
        l.setOrientation(LinearLayout.HORIZONTAL);l.setGravity(Gravity.CENTER_VERTICAL);
        for(View v:views){
            LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(0,-2,1);
            p.setMargins(d(3),d(3),d(3),d(3));l.addView(v,p);
        }
        root.addView(l,new LinearLayout.LayoutParams(-1,-2));return l;
    }
    GfmEditor(Activity a) throws Exception{
        host=a;
        base=new File(a.getFilesDir(),"gfm-1");
        libs=new File(base,"cpu");dir=new File(base,"sharp");
        if((!dir.isDirectory()&&!dir.mkdirs())||(!libs.isDirectory()&&!libs.mkdirs()))throw new IOException("无法创建工作目录");
        dialog=new Dialog(a,android.R.style.Theme_Material_NoActionBar);
        profiles=new JSONArray(text("lenses.json"));
        String prev=a.getSharedPreferences("gfm",0).getString("lens","leica-apo-summicron-m-35mm-f2-asph");
        for(int i=0;i<profiles.length();++i){
            JSONArray row=profiles.getJSONArray(i);
            if(prev.equals(row.getString(0)))selected=row;
        }
        if(selected==null)selected=profiles.getJSONArray(0);
    }
    void show(){
        editors.put(host,this);
        LinearLayout root=new LinearLayout(host);root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(BG);root.setPadding(d(12),d(8),d(12),d(10));
        root.setOnApplyWindowInsetsListener((v,in)->{
            v.setPadding(d(12),d(8)+in.getSystemWindowInsetTop(),d(12),d(10)+in.getSystemWindowInsetBottom());return in;
        });
        TextView close=btn("返回",v->dialog.dismiss());
        TextView title=make(host,"景深实验室",16,FG,0);title.setTypeface(Typeface.DEFAULT_BOLD);
        save=make(host,"保存副本",14,0xff172118,LIME);save.setMinHeight(d(43));save.setOnClickListener(v->save());
        row(root,close,title,save);
        FrameLayout stage=new FrameLayout(host);stage.setBackgroundColor(0xff101314);
        root.addView(stage,new LinearLayout.LayoutParams(-1,0,1));
        image=new ImageView(host);image.setScaleType(ImageView.ScaleType.FIT_CENTER);
        stage.addView(image,new FrameLayout.LayoutParams(-1,-1));
        GradientDrawable dot=new GradientDrawable();dot.setShape(GradientDrawable.OVAL);dot.setStroke(d(1.4f),LIME);
        finder=new View(host);finder.setBackground(dot);finder.setVisibility(View.INVISIBLE);
        stage.addView(finder,new FrameLayout.LayoutParams(d(28),d(28)));
        image.setOnTouchListener((v,event)->{
            if(event.getAction()==MotionEvent.ACTION_UP&&scene!=0&&!busy){
                float[] p={event.getX(),event.getY()};Matrix inv=new Matrix();
                if(image.getImageMatrix().invert(inv)){
                    inv.mapPoints(p);p[0]/=image.getDrawable().getIntrinsicWidth();p[1]/=image.getDrawable().getIntrinsicHeight();
                    if(p[0]>=0&&p[0]<1&&p[1]>=0&&p[1]<1){
                        fx=p[0];fy=p[1];target=depth(scene,fx,fy);schedule();
                    }
                }
            }
            return true;
        });
        status=make(host,"",12,MUTED,0);status.setMaxLines(2);root.addView(status);
        LinearLayout panel=new LinearLayout(host);panel.setOrientation(LinearLayout.VERTICAL);
        ScrollView scroll=new ScrollView(host);scroll.setFillViewport(true);scroll.addView(panel);
        root.addView(scroll,new LinearLayout.LayoutParams(-1,Math.min(d(300),host.getResources().getDisplayMetrics().heightPixels/2)));
        lens=btn("",v->chooseLens());lens.setMaxLines(2);row(panel,lens);
        aperture=make(host,"",14,LIME,0);slider=new SeekBar(host);slider.setMax(100);
        slider.setProgressTintList(ColorStateList.valueOf(LIME));slider.setThumbTintList(ColorStateList.valueOf(LIME));
        slider.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener(){
            public void onProgressChanged(SeekBar b,int val,boolean user){
                double max=selected.length()>6?2.:selected.optDouble(4);
                n=val==0?0:(float)(max*Math.pow(22/max,val/100.0));
                labels();if(user)schedule();
            }
            public void onStartTrackingTouch(SeekBar b){}
            public void onStopTrackingTouch(SeekBar b){}
        });
        LinearLayout knobs=row(panel,aperture,slider);((LinearLayout.LayoutParams)slider.getLayoutParams()).weight=2;
        focus=btn("原焦面",v->{if(!busy){target=anchor;fx=ax;fy=ay;schedule();}});focus.setTextColor(LIME);
        focus.setOnLongClickListener(v->{if(!busy&&scene!=0){anchor=target;ax=fx;ay=fy;schedule();}return true;});
        row(panel,btn("←  近一点",v->{if(!busy&&scene!=0){target+=.01f;schedule();}}),focus,
             btn("远一点  →",v->{if(!busy&&scene!=0){target=Math.max(.01f,target-.01f);schedule();}}));
        TextView compare=btn("按住对比",v->{});
        compare.setOnTouchListener((v,e)->{
            if(preview!=null&&after!=null){
                boolean down=e.getAction()!=MotionEvent.ACTION_UP&&e.getAction()!=MotionEvent.ACTION_CANCEL;
                image.setImageBitmap(down?preview:after);finder.setVisibility(down?View.INVISIBLE:View.VISIBLE);
            }
            return true;
        });
        row(panel,btn("打开照片",v->pick(PHOTO)),compare,btn("原片参数",v->settings()));
        modeButton=btn("快速 512",v->modes());
        row(panel,modeButton,btn("导入模型包",v->pick(WEIGHTS)));
        dialog.setContentView(root);dialog.setOnDismissListener(d->{
            closed=true;++revision;editors.remove(host);
            java.lang.Process q=worker;if(q!=null)q.destroy();
            long old=scene;scene=0;
            queue.execute(()->{if(old!=0)free(old);clean();});
        });
        dialog.show();labels();status.setText(ready()?"选取照片后点按画面移焦":"首次使用请导入 GFM-SHARP.zip");
    }
    void labels(){
        lens.setText(selected.optString(1)+"   ⌄");
        aperture.setText(String.format(Locale.US,"ƒ / %.2f",Math.max(n,selected.length()>6?2.:selected.optDouble(4))));
        focus.setText(scene!=0?String.format(Locale.US,"≈ %.3f m",1/target):"原焦面");
        save.setAlpha(scene!=0&&!busy?1f:.45f);
        if(scene!=0&&image.getDrawable()!=null){
            float[] p={fx*image.getDrawable().getIntrinsicWidth(),fy*image.getDrawable().getIntrinsicHeight()};
            image.getImageMatrix().mapPoints(p);finder.setX(p[0]-d(14));finder.setY(p[1]-d(14));finder.setVisibility(View.VISIBLE);
        }
    }
    void pick(int code){
        if(busy)return;
        if(code==PHOTO&&!ready()){status.setText("先导入本地研究模型包");return;}
        Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE);
        i.setType(code==PHOTO?"image/*":"application/zip");
        if(code==PHOTO)i.putExtra(Intent.EXTRA_MIME_TYPES,new String[]{"image/jpeg","image/png","image/webp"});
        host.startActivityForResult(i,code);
    }
    void chooseLens(){
        if(busy)return;
        ArrayList<String> names=new ArrayList<>();
        for(int i=0;i<profiles.length();i++)names.add(profiles.optJSONArray(i).optString(1));
        LinearLayout col=new LinearLayout(host);col.setOrientation(LinearLayout.VERTICAL);
        EditText input=new EditText(host);input.setHint("搜索镜头或品牌");col.addView(input);
        ListView list=new ListView(host);
        ArrayAdapter<String> adapter=new ArrayAdapter<>(host,android.R.layout.simple_list_item_1,new ArrayList<>(names));list.setAdapter(adapter);
        col.addView(list,new LinearLayout.LayoutParams(-1,d(360)));
        AlertDialog chooser=new AlertDialog.Builder(host).setTitle("目标镜头").setView(col).setNegativeButton("取消",null).show();
        input.addTextChangedListener(new android.text.TextWatcher(){
            public void beforeTextChanged(CharSequence s,int a,int b,int c){}
            public void onTextChanged(CharSequence s,int a,int b,int c){
                String key=s.toString().toLowerCase(Locale.ROOT);
                adapter.setNotifyOnChange(false);adapter.clear();for(String name:names)if(name.toLowerCase(Locale.ROOT).contains(key))adapter.add(name);
                adapter.notifyDataSetChanged();
            }
            public void afterTextChanged(android.text.Editable e){}
        });
        list.setOnItemClickListener((parent,view,index,id)->{
            selected=profiles.optJSONArray(names.indexOf(adapter.getItem(index)));
            host.getSharedPreferences("gfm",0).edit().putString("lens",selected.optString(0)).apply();
            slider.setProgress(0);n=0;labels();chooser.dismiss();schedule();
        });
    }
    void modes(){
        if(busy)return;
        String[] modes={"完整 1536","精细 768","快速 512"};
        new AlertDialog.Builder(host).setTitle("高斯预测分辨率").setSingleChoiceItems(modes,mode,(d,i)->{
            d.dismiss();if(mode==i)return;mode=i;modeButton.setText(modes[i]);if(original!=null)analyze();
        }).setMessage(null).show();
    }
    void settings(){
        if(busy)return;
        float[] values={fl,eq,sourceN,cut};String[] keys={"实际焦距 mm","等效焦距 mm","拍摄光圈 ƒ /","边角瞳孔截切  0 – 0.85"};
        EditText[] fields=new EditText[4];LinearLayout p=new LinearLayout(host);p.setOrientation(LinearLayout.VERTICAL);
        for(int i=0;i<4;i++){
            TextView key=new TextView(host);key.setText(keys[i]);p.addView(key);fields[i]=new EditText(host);
            fields[i].setText(Float.toString(values[i]));fields[i].setInputType(8194);p.addView(fields[i]);
        }
        p.setPadding(d(20),d(8),d(20),0);
        new AlertDialog.Builder(host).setTitle(guessed?"原片参数 · 含估计值":"原片参数").setView(p)
            .setNegativeButton("取消",null).setPositiveButton("应用",(dialog,which)->{
                try{
                    for(int i=0;i<4;i++)values[i]=Float.parseFloat(fields[i].getText().toString());
                    if(!(values[0]>=.5&&values[0]<=4000&&values[1]>=1&&values[1]<=4000&&values[2]>=.4&&values[2]<=128&&values[3]>=0&&values[3]<=.85))throw new Exception();
                    boolean changed=eq!=values[1];fl=values[0];eq=values[1];sourceN=values[2];cut=values[3];guessed=false;
                    if(changed&&original!=null)analyze();else schedule();
                }catch(Exception e){status.setText("参数超出范围，请检查后重试");}
            }).show();
    }
    String text(String name)throws Exception{
        try(InputStream in=host.getAssets().open("gfm/"+name);ByteArrayOutputStream o=new ByteArrayOutputStream()){
            copy(in,o,4000000L,null);return o.toString("UTF-8");
        }
    }
    long copy(InputStream i,OutputStream o,long max,MessageDigest md)throws IOException{
        byte[] b=new byte[256*1024];long total=0;int m;
        while((m=i.read(b))!=-1){
            if(closed)throw new InterruptedIOException();
            total+=m;if(total>max)throw new IOException("文件超出预期大小");
            if(md!=null)md.update(b,0,m);o.write(b,0,m);
        }
        return total;
    }
    boolean ready(){return new File(dir,"ready").isFile();}
    void importPack(Uri uri){
        if(busy)return;
        busy=true;labels();status.setText("正在校验模型包");
        queue.execute(()->{
            try{
                JSONObject expected=new JSONObject(text("graphs.json"));
                if(base.getUsableSpace()<4800000000L)throw new IOException("请留出 4.8 GB 空间");
                File scratch=new File(base,"import");
                if(!scratch.isDirectory()&&!scratch.mkdirs())throw new IOException("无法导入");
                Set<String> files=new HashSet<>();
                try(ZipInputStream in=new ZipInputStream(new BufferedInputStream(host.getContentResolver().openInputStream(uri)))){
                    ZipEntry z;
                    while((z=in.getNextEntry())!=null){
                        String key=z.getName();
                        if(!expected.has(key)||!files.add(key))throw new IOException("模型包版本不匹配");
                        progress("校验模型   "+files.size()+" / "+expected.length());
                        JSONArray spec=expected.getJSONArray(key);
                        File dest=new File(scratch,key);
                        MessageDigest md=MessageDigest.getInstance("SHA-256");
                        try(OutputStream out=new FileOutputStream(dest)){
                            if(copy(in,out,spec.getLong(0),md)!=spec.getLong(0))throw new IOException("模型不完整");
                        }
                        StringBuilder h=new StringBuilder();
                        for(byte q:md.digest())h.append(String.format(Locale.ROOT,"%02x",q&255));
                        if(!h.toString().equals(spec.getString(1)))throw new IOException("模型校验不一致  "+key);
                    }
                }
                if(files.size()!=expected.length())throw new IOException("缺少模型");
                new File(dir,"ready").delete();
                for(String name:files){
                    File dst=new File(dir,name);
                    new File(dir,name.replace(".onnx","_ctx.onnx")).delete();
                    if(!new File(scratch,name).renameTo(dst))throw new IOException("模型移动失败");
                }
                if(!new File(dir,"ready").createNewFile())throw new IOException("无法写入状态");
                progress("模型已就绪，首次照片需准备加速缓存");
                host.runOnUiThread(()->{busy=false;labels();});
            }catch(Exception e){error(e);}
            finally{
                File scratch=new File(base,"import");
                File[] leftovers=scratch.listFiles();if(leftovers!=null)for(File f:leftovers)if(f.isFile())f.delete();
                scratch.delete();
            }
        });
    }
    void progress(String msg){host.runOnUiThread(()->{if(!closed)status.setText(msg);});}
    void error(Throwable e){host.runOnUiThread(()->{
        busy=false;if(closed)return;
        labels();String msg=e.getMessage();if(msg==null)msg=e.getClass().getSimpleName();
        status.setText("未完成   "+msg.substring(0,Math.min(msg.length(),160)));
    });}
    void open(Uri uri){
        busy=true;++revision;labels();status.setText("读取照片");
        queue.execute(()->{
            try{
                ExifInterface ex;
                try(InputStream in=host.getContentResolver().openInputStream(uri)){ex=new ExifInterface(in);}
                ImageDecoder.Source src=ImageDecoder.createSource(host.getContentResolver(),uri);
                Bitmap bitmap=ImageDecoder.decodeBitmap(src,(decoder,info,source)->{
                    decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                    decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB));
                    int w=info.getSize().getWidth(),h=info.getSize().getHeight();
                    if((long)w*h>20000000)throw new IllegalArgumentException("请先缩小到 2000 万像素以内");
                });
                double f=ex.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH,0);
                double equivalent=ex.getAttributeDouble("FocalLengthIn35mmFilm",0);
                double aperture=ex.getAttributeDouble(ExifInterface.TAG_F_NUMBER,0);
                host.runOnUiThread(()->{
                    if(closed)return;
                    original=bitmap;guessed=!(f>0&&equivalent>0&&aperture>0);
                    fl=f>0?(float)f:8.71f;eq=equivalent>0?(float)equivalent:35;sourceN=aperture>0?(float)aperture:1.7f;
                    analyze();
                });
            }catch(Exception|OutOfMemoryError e){error(e);}
        });
    }
    void clean(){
        new File(dir,"scene.rgb").delete();new File(dir,"scene.layers").delete();
    }
    void extract(String name,File out)throws Exception{
        File temp=new File(out.getParentFile(),out.getName()+".part");
        try(InputStream in=host.getAssets().open("gfm/"+name);OutputStream os=new FileOutputStream(temp)){
            copy(in,os,160000000,null);
        }
        if(!temp.renameTo(out))throw new IOException("写入资源失败");
    }
    void prepare()throws Exception{
        if(!loaded){System.loadLibrary("gfmlens");loaded=true;}
        File marker=new File(libs,"v1243b");
        if(!marker.exists()){
            for(String key:new String[]{"libonnxruntime.so","libQnnSystem.so","libQnnHtp.so","libQnnHtpPrepare.so",
                "libQnnHtpV75Stub.so","libQnnHtpV75Skel.so","libQnnHtpV81Stub.so","libQnnHtpV81Skel.so"}){
                extract("rt/"+key,new File(libs,key));
            }
            extract("pupils.bin",new File(base,"pupils.bin"));
            marker.createNewFile();
        }
    }
    void analyze(){
        busy=true;++revision;long prev=scene;scene=0;labels();
        finder.setVisibility(View.INVISIBLE);status.setText("准备高斯模型…");
        Bitmap input=original;int w=input.getWidth(),h=input.getHeight();
        double m=Math.min(1,1080.0/Math.max(w,h));
        preview=Bitmap.createScaledBitmap(input,Math.max(1,(int)(w*m)),Math.max(1,(int)(h*m)),true);
        image.setImageBitmap(preview);after=null;
        queue.execute(()->{
            try{
                if(prev!=0)free(prev);
                clean();prepare();
                Bitmap img=Bitmap.createScaledBitmap(input,1536,1536,true);
                int[] row=new int[1536];byte[] data=new byte[1536*3];
                try(OutputStream out=new BufferedOutputStream(new FileOutputStream(new File(dir,"scene.rgb")))){
                    for(int j=0;j<1536;j++){
                        img.getPixels(row,0,1536,0,j,1536,1);
                        for(int i=0;i<1536;i++){
                            data[3*i]=(byte)(row[i]>>16);data[3*i+1]=(byte)(row[i]>>8);data[3*i+2]=(byte)row[i];
                        }
                        out.write(data);
                    }
                }
                if(img!=input)img.recycle();
                if(closed)return;
                String lib=libs.getAbsolutePath();
                int longest=mode==2?960:mode==1?1344:1920;
                float factor=longest/(float)Math.max(w,h);
                String chip=Build.VERSION.SDK_INT>=31?Build.SOC_MODEL.toUpperCase(Locale.ROOT):"";
                boolean qnn=chip.contains("8650")||chip.contains("8850");
                ProcessBuilder b=new ProcessBuilder(host.getApplicationInfo().nativeLibraryDir+"/libgfmworker.so",
                    ""+mode,""+eq,""+Math.max(1,Math.round(w*factor)),""+Math.max(1,Math.round(h*factor)),qnn?"1":"0",lib);
                b.directory(dir);b.redirectErrorStream(true);
                b.environment().put("LD_LIBRARY_PATH",lib+":/system/lib64");
                b.environment().put("ADSP_LIBRARY_PATH",lib+";/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp");
                b.environment().put("TMPDIR",dir.getAbsolutePath());
                String last="";
                worker=b.start();
                if(closed)worker.destroy();
                try(BufferedReader br=new BufferedReader(new InputStreamReader(worker.getInputStream()))){
                    String l;
                    while((l=br.readLine())!=null){
                        last=l;
                        if(l.contains("…")||l.equals("raster"))progress((qnn?"HTP":"CPU")+"   ·   "+(l.equals("raster")?"投影高斯":l));
                    }
                }
                int code=worker.waitFor();worker=null;
                if(code!=0)throw new IOException("高斯计算退出 "+code+"   "+last);
                long f=read(new File(dir,"scene.layers").getAbsolutePath());
                host.runOnUiThread(()->{
                    if(closed){free(f);return;}
                    busy=false;scene=f;fx=fy=ax=ay=.5f;anchor=target=depth(f,fx,fy);schedule();
                });
            }catch(Exception|OutOfMemoryError e){error(e);}
            finally{clean();}
        });
    }
    Bitmap paint(Bitmap b,long f,int offset,float[] options,int taps){
        int w=b.getWidth(),h=b.getHeight();int[] in=new int[w*h],out=new int[w*h];
        b.getPixels(in,0,w,0,0,w,h);
        render(f,new File(base,"pupils.bin").getAbsolutePath(),offset,in,out,w,h,options,taps);
        return Bitmap.createBitmap(out,w,h,Bitmap.Config.ARGB_8888);
    }
    float[] options(){return new float[]{anchor,target,n,fl,eq,sourceN,cut,(float)selected.optInt(6,0)};}
    void schedule(){
        if(busy||scene==0||closed)return;
        labels();int token=++revision;long ptr=scene;
        int offset=selected.optInt(2);float[] o=options();Bitmap src=preview;
        handler.postDelayed(()->{
            if(token!=revision||closed)return;
            queue.execute(()->{
                if(token!=revision||closed)return;
                try{
                    Bitmap r=paint(src,ptr,offset,o,20);
                    host.runOnUiThread(()->{
                        if(token!=revision||closed){r.recycle();return;}
                        after=r;image.setImageBitmap(r);labels();
                        status.setText((guessed?"参数含估计值  ·  ":"")+(selected.optBoolean(5)?"外场已收窄  ·  ":selected.length()>6?(o[1]<=1.639f&&o[1]>=.001f?"35 AA 近摄光线表  ·  ":"近摄范围外  ·  "):"")+"点按移焦，长按距离设原焦面");
                    });
                }catch(Exception|OutOfMemoryError e){error(e);}
            });
        },100);
    }
    void save(){
        if(busy||scene==0||closed)return;
        busy=true;labels();status.setText("正在渲染原尺寸");
        long ptr=scene;int offset=selected.optInt(2);float[] o=options();
        queue.execute(()->{
            Uri item=null;ContentResolver resolver=host.getContentResolver();
            try{
                Bitmap result=paint(original,ptr,offset,o,24);
                if(closed)return;
                ContentValues meta=new ContentValues();meta.put(MediaStore.Images.Media.DISPLAY_NAME,"JCam_GFM_"+System.currentTimeMillis()+".jpg");
                meta.put(MediaStore.Images.Media.MIME_TYPE,"image/jpeg");meta.put(MediaStore.Images.Media.RELATIVE_PATH,"Pictures/JCam");
                meta.put(MediaStore.Images.Media.IS_PENDING,1);
                item=resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI,meta);
                if(item==null)throw new IOException("未能创建副本");
                try(OutputStream out=resolver.openOutputStream(item)){
                    if(out==null||!result.compress(Bitmap.CompressFormat.JPEG,97,out))throw new IOException("编码失败");
                }
                result.recycle();meta.clear();meta.put(MediaStore.Images.Media.IS_PENDING,0);
                if(resolver.update(item,meta,null,null)!=1)throw new IOException("写入相册失败");
                item=null;
                host.runOnUiThread(()->{busy=false;labels();status.setText("已保存副本    Pictures / JCam");});
            }catch(Exception|OutOfMemoryError e){error(e);}
            finally{if(item!=null)resolver.delete(item,null,null);}
        });
    }
}
