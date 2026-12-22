package com.prismraw.camera;

import android.app.Activity;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.os.Looper;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.File;
import java.io.FileOutputStream;
import java.lang.reflect.Constructor;
import java.lang.reflect.Method;

/** Exercise the packaged DEX & JNI entry points on synthetic data without opening a gallery. */
public final class OfflineCheck {
    static class Host extends Activity {
        Host(Context context){
            super();
            attachBaseContext(context);
        }
        @Override public android.content.res.Resources.Theme getTheme(){
            return getBaseContext().getTheme();
        }
    }
    static void toolbar() throws Exception {
        Class<?> at=Class.forName("android.app.ActivityThread");
        Constructor<?> ctor=at.getDeclaredConstructor();
        ctor.setAccessible(true);
        Context c=(Context)at.getMethod("getSystemContext").invoke(ctor.newInstance());
        if(android.graphics.Typeface.DEFAULT==null){
            Method load=android.graphics.Typeface.class.getDeclaredMethod("loadPreinstalledSystemFontMap");
            load.setAccessible(true);load.invoke(null);
        }
        Host h=new Host(c);
        LinearLayout row=new LinearLayout(h);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.addView(GfmEditor.make(h,"JTL 显影",14,GfmEditor.FG,GfmEditor.BASE));
        GfmEditor.attach(h,row);
        row.measure(View.MeasureSpec.makeMeasureSpec(GfmEditor.dp(h,320),View.MeasureSpec.EXACTLY),
                    View.MeasureSpec.makeMeasureSpec(GfmEditor.dp(h,52),View.MeasureSpec.AT_MOST));
        row.layout(0,0,row.getMeasuredWidth(),row.getMeasuredHeight());
        TextView entry=(TextView)row.getChildAt(1);
        if(!entry.hasOnClickListeners() || entry.getLineCount()!=1 || entry.getRight()>row.getWidth())throw new AssertionError("toolbar");
        System.out.println(entry.getText()+" "+entry.getWidth()+"x"+entry.getHeight());
        Bitmap bitmap=Bitmap.createBitmap(row.getWidth(),row.getHeight(),Bitmap.Config.ARGB_8888);
        row.draw(new Canvas(bitmap));
        try(FileOutputStream f=new FileOutputStream("bar.png")){bitmap.compress(Bitmap.CompressFormat.PNG,100,f);}
    }
    public static void main(String[] args)throws Exception {
        Thread.setDefaultUncaughtExceptionHandler((t,e)->{e.printStackTrace();System.exit(1);});
        Looper.prepareMainLooper();
        System.load(new File(args[0],"libgfmlens.so").getAbsolutePath());
        long ptr=GfmEditor.read("scene.layers");
        float z=GfmEditor.depth(ptr,.5f,.5f);
        if(!(z>0&&z<2000))throw new AssertionError("anchor");
        int w=1536,h=1152;
        int[] in=new int[w*h],a=new int[w*h],b=new int[w*h];
        for(int i=0;i<in.length;i++)in[i]=0xff000000+0x010101*(((i%w/7+i/w/11)%2)*190+25);
        float[] params={z,z,0,8.71f,35,1.67f,.27f,Float.parseFloat(args[2])};
        int offset=Integer.parseInt(args[1]);
        GfmEditor.render(ptr,"pupils.bin",offset,in,a,w,h,params,24);
        params[1]+=.01f;
        GfmEditor.render(ptr,"pupils.bin",offset,in,b,w,h,params,24);
        GfmEditor.free(ptr);
        if(java.util.Arrays.equals(in,a)||java.util.Arrays.equals(a,b))throw new AssertionError("focus");
        System.out.println("JNI focus OK "+z+" to "+params[1]);
        toolbar();
        System.out.println("PASS");System.exit(0);
    }
}
