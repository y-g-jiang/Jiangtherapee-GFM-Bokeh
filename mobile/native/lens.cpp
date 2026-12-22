#define ORT_API_MANUAL_INIT
#include "raster.hpp"
#include "optics.hpp"
#include <jni.h>
using namespace gfm;
static std::string path(JNIEnv* env,jstring str){
    const char* raw=env->GetStringUTFChars(str,nullptr);std::string name(raw);
    env->ReleaseStringUTFChars(str,raw);return name;
}
static void fail(JNIEnv* env,const char* msg){
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),msg);
}
extern "C" JNIEXPORT jlong JNICALL Java_com_prismraw_camera_GfmEditor_read(
 JNIEnv* env,jclass,jstring file){
    try{return (jlong)new Field(readField(path(env,file)));}
    catch(const std::exception& e){fail(env,e.what());return 0;}
}
extern "C" JNIEXPORT void JNICALL Java_com_prismraw_camera_GfmEditor_free(
 JNIEnv*,jclass,jlong ptr){delete (Field*)ptr;}
extern "C" JNIEXPORT jfloat JNICALL Java_com_prismraw_camera_GfmEditor_depth(
 JNIEnv*,jclass,jlong ptr,jfloat x,jfloat y){
    auto f=(Field*)ptr;if(!f)return 1;
    Floats d;
    for(int j=-3;j<=3;++j)for(int i=-3;i<=3;++i){
        auto& a=f->px[clampi(int(y*f->h)+j,f->h)*f->w+clampi(int(x*f->w)+i,f->w)];
        float z=a[a[0]>.38?1:2];
        if(z>.001f && z<100)d.push_back(z);
    }
    if(d.empty())return 1;
    std::sort(d.begin(),d.end());return d[d.size()/2];
}
extern "C" JNIEXPORT void JNICALL Java_com_prismraw_camera_GfmEditor_render(
 JNIEnv* env,jclass,jlong ptr,jstring pathstr,jint offset,jintArray rgb,jintArray out,jint w,jint h,jfloatArray controls,jint taps){
    if(!ptr||w<=0||h<=0||(long long)w*h>env->GetArrayLength(rgb)||(long long)w*h>env->GetArrayLength(out)||env->GetArrayLength(controls)<8){
        fail(env,"Invalid render request");return;
    }
    float v[8];env->GetFloatArrayRegion(controls,0,8,v);
    jint *p=env->GetIntArrayElements(rgb,nullptr);
    if(!p)return;
    jint *q=env->GetIntArrayElements(out,nullptr);
    if(q)try{
        Lens lens(path(env,pathstr),offset,long(v[7]));
        Options config{v[0],v[1],v[2],v[3],v[4],v[5],v[6],taps};
        process(*(Field*)ptr,lens,config,(uint32_t*)p,(uint32_t*)q,w,h);
    }catch(const std::exception& e){fail(env,e.what());}
    env->ReleaseIntArrayElements(rgb,p,JNI_ABORT);
    if(q)env->ReleaseIntArrayElements(out,q,0);
}
