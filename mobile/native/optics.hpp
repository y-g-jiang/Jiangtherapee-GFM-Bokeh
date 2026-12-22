#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <thread>
#include <vector>
#include <stdexcept>
namespace gfm {
struct Lens {
    struct Ray {float x,y,u,v;};
    float f,n;
    std::vector<Ray> rays[3];
    std::string name;
    long offset;
    Lens(const std::string& path,long at,long finite=0):name(path),offset(finite){
        std::ifstream stream(path,std::ios::binary);
        stream.seekg(at);stream.read((char*)&f,4);stream.read((char*)&n,4);
        for(auto& a:rays){
            int len=0;stream.read((char*)&len,4);
            if(len<1||len>4096)throw std::runtime_error("Invalid pupil");
            a.resize(len);stream.read((char*)a.data(),len*16);
        }
        if(!stream||!(f>0 && n>0))throw std::runtime_error("Invalid profile");
    }
};
struct Options{
    float source,focus,aperture,focal,equiv,fnumber,cut;
    int taps;
};
inline float shift(float f,float q,float z){
    return f*f*(q-z)/(1000*std::max(.1f,1-.001f*f*q));
}
inline float clamp1(float x){return std::clamp(x,0.f,1.f);}
inline int clampi(int x,int w){return std::max(0,std::min(w-1,x));}
inline float toLinear(float x){
    return x<.04045f?x/12.92f:powf((x+.055f)/1.055f,2.4f);
}
struct Color {
    float r=0,g=0,b=0;
    Color operator+(Color t)const{return {r+t.r,g+t.g,b+t.b};}
    Color operator-(Color t)const{return {r-t.r,g-t.g,b-t.b};}
    Color operator*(float s)const{return {r*s,g*s,b*s};}
};
#include "pupil.hpp"
#include "pyramid.hpp"
// Fixed-point color packing is AARRGGBB (Android getPixels).
template<class Field> void process(const Field& field,const Lens& lens,const Options& op,
    const uint32_t *src,uint32_t* dst,int w,int h){
    if(w<1||h<1||field.px.empty()||!src||!dst||op.taps<4)throw std::runtime_error("frame");
    const float diag=std::hypot(w,h),px=diag/43.266615f;
    std::array<float,256> table;
    std::array<unsigned,8192> srgb;
    for(int i=0;i<256;++i)table[i]=toLinear(i/255.f);
    for(int i=0;i<8192;++i){
        float x=i/8191.f;
        srgb[i]=std::lround(255*(x<.0031308f?12.92f*x:1.055f*powf(x,1/2.4f)-.055f));
    }
    auto map=[&](float x){return srgb[int(clamp1(x)*8191.f+.5f)];};
    auto pixel=[&](int x,int y){
        auto p=src[y*w+x];return Color{table[(p>>16)&255],table[(p>>8)&255],table[p&255]};
    };
    float fw=float(field.w)/w,fh=float(field.h)/h;
    auto loc=[&](int x,int y){return clampi(int((y+.5f)*fh),field.h)*field.w+clampi(int((x+.5f)*fw),field.w);};
    if(!(op.fnumber>0&&op.focal>0&&op.equiv>0&&op.focus>0&&op.source>0))throw std::runtime_error("invalid exposure");
    Aperture ap(lens,op);
    Lookup lookup(ap,lens,op,px);
    int mips=lookup.maxLevel;
    while(mips>0&&std::min(w,h)<(2<<mips))--mips;
    Pyramid pyramid(field,w,h,mips,loc,pixel);
    std::atomic<int> rows{0};
    auto run=[&](){
        for(int j;(j=rows.fetch_add(1))<h;){
            for(int i=0;i<w;i++){
                const auto& center=field.px[loc(i,j)];
                float vx=i+.5f-w*.5f,vy=j+.5f-h*.5f,r=std::max(.01f,std::hypot(vx,vy));
                float t=clamp1(2*r/diag),sn=vx/r,cs=vy/r;
                if(r<.1f)cs=1;
                Color orig=pixel(i,j);
                auto sheet=[&](bool near,float& opacity){
                    float z=center[near?1:2];
                    if(!(z>.001f))return orig;
                    auto& kernel=lookup.at(z-op.focus,t);
                    if(!kernel.count){
                        // Symmetric second-order inverse restricted to unclipped,
                        // unoccluded, low-noise pixels in small refocus moves.
                        if(kernel.restore<=0 || i==0||j==0||i+1==w||j+1==h||
                           (near?opacity<.99f:opacity>.01f))return orig;
                        auto l=pixel(i-1,j),r=pixel(i+1,j),b=pixel(i,j+1),a=pixel(i,j-1);
                        Color q=orig*4-(l+r+a+b);
                        float dl=(q.r+2*q.g+q.b)*.25f;
                        float m=std::max({orig.r,orig.g,orig.b});
                        float conf=clamp1((.96f-m)*20)*clamp1((fabsf(dl)-.004f)*60);
                        float diff=conf*std::clamp(kernel.restore*dl,-.015f,.015f);
                        return orig+Color{diff,diff,diff};
                    }
                    int m=std::min(mips,kernel.mip);
                    if(m){
                        const auto& level=pyramid.level[m];
                        float inv=1.f/(1<<m),x=(i+.5f)*inv-.5f,y=(j+.5f)*inv-.5f;
                        Texel v=0;
                        const float c=cs*inv,s=sn*inv;
                        for(int k=0;k<kernel.count;k++){
                            auto ray=kernel.samples[k];
                            v+=ray.w*level.sample(near,x-(c*ray.x+s*ray.y),y-(c*ray.y-s*ray.x));
                        }
                        if(near)opacity=clamp1(v.w);
                        return v.w>1e-4f?Color{v.x,v.y,v.z}*(1/v.w):orig;
                    }
                    float weight=0;
                    Color sum;
                    for(int k=0;k<kernel.count;k++){
                        auto ray=kernel.samples[k];
                        float dx=ray.x,dy=ray.y;
                        int x=clampi(int(i+.5f-(cs*dx+sn*dy)),w);
                        int y=clampi(int(j+.5f-(-sn*dx+cs*dy)),h);
                        auto& v=field.px[loc(x,y)];
                        float alpha=clamp1(v[0]);
                        Color c=pixel(x,y);
                        float m=alpha;
                        if(!near){
                            float conf=clamp1(v[6]*2);
                            m=1-alpha*(1-conf);
                            c=c+(Color{v[3],v[4],v[5]}-c)*(alpha*conf/std::max(m,1e-5f));
                        }
                        m*=ray.w;
                        sum=sum+c*m;weight+=m;
                    }
                    if(near)opacity=clamp1(weight);
                    return weight>.0001f?sum*(1/weight):orig;
                };
                float alpha=clamp1(center[0]);
                Color fore=alpha>.001f?sheet(true,alpha):orig;
                Color back=alpha<.999f?sheet(false,alpha):orig;
                Color y=back+(fore-back)*alpha;
                dst[j*w+i]=0xff000000u|(map(y.r)<<16)|(map(y.g)<<8)|map(y.b);
            }
        }
    };
    std::array<std::thread,3> workers;
    try{for(auto& thread:workers)thread=std::thread(run);}
    catch(...){for(auto& thread:workers)if(thread.joinable())thread.join();throw;}
    run();for(auto& thread:workers)thread.join();
}
}
