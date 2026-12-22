#pragma once
#include "sharp.hpp"
#include <numeric>
#include <fstream>
namespace gfm {
inline float saturate(float f){return std::max(0.f,std::min(1.f,f));}
inline Field raster(const std::vector<Ort::Value>& r,int w,int h){
    const float *v=r[0].GetTensorData<float>(),*scale=r[1].GetTensorData<float>();
    const float *quat=r[2].GetTensorData<float>(),*op=r[3].GetTensorData<float>(),*rgb=r[4].GetTensorData<float>();
    int n=int(r[3].GetTensorTypeAndShapeInfo().GetElementCount());
    std::vector<int> order;
    std::array<double,160> hist={};
    for(int i=0;i<n;i++){
        float z=v[i*3+2];
        if(!(op[i]>.00392f && z>.01f && z<2000))continue;
        int index=std::clamp(int(20*logf(1/z)+95),0,159);
        hist[index]+=op[i];order.push_back(i);
    }
    if(order.empty()) throw std::runtime_error("no valid Gaussian");
    double mass=0,mean=0,score=-1,m=0,t=0;
    for(int i=0;i<160;++i){mass+=hist[i];mean+=hist[i]*i;}
    int split=95;
    for(int i=0;i<159;++i){
        m+=hist[i];t+=hist[i]*i;
        double s=(mean*m-t*mass)*(mean*m-t*mass)/(1+m*(mass-m));
        if(s>score){score=s;split=i;}
    }
    int last=split+1;while(last<159 && hist[last]==0)++last;
    Field f{w,h,std::vector<std::array<float,7>>(w*h),expf(((split+last+1)*.5f-95)/20)};
    std::sort(order.begin(),order.end(),[v](int i,int j){return v[3*i+2]<v[3*j+2];});
    for(int i:order){
        const float z=v[i*3+2],u=v[i*3]/z,b=v[i*3+1]/z;
        float x=(u+1)*.5f*w-.5f,y=(b+1)*.5f*h-.5f;
        const float* a=quat+4*i;
        float l=sqrtf(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]+a[3]*a[3]);
        if(!(l>1e-8f))continue;
        float s=a[0]/l,j=a[1]/l,k=a[2]/l,o=a[3]/l;
        float R[9]={1-2*(k*k+o*o),2*(j*k-s*o),2*(j*o+k*s),2*(j*k+s*o),1-2*(j*j+o*o),2*(k*o-s*j),
                     2*(j*o-s*k),2*(k*o+s*j),1-2*(j*j+k*k)};
        float xx=.065f,xy=0,yy=.065f;
        for(int c=0;c<3;++c){
            float d=scale[i*3+c]/(2*z),dx=(R[c]-u*R[c+6])*w*d,dy=(R[c+3]-b*R[c+6])*h*d;
            xx+=dx*dx;xy+=dx*dy;yy+=dy*dy;
        }
        float det=xx*yy-xy*xy,lim=2*logf(255*op[i]);
        if(!(det>0 && lim>0 && std::isfinite(det+x+y)))continue;
        float rx=sqrtf(xx*lim),ry=sqrtf(yy*lim);
        int x0=std::max(0,int(ceilf(x-rx))),x1=std::min(w-1,int(floorf(x+rx)));
        int y0=std::max(0,int(ceilf(y-ry))),y1=std::min(h-1,int(floorf(y+ry)));
        int ix=1/z>=f.split?0:6;
        for(int Y=y0;Y<=y1;Y++)for(int X=x0;X<=x1;X++){
            auto &p=f.px[w*Y+X];
            if(p[ix]>.9999f)continue;
            float dx=X-x,dy=Y-y,d=(dx*dx*yy+dy*dy*xx-2*dx*dy*xy)/det;
            if(d>lim)continue;
            float weight=(1-p[ix])*std::min(.999f,op[i]*expf(-.5f*d));
            p[ix]+=weight;p[ix?2:1]+=weight/z;
            if(ix)for(int c=0;c<3;c++)p[3+c]+=rgb[3*i+c]*weight;
        }
    }
    for(auto& p:f.px){
        p[1]/=std::max(.0001f,p[0]);
        for(int j=2;j<6;j++)p[j]/=std::max(.0001f,p[6]);
    }
    return f;
}
inline void writeField(const Field& f,const std::string& path){
    std::ofstream file(path,std::ios::binary|std::ios::trunc);
    int wh[]={f.w,f.h};
    file.write((const char*)wh,sizeof(wh));
    file.write((const char*)&f.split,4);
    file.write((const char*)f.px.data(),f.px.size()*28);
    if(!file)throw std::runtime_error("write geometry");
}
inline Field readField(const std::string& path){
    std::ifstream file(path,std::ios::binary);
    Field f;
    file.read((char*)&f.w,4);file.read((char*)&f.h,4);file.read((char*)&f.split,4);
    if(!file||f.w<1||f.h<1||f.w>2400||f.h>2400)throw std::runtime_error("geometry header");
    f.px.resize(f.w*f.h);file.read((char*)f.px.data(),f.px.size()*28);
    if(!file)throw std::runtime_error("read geometry");
    return f;
}
}
