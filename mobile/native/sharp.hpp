#pragma once
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <unistd.h>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace gfm {
using Floats=std::vector<float>;
using Status=std::function<void(const std::string&)>;
inline double now(){
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Field {
    int w=0,h=0;
    // [foreground coverage, foreground q, background q, hidden R,G,B,A]
    std::vector<std::array<float,7>> px;
    float split=0;
};
struct Inference {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR,"GFM"};
    Ort::MemoryInfo mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    std::string dir,lib;
    Status post;
    bool qnn;
    static constexpr int T=577*1024, P=384, L=1536;
    Inference(std::string folder,std::string libs,bool npu,Status cb):
        dir(std::move(folder)),lib(std::move(libs)),post(std::move(cb)),qnn(npu){}
    std::unique_ptr<Ort::Session> open(const std::string& name,bool fast){
        auto options=Ort::SessionOptions();
        options.SetIntraOpNumThreads(4);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(fast?ORT_ENABLE_BASIC:ORT_ENABLE_ALL);
        std::string file=dir+"/"+name+".onnx", cache=dir+"/"+name+"_ctx.onnx";
        bool useCache=fast && access(cache.c_str(),R_OK)==0;
        if(fast){
            if(!useCache){
                options.AddConfigEntry("ep.context_enable","1");
                options.AddConfigEntry("ep.context_embed_mode","1");
            }
            options.AddConfigEntry("session.disable_cpu_ep_fallback","1");
            options.AppendExecutionProvider("QNN",{{"backend_path",lib+"/libQnnHtp.so"},
               {"enable_htp_fp16_precision","1"},{"htp_performance_mode","burst"},
               {"htp_graph_finalization_optimization_mode","1"}});
        }
        try{return std::make_unique<Ort::Session>(env,(useCache?cache:file).c_str(),options);}
        catch(const Ort::Exception&){
            if(useCache && std::remove(cache.c_str())==0) return open(name,fast);
            if(fast)std::remove(cache.c_str());
            throw;
        }
    }
    void stage(const std::string &name,Floats &x,int batch,bool accelerator){
        double t=now();
        post(name+" …");
        auto s=open(name,accelerator);
        auto dims=s->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        const char* input[]={"x0"},*output[]={"y0"};
        const int stride=x.size()/batch;
        Floats result(T*batch);
        double a=now();
        for(int i=0;i<batch;++i){
            auto X=Ort::Value::CreateTensor<float>(mem,x.data()+stride*i,stride,dims.data(),dims.size());
            auto y=s->Run(Ort::RunOptions{nullptr},input,&X,1,output,1);
            if(y[0].GetTensorTypeAndShapeInfo().GetElementCount()!=T)throw std::runtime_error("encoder shape");
            auto p=y[0].GetTensorData<float>();
            std::copy_n(p,T,result.data()+T*i);
        }
        for(float z:result)if(!std::isfinite(z))throw std::runtime_error("nonfinite in "+name);
        result.swap(x);
        post(name+" "+(accelerator?"HTP":"CPU")+" init "+std::to_string(int((a-t)*1e3))+" ms, run "+std::to_string(int((now()-a)*1e3))+" ms");
    }
    std::vector<Ort::Value> predict(const Floats& img,float scale,int mode=0){
        bool fast=mode>0;
        if(img.size()!=3*L*L)throw std::runtime_error("SHARP: 1536 RGB required");
        int count=fast?5:35;
        Floats p(count*3*P*P),image,a,b,reduced;
        if(fast){
            reduced.resize(3*768*768);
            for(int c=0;c<3;c++)for(int y=0;y<768;y++)for(int x=0;x<768;x++){
                int i=c*L*L+2*y*L+2*x;
                reduced[c*768*768+768*y+x]=.25f*(img[i]+img[i+1]+img[i+L]+img[i+L+1]);
            }
        }
        auto v=p.data();
        for(int level=fast?1:0;level<3;++level){
            int stride=level==0?288:192,n=level==0?5:level==1?3:1;
            if(fast && level==1){stride=384;n=2;}
            for(int j=0;j<n;++j)for(int i=0;i<n;++i)for(int c=0;c<3;++c){
                const float* x=img.data()+c*L*L;
                for(int y=0;y<P;++y)for(int u=0;u<P;++u){
                    int offset=level==2?1:0;
                    int idx=(((j*stride+y)<<level)+offset)*L+((i*stride+u)<<level)+offset;
                    float z=level?.25f*(x[idx]+x[idx+1]+x[idx+L]+x[idx+L+1]):x[idx];
                    *v++=2*z-1;
                }
            }
        }
        image.assign(p.end()-3*P*P,p.end());
        stage("patch0",p,count,false);
        for(int end:{4,6,8,12,16,20,24}){
            stage("patch"+std::to_string(end),p,count,qnn);
            if(end==6)a=p;
            if(end==12)b=p;
        }
        stage("image0",image,1,false);
        for(int end:{4,8,12,16,20,24})stage("image"+std::to_string(end),image,1,qnn);
        post("Gaussian decoder …");
        if(mode==2){
            Floats small(3*512*512);
            for(int c=0;c<3;++c)for(int j=0;j<512;++j)for(int i=0;i<512;++i){
                float x=1.5f*i+.25f,y=1.5f*j+.25f;
                int u=(int)x,v=(int)y,loc=c*768*768+v*768+u;
                x-=u;y-=v;
                small[c*512*512+j*512+i]=(1-y)*((1-x)*reduced[loc]+x*reduced[loc+1])+
                      y*((1-x)*reduced[loc+768]+x*reduced[loc+769]);
            }
            reduced.swap(small);
        }
        auto s=open(mode==2?"quick":fast?"fast":"tail",false);
        const char* names[]={"x0","x1","x2","x3","x4","x5"},*outs[]={"y0","y1","y2","y3","y4"};
        std::array<const float*,6> data={fast?reduced.data():img.data(),&scale,p.data(),a.data(),b.data(),image.data()};
        std::vector<Ort::Value> input;
        for(int k=0;k<6;k++){
            auto d=s->GetInputTypeInfo(k).GetTensorTypeAndShapeInfo().GetShape();
            size_t n=1;for(auto z:d)n*=z;
            input.emplace_back(Ort::Value::CreateTensor<float>(mem,const_cast<float*>(data[k]),n,d.data(),d.size()));
        }
        auto r=s->Run(Ort::RunOptions{nullptr},names,input.data(),6,outs,5);
        for(auto& z:r){
            auto u=z.GetTensorData<float>();
            auto size=z.GetTensorTypeAndShapeInfo().GetElementCount();
            for(size_t i=0;i<size;i+=4096)
                if(!std::isfinite(u[i]))throw std::runtime_error("nonfinite Gaussian");
        }
        return r;
    }
};
}
