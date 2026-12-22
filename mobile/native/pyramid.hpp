#pragma once
// Integrate over the area represented by each pupil sample. Boxes are in
// linear light with premultiplied visibility. Never mip an averaged depth.
using Texel = float __attribute__((ext_vector_type(4)));
using Storage = _Float16 __attribute__((ext_vector_type(4)));
struct Pair {
    Storage near,far;
};
struct Level {
    int w=0,h=0;
    std::vector<Pair> data;
    Texel sample(bool front,float x,float y) const {
        float u=std::clamp(x,0.f,float(w-1)),v=std::clamp(y,0.f,float(h-1));
        int i=std::min(w-2,(int)u),j=std::min(h-2,(int)v);
        u-=i;v-=j;
        auto get=[&](int k){auto& p=data[k];return __builtin_convertvector(front?p.near:p.far,Texel);};
        int s=i+j*w;
        return ((1-u)*get(s)+u*get(s+1))*(1-v)+((1-u)*get(s+w)+u*get(s+w+1))*v;
    }
};

struct Pyramid {
    Level level[6];
    template<class Field,class Loc,class Pixel>
    Pyramid(const Field& f,int w,int h,int count,const Loc& loc,const Pixel& pixel){
        for(int m=1;m<=count;m++){
            Level& dst=level[m];
            dst.w=(w+1)/2;dst.h=(h+1)/2;
            dst.data.resize(dst.w*dst.h);
            auto run=[&](int y0){
                for(int j=y0;j<dst.h;j+=4)for(int i=0;i<dst.w;i++){
                    Texel a=0,b=0;
                    for(int y=j*2;y<j*2+2;y++)for(int x=i*2;x<i*2+2;x++){
                        int u=std::min(w-1,x),v=std::min(h-1,y);
                        if(m==1){
                            auto& p=f.px[loc(u,v)];
                            Color c=pixel(u,v);
                            float alpha=clamp1(p[0]),conf=clamp1(2*p[6]);
                            Texel rgb{c.r,c.g,c.b,1.f},hidden{p[3],p[4],p[5],1.f};
                            a+=alpha*rgb;
                            b+=(1-alpha)*rgb+(alpha*conf)*hidden;
                        }else{
                            auto& p=level[m-1].data[v*w+u];
                            a+=__builtin_convertvector(p.near,Texel);
                            b+=__builtin_convertvector(p.far,Texel);
                        }
                    }
                    dst.data[j*dst.w+i]={__builtin_convertvector(a*.25f,Storage),__builtin_convertvector(b*.25f,Storage)};
                }
            };
            std::array<std::thread,3> workers;
            try{for(int n=0;n<3;n++)workers[n]=std::thread(run,n+1);}
            catch(...){for(auto& t:workers)if(t.joinable())t.join();throw;}
            run(0);for(auto& t:workers)t.join();
            w=dst.w;h=dst.h;
        }
    }
};
