#define ORT_API_MANUAL_INIT
#include "raster.hpp"
#include "optics.hpp"
using namespace gfm;
int main(int argc,char**argv){
    if(argc<2)return 2;
    Field f=readField("scene.layers");
    Lens p("pupils.bin",std::stoi(argv[1]),argc>2?std::stoi(argv[2]):0);
    Options config{1.11f,1.11f,0,8.71f,35.f,1.7f,.27f,24};
    if(argc>2){
        auto ap=Aperture(p,config);
        if(!ap.finite)return 4;
        float px=3360/43.266615f;
        auto lut=Lookup(ap,p,config,px);
        for(float depth:{.13f,1.53f}){
            auto& k=lut.at(depth-config.focus,.75f);
            float mx=0,my=0,weight=0;
            for(auto r:k.samples){mx+=r.x*r.w;my+=r.y*r.w;weight+=r.w;}
            float d=(sqrtf(fabsf(depth-config.focus))*lut.scale);
            d=copysignf(powf(roundf(d)/lut.scale,2),depth-config.focus);
            float old=shift(config.focal,config.source,d+config.focus)*px*config.equiv/(2*config.focal*config.fnumber);
            float tx=0,ty=0;
            for(auto r:ap.field[9].rays){tx+=r.w*(r.x+d*r.u)*px;ty+=r.w*(r.y+d*r.v)*px;}
            printf("off-axis q=%.3f center error %.6f %.6f px, mass %.6f\n",depth,mx-tx,my-ty-old*config.cut*.75f*.75f,weight);
            if(fabsf(mx-tx)>.001f || fabsf(my-ty-old*config.cut*.75f*.75f)>.001f || fabsf(weight-1)>.001f)return 5;
        }
    }
    for(int w:{960,4096}){
        int h=w*3/4;
        std::vector<uint32_t> src(w*h),out(src);
        for(int i=0;i<w*h;++i)src[i]=0xff000000u+0x010101*((i%w*255/w+i/w*255/h)%256);
        double start=now();
        process(f,p,config,src.data(),out.data(),w,h);
        double end=now(),err=0;
        for(int i=0;i<w*h;++i)err+=abs(int(src[i]&255)-int(out[i]&255));
        printf("render %d %.3f s, delta %.6f\n",w,end-start,err/(w*h));
        std::fill(src.begin(),src.end(),0xff787878);
        Field flat=f;
        for(auto& q:flat.px)q[6]=0;
        process(flat,p,config,src.data(),out.data(),w,h);
        if(src!=out)throw std::runtime_error("flat field");
    }
    if(argc>3){
        // A controlled already-defocused off-axis emitter with no depth transitions.
        Field layer{1,1,{{0,0,.12f,0,0,0,1}},.5f};
        int w=1536,h=1152;
        std::vector<uint32_t> x(w*h,0xff000000),y(x);
        float px=std::hypot(w,h)/43.266615f;
        float old=shift(config.focal,config.source,.12f)*px*config.equiv/(2*config.focal*config.fnumber);
        auto draw=[&](int u,int v){
            float dx=(u-w*.5f),dy=(v-h*.5f),t=2*std::hypot(dx,dy)/std::hypot(w,h);
            for(int j=-24;j<=24;j++)for(int i=-24;i<=24;i++){
                float x1=i/old,y1=j/old,z=2*config.cut*t*t/std::max(.01f,std::hypot(dx,dy));
                if(x1*x1+y1*y1<1 && std::hypot(x1+z*dx,y1+z*dy)<1)
                    x[(j+v)*w+u+i]=0xffffffff;
            }
        };
        draw(w/2,h/2);draw(240,176);draw(1300,938);
        process(layer,p,config,x.data(),y.data(),w,h);
        std::ofstream out("lamp.bgra",std::ios::binary);
        out.write((char*)x.data(),w*h*4);out.write((char*)y.data(),w*h*4);
    }
    return 0;
}
