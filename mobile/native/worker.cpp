// Executed from the APK native library directory. No shared runtime with JSR or JTL.
#include "raster.hpp"
#include <sys/resource.h>
using namespace gfm;
int main(int argc,char** argv){
    try{
        if(argc!=7)throw std::runtime_error("usage: worker mode focal35 width height qnn libs");
        double t=now();
        int mode=std::stoi(argv[1]),w=std::stoi(argv[3]),h=std::stoi(argv[4]);
        if(w<1||h<1||w>2400||h>2400||mode<0||mode>2)throw std::runtime_error("invalid geometry");
        std::ifstream file("scene.rgb",std::ios::binary);
        std::vector<unsigned char> rgb(1536*1536*3);
        file.read((char*)rgb.data(),rgb.size());
        if(!file)throw std::runtime_error("input size");
        Floats x(rgb.size());
        int area=1536*1536;
        for(int i=0;i<area;++i)for(int c=0;c<3;++c)x[c*area+i]=rgb[i*3+c]/255.f;
        Inference model(".",argv[6],std::stoi(argv[5])>0,[](auto s){
            printf("%s\n",s.c_str());fflush(stdout);
        });
        auto y=model.predict(x,std::stof(argv[2])*std::hypot(w,h)/(43.266615f*w),mode);
        puts("raster");fflush(stdout);
        Field f=raster(y,w,h);
        writeField(f,"scene.layers");
        struct rusage usage;getrusage(RUSAGE_SELF,&usage);
        printf("done %.3f s, peak %ld KiB\n",now()-t,usage.ru_maxrss);
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"GFM: %s\n",e.what());return 2;}
}
