#include "sharp.hpp"
#include <sys/resource.h>
using namespace gfm;
int main(int argc,char**argv){
    try {
        double t=now();
        Inference model(".",".",true,[](auto s){fprintf(stdout,"%s\n",s.c_str());fflush(stdout);});
        int n=1536;
        Floats x(3*n*n);
        for(int i=0;i<3*n*n;++i){
            int a=i%n,b=i/n%n;
            x[i]=((a-767)*(a-767)+(b-768)*(b-768)<360*360)?.7f:.12f+float((a/112+b/140)%2)*.1f;
        }
        auto y=model.predict(x,.8f,argc>1?2:0);
        auto p=y[0].GetTensorData<float>();
        struct rusage info;getrusage(RUSAGE_SELF,&info);
        printf("all %.3fs, peak %ld KiB, center %.6f %.6f %.6f\n",now()-t,info.ru_maxrss,p[2],p[3*(argc>1?32896:295296)+2],p[3*(argc>1?65536:589824)+2]);
        FILE* f=fopen("geometry.bin","wb");
        if(!f)return 3;
        for(auto& a:y)fwrite(a.GetTensorData<float>(),4,a.GetTensorTypeAndShapeInfo().GetElementCount(),f);
        fclose(f);
        return 0;
    }catch(std::exception& e){fprintf(stderr,"FAIL: %s\n",e.what());return 2;}
}
