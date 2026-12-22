#pragma once
// Included inside gfm. Optical quantities in mm, inverse m and image pixels.
struct Aperture {
    struct D {float x,y,u,v,w;};
    struct Cloud {std::vector<D> rays;};
    Cloud field[13];
    bool finite=false;
    explicit Aperture(const Lens& lens,const Options& op){
        finite=lens.offset>0 && op.focus>=.001f && op.focus<=1.639f && op.aperture<=22;
        if(finite){
            std::ifstream file(lens.name,std::ios::binary);
            int n[4]={};
            file.seekg(lens.offset);file.read((char*)n,16);
            if(!file||n[0]!=9||n[1]!=8||n[2]!=13||n[3]!=384)throw std::runtime_error("35 AA table");
            float q[9],a[8];
            file.read((char*)q,sizeof q);file.read((char*)a,sizeof a);
            float f=op.focus,iris=std::max(2.f,op.aperture);
            int i=0,j=0;
            while(i<7&&f>q[i+1])i++;
            while(j<6&&iris>a[j+1])j++;
            float u=(f-q[i])/(q[i+1]-q[i]),v=(1/iris-1/a[j])/(1/a[j+1]-1/a[j]);
            for(auto& s:field)s.rays.resize(384);
            static_assert(sizeof(D)==20);
            const long base=file.tellg();
            // Interpolate residual at focus and derivative separately. This
            // keeps the requested plane fixed between calibration settings.
            for(int y=0;y<2;y++)for(int x=0;x<2;x++){
                float weight=(x?u:1-u)*(y?v:1-v);
                if(weight==0)continue;
                file.seekg(base+long(((i+x)*8+j+y)*13*384*sizeof(D)));
                std::array<D,384> tmp;
                for(auto& s:field){
                    file.read((char*)tmp.data(),sizeof tmp);
                    if(!file)throw std::runtime_error("finite rays");
                    for(int k=0;k<384;k++){
                        auto& d=s.rays[k];auto p=tmp[k];
                        d.x+=weight*p.x;d.y+=weight*p.y;
                        d.u+=weight*p.u;d.v+=weight*p.v;d.w+=weight*p.w;
                    }
                }
            }
        }else{
            for(int h=0;h<=12;h++){
                float t=h/12.f;
                int i=t<.65f?0:1;
                float v=i?(t-.65f)/.35f:t/.65f;
                for(int a=0;a<2;a++){
                    auto& rays=lens.rays[i+a];
                    float weight=(a?v:1-v)/rays.size();
                    if(weight<=0)continue;
                    float k=lens.n/std::max(op.aperture,lens.n);
                    float slope=-k*shift(lens.f,op.focus,op.focus-1);
                    for(auto r:rays)field[h].rays.push_back({k*r.x,k*r.y,slope*r.u,slope*r.v,weight});
                }
            }
        }
    }
};

struct Tap {float x=0,y=0,w=0;};
struct Kernel {
    std::array<Tap,32> samples{};
    int count=0,mip=0;
    float restore=0;
};
// Numerical moments of the *intersection* of two discs. By reflection,
// centroid is at half the relative displacement. No tangential centroid.
struct SourceShape {
    float tv=0,rv=0,mu=0;
    explicit SourceShape(float cut):mu(cut){
        float total=0;
        for(int k=0;k<128;k++){
            float r=(k+.5f)/128*(1-cut),s=std::max(0.f,1-(r+cut)*(r+cut)),w=sqrtf(s);
            total+=w;rv+=r*r*w;tv+=s*w/3;
        }
        if(total>0){rv/=total;tv/=total;}
    }
};

struct Lookup {
    // Quadratic sampling in defocus allocates finer steps close to focus.
    static constexpr int L=80;
    int maxLevel=0;
    float scale;
    std::vector<Kernel> grid;
    Lookup(const Aperture& ap,const Lens& lens,const Options& op,float px):grid(13*(2*L+1)){
        float slope=shift(lens.f,op.focus,op.focus-1)*px/(2*std::max(lens.n,op.aperture));
        scale=L/sqrtf(std::max(.01f,std::min(20.f,3.3f*px/std::max(.01f,slope))));
        for(int i=0;i<=12;i++){
            auto& cloud=ap.field[i].rays;
            float t=i/12.f;
            SourceShape src(std::min(.85f,op.cut*t*t));
            for(int j=-L;j<=L;j++){
                float d=j/scale;d*=fabsf(d);
                float q=op.focus+d;
                float old=shift(op.focal,op.source,q)*px*op.equiv/(op.focal*2*op.fnumber);
                float xx=0,yy=0,x0=0,y0=0;
                for(auto r:cloud){
                    float x=(r.x+d*r.u)*px,y=(r.y+d*r.v)*px;
                    xx+=x*x*r.w;yy+=y*y*r.w;x0+=x*r.w;y0+=y*r.w;
                }
                float vx=std::max(.00001f,xx-x0*x0),vy=std::max(.00001f,yy-y0*y0);
                const float ax=src.tv*old*old,ay=src.rv*old*old;
                auto& k=grid[i*(2*L+1)+j+L];
                float radius=sqrtf(2*(std::max(0.f,vx-ax)+std::max(0.f,vy-ay)));
                if(radius<.65f||fabsf(slope*d)<.3f){
                    if(fabsf(op.focus-op.source)>.0001f && fabsf(old)<2.8f && fabsf(slope*d)<1.8f)
                        k.restore=std::clamp((ax+ay-vx-vy)*.25f,0.f,.17f);
                    continue;
                }
                float sx=sqrtf(std::max(0.f,1-ax/vx)),sy=sqrtf(std::max(0.f,1-ay/vy));
                // Approximate the full PSF by mass-preserving centroidal
                // quadrature. No stochastic resampling or phase changes per pixel.
                int taps=std::min({32,op.taps,(int)cloud.size()});
                k.count=taps;
                auto xy=[&](Aperture::D r){
                    return Tap{x0+sx*((r.x+d*r.u)*px-x0),
                               y0+sy*((r.y+d*r.v)*px-y0)+old*src.mu,r.w};
                };
                for(int a=0;a<taps;a++){
                    // The second half of the finite table is mirrored.
                    int index=int((a+.5f)*cloud.size()/taps);
                    k.samples[a]=xy(cloud[index]);
                }
                for(int it=0;it<3;it++){
                    std::array<Tap,32> sum{};
                    for(auto r:cloud){
                        Tap x=xy(r);float best=1e35f;int idx=0;
                        for(int a=0;a<taps;a++){
                            float u=x.x-k.samples[a].x,v=x.y-k.samples[a].y,c=u*u+v*v;
                            if(c<best){best=c;idx=a;}
                        }
                        sum[idx].x+=x.x*x.w;sum[idx].y+=x.y*x.w;sum[idx].w+=x.w;
                    }
                    for(int a=0;a<taps;a++){
                        auto p=sum[a];
                        if(p.w>0)k.samples[a]={p.x/p.w,p.y/p.w,p.w};
                        else k.samples[a].w=0;
                    }
                }
                // Return second moments lost to replacing each group by its
                // centroid. Center shift compensates the *negative* source shift.
                float mx=0,my=0,off=y0+old*src.mu;
                // A box of width h with bilinear reconstruction adds
                // (h^2-1)/12 + h^2/6 variance to each coordinate.
                float extent=sqrtf(std::max(0.f,std::min(vx-ax,vy-ay)));
                float target=std::min(.34f*radius*sqrtf(24.f/taps),1.25f*extent);
                k.mip=std::clamp(int(floorf(.5f+log2f(std::max(1.f,target)))),0,5);
                maxLevel=std::max(k.mip,maxLevel);
                float mipvar=k.mip?float(3*(1<<(2*k.mip))-1)/12:0.f;
                for(int a=0;a<taps;a++){
                    auto p=k.samples[a];mx+=(p.x-x0)*(p.x-x0)*p.w;my+=(p.y-off)*(p.y-off)*p.w;
                }
                float gx=std::min(1.2f,sqrtf(std::max(.0f,vx-ax-mipvar)/std::max(mx,1e-5f)));
                float gy=std::min(1.2f,sqrtf(std::max(.0f,vy-ay-mipvar)/std::max(my,1e-5f)));
                for(int a=0;a<taps;a++){
                    auto& p=k.samples[a];p.x=x0+gx*(p.x-x0);p.y=off+gy*(p.y-off);
                }
            }
        }
    }
    const Kernel& at(float d,float t) const {
        int z=int(std::min(float(L),scale*sqrtf(fabsf(d))+.5f));
        return grid[int(t*12+.5f)*(2*L+1)+L+(d<0?-z:z)];
    }
};
