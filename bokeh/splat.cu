// One pupil position per pass. Tile lists keep the original, stable Z order.
// Image coordinates are measured from the top left *edge* of the sensor.
struct Ellipse {
    float x, y, xx, xy, yy, opacity, dx, dy;
};
struct Ray {
    float ax, ay, bx, by, weight;
};
struct Grid {
    Ray ray, du, dv;
};
__device__ inline Ray mix(Ray a, Ray b, float t) {
    return {a.ax+t*(b.ax-a.ax), a.ay+t*(b.ay-a.ay),
            a.bx+t*(b.bx-a.bx), a.by+t*(b.by-a.by), a.weight+t*(b.weight-a.weight)};
}
__device__ inline Ray difference(Ray a, Ray b, float n) {
    return {n*(b.ax-a.ax),n*(b.ay-a.ay),n*(b.bx-a.bx),n*(b.by-a.by),0.f};
}
__device__ inline Grid sample(const Ray *grid, int side, float u, float v) {
    float n=side-1;
    float x=fminf(n,fmaxf(0.f,u*n)), y=fminf(n,fmaxf(0.f,v*n));
    int i=min(side-2,(int)x), j=min(side-2,(int)y);
    float tx=x-i, ty=y-j;
    grid+=j*side+i;
    Ray top=mix(grid[0],grid[1],tx), bottom=mix(grid[side],grid[side+1],tx);
    Ray left=mix(grid[0],grid[side],ty), right=mix(grid[1],grid[side+1],ty);
    return {mix(top,bottom,ty),difference(left,right,n),difference(top,bottom,n)};
}
__device__ inline float cov(const float *p, float3 s, float3 t) {
    return s.x*(p[7]*t.x+p[8]*t.y+p[10]*t.z)
          +s.y*(p[8]*t.x+p[9]*t.y+p[11]*t.z)
          +s.z*(p[10]*t.x+p[11]*t.y+p[12]*t.z);
}
extern "C" __global__ void project(const float *points, const Ray *grid, const float4 *relative, Ellipse *out,
    int4 *bounds, int *counts, int n, int w, int h, int side, float filter, float limit) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    counts[i]=0;
    const float *p=points+13*i;
    float4 transfer=relative[i];
    float q=transfer.x;
    Grid g=sample(grid,side,p[0],p[1]);
    float dx=(g.ray.ax*q+g.ray.bx)*transfer.y+transfer.z;
    float dy=(g.ray.ay*q+g.ray.by)*transfer.y+transfer.w;
    float scale=fminf(1.f,limit*rsqrtf(dx*dx+dy*dy));
    dx*=scale; dy*=scale;
    scale*=transfer.y;
    float x=p[0]*w+dx, y=p[1]*h+dy;
    // Jacobian of (w*u,h*v)+a(u,v)*q+b(u,v). Keep the cross terms.
    float3 sx={w+scale*(g.du.ax*q+g.du.bx),scale*(g.dv.ax*q+g.dv.bx),scale*g.ray.ax};
    float3 sy={scale*(g.du.ay*q+g.du.by),h+scale*(g.dv.ay*q+g.dv.by),scale*g.ray.ay};
    float xx=cov(p,sx,sx)+filter, xy=cov(p,sx,sy), yy=cov(p,sy,sy)+filter;
    float det=xx*yy-xy*xy;
    if(!(det>0.f && xx>0.f && yy>0.f && p[6]>1.f/255.f))return;
    float radius=sqrtf(2.f*__logf(p[6]*255.f));
    float rx=ceilf(radius*sqrtf(xx)), ry=ceilf(radius*sqrtf(yy));
    if(x+rx<=0 || x-rx>=w || y+ry<=0 || y-ry>=h)return;
    int x0=max(0,__float2int_rd((x-rx)/8)), y0=max(0,__float2int_rd((y-ry)/8));
    int x1=min((w+7)/8,__float2int_ru((x+rx)/8)), y1=min((h+7)/8,__float2int_ru((y+ry)/8));
    bounds[i]={x0,y0,x1,y1};
    counts[i]=(x1-x0)*(y1-y0);
    out[i]={x,y,yy/det,-xy/det,xx/det,p[6],dx,dy};
}
extern "C" __global__ void tiles(const int4 *bounds,const int *ends,int *keys,int *ids,int n,int cols) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int start=i?ends[i-1]:0;
    if(start==ends[i])return;
    int4 r=bounds[i];
    for(int y=r.y;y<r.w;++y)for(int x=r.x;x<r.z;++x){
        keys[start]=y*cols+x;
        ids[start++]=i;
    }
}
extern "C" __global__ void ranges(const int *keys, int2 *spans, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int k=keys[i];
    if(!i || keys[i-1]!=k)spans[k].x=i;
    if(i==n-1 || keys[i+1]!=k)spans[k].y=i+1;
}
struct Surface {
    float4 light;
    float q, dx, dy, q2;
};
__device__ inline void add(Surface &sum, float4 color, Ellipse e, float weight) {
    sum.light.x+=weight*color.x; sum.light.y+=weight*color.y; sum.light.z+=weight*color.z;
    sum.light.w+=weight;
    sum.q+=weight*color.w;
    sum.q2+=weight*color.w*color.w;
    sum.dx+=weight*e.dx; sum.dy+=weight*e.dy;
}
extern "C" __global__ void splat(const float *points, const Ellipse *ellipses, const int *ids,
    const long long *order, const int2 *spans, Surface *output, int w, int h, float split,
    const float4 *nearFlux,const float4 *farFlux,float slope,float2 *blocked) {
    int thread=threadIdx.x;
    int x=blockIdx.x*8+thread%8,y=blockIdx.y*8+thread/8;
    int2 range=spans[blockIdx.y*gridDim.x+blockIdx.x];
    __shared__ Ellipse splats[64];
    __shared__ float4 color[64];
    bool done=x>=w || y>=h;
    Surface front={}, rear={};
    float2 stop={};
    float nearQ=0.f,farQ=0.f;
    if(!done && slope>0.f){
        nearQ=nearFlux[y*w+x].x;
        farQ=farFlux[y*w+x].x;
    }
    float t=1.f;
    bool behind=false;
    for(int start=range.x; start<range.y; start+=64){
        if(__syncthreads_count(!done)==0)break;
        if(start+thread<range.y){
            int id=ids[order[start+thread]];
            splats[thread]=ellipses[id];
            const float *p=points+13*id;
            color[thread]={p[3],p[4],p[5],p[2]};
        }
        __syncthreads();
        if(done)continue;
        for(int k=0;k<min(64,range.y-start);++k){
            Ellipse e=splats[k];
            // At the partition save the exact prefix, then integrate the
            // remaining suffix independently for a conditional light estimate.
            if(!behind && color[k].w<split){behind=true; t=1.f;}
            if(t<=.0001f)continue;
            float dx=x+.5f-e.x,dy=y+.5f-e.y;
            float d=.5f*(dx*dx*e.xx+dy*dy*e.yy)+dx*dy*e.xy;
            float a=fminf(.999f,e.opacity*__expf(-d));
            if(d<0.f || a<1.f/255.f)continue;
            float next=t*(1.f-a);
            if(next<=.0001f){
                if(behind || split<=0.f){done=true;break;}
                t=0.f;
                continue;
            }
            float vis=t*a;
            if(slope>0.f){
                // Count only opacity strictly closer than the radiant plane.
                // Subpixel disparity is not a reliably separate occluder.
                float gap=fmaxf(0.f,color[k].w-(behind?farQ:nearQ))*slope;
                float blockedLight=vis*(gap*gap)/(1.f+gap*gap);
                if(behind)stop.y+=blockedLight;
                else stop.x+=blockedLight;
            }
            if(behind)add(rear,color[k],e,vis);
            else add(front,color[k],e,vis);
            t=next;
        }
    }
    if(x<w && y<h){
        if(slope>0.f)blocked[y*w+x]=stop;
        output[y*w+x]=front;
        if(split>0.f)output[w*h+y*w+x]=rear;
    }
}

// Use the recovered measurement wherever the correspondence is supported.
// A difference of two differently sampled splat colours would reintroduce
// already removed light. A newly revealed surface has its own splat colour.
struct Light { float radiance, lost; };
__device__ inline Light measure(const Surface &layer, const Surface *center, const float4 *plate,
    int x,int y,int w,int h,int channel,float slope) {
    float mass=layer.light.w;
    if(mass<=0.f)return {};
    float u=fminf(w-1.f,fmaxf(0.f,x-layer.dx/mass));
    float v=fminf(h-1.f,fmaxf(0.f,y-layer.dy/mass));
    int i=min(w-2,(int)u), j=min(h-2,(int)v);
    float q=layer.q/mass;
    float base=(&layer.light.x)[channel]/mass;
    float detail=0.f, loss=0.f;
    #pragma unroll
    for(int k=0;k<4;k++){
        int index=(j+(k>>1))*w+i+(k&1);
        float f=(k&1 ? u-i : 1.f-(u-i))*(k&2 ? v-j : 1.f-(v-j));
        const Surface &ref=center[index];
        if(ref.light.w<=0.f)continue;
        float disparity=(q-ref.q/ref.light.w)*slope;
        float weight=f/(1.f+disparity*disparity);
        float4 pixel=plate[index];
        detail+=weight*((&pixel.x)[channel]-base);
        loss+=weight*pixel.w;
    }
    float light=fmaxf(0.f,base+detail);
    return {light,light*loss};
}

// Per wavelength, accumulate exact joint visibility and an unoccluded
// background exposure. Both see the same Gaussian population and pupil.
struct Integral {
    float front, frontLost, trans, visible, visibleLost, open, delta2, supported;
    float frontDelta2, coverage;
    float nearSeen,nearOpen,farSeen,farOpen,nearSquare,farSquare;
};
// Unoccluded radiance along a ray reaching the flux-weighted depth. The
// same quadrature estimates the numerator and denominator of transmission.
__device__ inline float incident(const float4 *photo,const float4 *flux,Ray ray,
    int x,int y,int w,int h,int channel,float slope){
    float q=flux[y*w+x].x;
    if(!(q>0.f))return 0.f;
    float u=fminf(w-1.f,fmaxf(0.f,x-(ray.ax*q+ray.bx)));
    float v=fminf(h-1.f,fmaxf(0.f,y-(ray.ay*q+ray.by)));
    int i=min(w-2,(int)u),j=min(h-2,(int)v);
    float total=0.f;
    #pragma unroll
    for(int k=0;k<4;k++){
        int index=(j+(k>>1))*w+i+(k&1);
        float f=(k&1 ? u-i : 1.f-(u-i))*(k&2 ? v-j : 1.f-(v-j));
        float delta=(flux[index].w-q)*slope;
        total+=f*(&photo[index].x)[channel]/(1.f+delta*delta);
    }
    return total;
}
__device__ inline float disagreement(const Surface &s, float estimate, float slope) {
    float q=s.q/s.light.w;
    float variance=fmaxf(0.f,s.q2/s.light.w-q*q);
    float bias=q-estimate;
    return (variance+bias*bias)*slope*slope;
}
extern "C" __global__ void integrate(const Surface *view, const Surface *center, const Ray *grid,
    const float4 *nearPhoto,const float4 *farPhoto,const float *nearDepth,const float *rearDepth,
    const float4 *exposure,const float4 *nearFlux,const float4 *farFlux,const float2 *blocked,Integral *sum,
    int w,int h,int side,int channel,float slope) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=w*h)return;
    int x=k%w,y=k/w;
    Ray ray=sample(grid,side,(x+.5f)/w,(y+.5f)/h).ray;
    float weight=ray.weight;
    const Surface &front=view[k], &rear=view[k+w*h];
    Light nearLight=measure(front,center,nearPhoto,x,y,w,h,channel,slope);
    Light farLight=measure(rear,center+w*h,farPhoto,x,y,w,h,channel,slope);
    if(rear.light.w<=0.f){
        // Complete the unoccluded exposure at missing rays as well. Otherwise
        // a constant scene darkens when a ray falls outside the SHARP frustum.
        float4 pixel=exposure[k];
        float value=(&pixel.x)[channel];
        farLight={value,value*pixel.w};
    }
    // Condition on the ray actually hitting the scene. Empty rays receive
    // the dense optical estimate. Never credit missing alpha as wall light
    // when an opaque front group explains the complete ray.
    float a=front.light.w, b=(1.f-a)*rear.light.w;
    float cover=a+b;
    float trans=cover>0.f ? b/cover : 1.f;
    Integral s=sum[k];
    float nearPower=incident(nearPhoto,nearFlux,ray,x,y,w,h,channel,slope);
    float farPower=incident(farPhoto,farFlux,ray,x,y,w,h,channel,slope);
    s.nearOpen+=weight*nearPower;
    s.nearSquare+=weight*nearPower*nearPower;
    s.nearSeen+=weight*nearPower*(1.f-blocked[k].x);
    s.farOpen+=weight*farPower;
    s.farSquare+=weight*farPower*farPower;
    s.farSeen+=weight*farPower*trans*(1.f-blocked[k].y);
    s.front+=weight*(1.f-trans)*nearLight.radiance;
    s.frontLost+=weight*(1.f-trans)*nearLight.lost;
    s.trans+=weight*trans;
    s.visible+=weight*trans*farLight.radiance;
    s.visibleLost+=weight*trans*farLight.lost;
    s.open+=weight*farLight.radiance;
    if(front.light.w>0.f){
        float amount=weight*(1.f-trans);
        s.frontDelta2+=amount*disagreement(front,nearDepth[k],slope);
        s.coverage+=amount;
    }
    if(rear.light.w>0.f){
        s.delta2+=weight*disagreement(rear,rearDepth[k],slope);
        s.supported+=weight;
    }
    sum[k]=s;
}
