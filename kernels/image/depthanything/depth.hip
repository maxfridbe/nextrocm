// Pixel shuffle indexing follows pinned nextcuda nsd_video.inc;
// dtype narrowed to F32 and checked geometry/spans precede device access.
#include "depth.h"
#include "depth_geometry.hpp"
#include "../../ns/ns.h"
#include "../../ns/ns_internal.hpp"
namespace {
__global__ void pixel_shuffle(const float* x,int64_t n,int64_t h,int64_t w,
                              int64_t c,int64_t r,const float* base,float* out) {
    const int64_t ho=h*r,wo=w*r;
    const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=n*ho*wo*c)return;
    const int64_t ch=i%c,xo=(i/c)%wo,nyo=i/(c*wo),batch=nyo/ho,yo=nyo%ho;
    const int64_t y=yo/r,ii=yo%r,xx=xo/r,j=xo%r;
    const int64_t src=((batch*h+y)*w+xx)*(c*r*r)+(ch*r*r+ii*r+j);
    const int64_t b=((batch*h+y)*w+xx)*c+ch;
    out[i]=__fadd_rn(x[src],base[b]);
}
}
extern "C" int ns_depth_pixel_shuffle_add(void* gpu,const void* x,int dtype,
    int64_t n,int64_t h,int64_t w,int64_t c,int64_t r,const void* base,void* out) {
    ns_depth::Geometry shape{};ns_depth::Span a{},b{},o{};
    if(!gpu||dtype!=0||!ns_depth::geometry(n,h,w,c,r,shape)||
       !ns_depth::span(x,shape.expanded,a)||!ns_depth::span(base,shape.base,b)||
       !ns_depth::span(out,shape.expanded,o)||!ns_depth::disjoint(a,o)||!ns_depth::disjoint(b,o))
        return ns_fail("depth pixel shuffle: invalid dtype/geometry/span/alias");
    auto* g=static_cast<ns_gpu*>(gpu);
    NS_CU(hipSetDevice(g->dev));
    pixel_shuffle<<<unsigned((shape.expanded+255)/256),256,0,g->q>>>(
        static_cast<const float*>(x),n,h,w,c,r,static_cast<const float*>(base),static_cast<float*>(out));
    NS_LAUNCH_CHECK();return 0;
}
