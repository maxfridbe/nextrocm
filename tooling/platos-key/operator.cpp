// Standalone ABI validator. No HIP headers or framework inference dependency.
// Compile: c++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off
//          -Wall -Wextra -Werror operator.cpp -ldl -o operator
#include "kernels/ns/ns.h"
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
using Bytes=std::vector<uint8_t>;
using MV=int(*)(ns_gpu*,const void*,int,int,int,const float*,float*);
using Fast=int(*)(ns_gpu*,const void*,int,int,int,const float*,float*,int);
static void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
template<class T> T sym(void* h,const char* s){auto p=dlsym(h,s);require(p,s);return reinterpret_cast<T>(p);}
struct API {
    decltype(&ns_gpu_open) open; decltype(&ns_gpu_close) close;
    decltype(&ns_alloc) alloc; decltype(&ns_free) free;
    decltype(&ns_copy_to) to; decltype(&ns_copy_from) from;
    decltype(&ns_sync) sync; decltype(&ns_stamp) stamp;
    decltype(&ns_elapsed) elapsed; decltype(&ns_last_error) error;
    MV original,candidate;Fast fast;
    explicit API(void*h):open(sym<decltype(open)>(h,"ns_gpu_open")),close(sym<decltype(close)>(h,"ns_gpu_close")),
    alloc(sym<decltype(alloc)>(h,"ns_alloc")),free(sym<decltype(free)>(h,"ns_free")),
    to(sym<decltype(to)>(h,"ns_copy_to")),from(sym<decltype(from)>(h,"ns_copy_from")),
    sync(sym<decltype(sync)>(h,"ns_sync")),stamp(sym<decltype(stamp)>(h,"ns_stamp")),
    elapsed(sym<decltype(elapsed)>(h,"ns_elapsed")),error(sym<decltype(error)>(h,"ns_last_error")),
    original(sym<MV>(h,"nq35_mv_original")),candidate(sym<MV>(h,"nq35_mv")),fast(sym<Fast>(h,"nq35_mv_fast")){}
    void ck(int rc){if(rc)throw std::runtime_error(error());}
};
struct Context {
    API&a;ns_gpu*g=nullptr;
    explicit Context(API&api):a(api){a.ck(a.open(0,&g));}
    ~Context(){if(g)a.close(g);}
};
constexpr size_t G=256;
struct Buffer {
    API&a;ns_gpu*g;void*base=nullptr;size_t size;Bytes initial;
    Buffer(API&api,ns_gpu*ctx,const Bytes&payload):a(api),g(ctx),size(payload.size()),initial(size+2*G,0xa5){
        std::copy(payload.begin(),payload.end(),initial.begin()+G);
        a.ck(a.alloc(g,initial.size(),&base));
        try{a.ck(a.to(g,base,initial.data(),initial.size()));a.ck(a.sync(g));}
        catch(...){a.free(g,base);base=nullptr;throw;}
    }
    void*ptr(){return static_cast<uint8_t*>(base)+G;}
    Bytes all(){Bytes b(initial.size());a.ck(a.from(g,b.data(),base,b.size()));a.ck(a.sync(g));return b;}
    Bytes read(){auto b=all();require(std::equal(b.begin(),b.begin()+G,initial.begin()),"leading redzone");
        require(std::equal(b.end()-G,b.end(),initial.end()-G),"trailing redzone");return Bytes(b.begin()+G,b.end()-G);}
    void unchanged(){require(all()==initial,"input or guards changed");}
    void release(){if(base){a.ck(a.free(g,base));base=nullptr;}}
    ~Buffer(){if(base)a.free(g,base);}
};
static float half(uint16_t h){
    int e=(h>>10)&31,m=h&1023;require(e!=31,"nonfinite weight scale");
    float v=e?std::ldexp(float(1024+m),e-25):std::ldexp(float(m),-24);
    return h&32768?-v:v;
}
static float weight(const Bytes&w,size_t i){
    size_t p=(i/32)*34;uint16_t h=uint16_t(w[p])|uint16_t(w[p+1])<<8;
    int q=w[p+2+i%32];if(q>=128)q-=256;
    return half(h)*float(q);
}
static Bytes bytes(const std::vector<float>&v){Bytes b(v.size()*4);std::memcpy(b.data(),v.data(),b.size());return b;}
static uint32_t bits(float x){uint32_t b;std::memcpy(&b,&x,4);return b;}
static Bytes synthetic(int rows,int cols){
    Bytes w(size_t(rows)*cols/32*34);uint32_t s=12345;
    const uint16_t scales[]={0x2800,0x9400,0,0x8000,1,0x3400};
    for(size_t b=0;b<w.size()/34;++b){auto h=scales[b%6];w[b*34]=h&255;w[b*34+1]=h>>8;
        for(int j=0;j<32;++j){s=s*1664525u+1013904223u;w[b*34+2+j]=uint8_t(s>>24);}}
    return w;
}
static void case_run(API&a,ns_gpu*g,const Bytes&w,int rows,int cols,int pattern){
    require(w.size()==size_t(rows)*cols/32*34,"weight size");
    std::vector<float>x(cols);for(int i=0;i<cols;++i){
        x[i]=pattern==0?float((i*13)%127-63)/64.f:
             pattern==1?((i%2)?-1.f:1.f):pattern==2?((i%7)?0.f:-0.f):float((i*29)%31-15)/512.f;}
    Buffer bw(a,g,w),bx(a,g,bytes(x)),b0(a,g,Bytes(rows*4,0xa5)),b1(a,g,Bytes(rows*4,0xa5)),b2(a,g,Bytes(rows*4,0xa5));
    auto launch=[&](int mode){auto yy=static_cast<float*>((mode==0?b0:mode==1?b1:b2).ptr());
        auto xx=static_cast<const float*>(bx.ptr());
        return mode==0?a.original(g,bw.ptr(),8,rows,cols,xx,yy):
               mode==1?a.fast(g,bw.ptr(),8,rows,cols,xx,yy,1):a.candidate(g,bw.ptr(),8,rows,cols,xx,yy);};
    for(int m=0;m<3;++m){a.ck(launch(m));}
    a.ck(a.sync(g));
    auto baseline=b0.read();require(b1.read()==baseline,"specialized baseline bits");require(b2.read()==baseline,"two row bits");
    // Independent full-row decoded F64 dot. Bound declared prospectively;
    // bitwise original equality remains the primary acceptance condition.
    const double u=std::ldexp(1.,-24), n=2.*std::ceil(cols/256.)+10;
    const double gamma=n*u/(1-n*u);
    for(int row=0;row<rows;++row){double ref=0,sumabs=0;
        for(int i=0;i<cols;++i){double p=double(weight(w,size_t(row)*cols+i))*double(x[i]);ref+=p;sumabs+=std::abs(p);}
        float got;std::memcpy(&got,baseline.data()+row*4,4);require(std::isfinite(got),"nonfinite output");
        require(std::abs(double(got)-ref)<=gamma*sumabs+double(cols+32)*std::ldexp(1.,-149),"F64 bound");
    }
    std::array<std::vector<double>,3> timings;
    for(int repeat=0;repeat<5;++repeat)for(int k=0;k<3;++k){int mode=(k+repeat)%3;int64_t t0,t1;double ns;
        a.ck(a.stamp(g,&t0));a.ck(launch(mode));a.ck(a.stamp(g,&t1));a.ck(a.elapsed(g,t0,t1,&ns));
        require(std::isfinite(ns)&&ns>=0,"invalid timing");timings[mode].push_back(ns);
        require((mode==0?b0:mode==1?b1:b2).read()==baseline,"repeat bits");}
    bw.unchanged();bx.unchanged();b0.read();b1.read();b2.read();
    std::cout<<"{\"rows\":"<<rows<<",\"cols\":"<<cols<<",\"pattern\":"<<pattern<<",\"fullbits\":true,\"f64_rows\":"<<rows<<",\"event_ns\":[";
    for(int m=0;m<3;++m){if(m)std::cout<<',';std::cout<<'[';for(int k=0;k<5;++k){if(k)std::cout<<',';std::cout<<timings[m][k];}std::cout<<']';}std::cout<<"]}"<<std::endl;
    b2.release();b1.release();b0.release();bx.release();bw.release();a.ck(a.sync(g));
}
static void rejected(API&a,ns_gpu*g){
    Buffer w(a,g,synthetic(3,32)),x(a,g,bytes(std::vector<float>(32,1.f))),y(a,g,Bytes(12,0xa5));
    const auto xp=static_cast<const float*>(x.ptr());auto yp=static_cast<float*>(y.ptr());
    const auto bad=[&](ns_gpu*ctx,const void*wp,int rows,int cols,const float*xx,float*yy){
        require(a.candidate(ctx,wp,8,rows,cols,xx,yy)!=0,"invalid accepted");
        a.ck(a.sync(g));w.unchanged();x.unchanged();y.unchanged();};
    bad(nullptr,w.ptr(),3,32,xp,yp);bad(g,nullptr,3,32,xp,yp);
    bad(g,w.ptr(),3,32,nullptr,yp);bad(g,w.ptr(),3,32,xp,nullptr);
    for(int n:{0,-1,std::numeric_limits<int>::max()})bad(g,w.ptr(),n,32,xp,yp);
    for(int n:{0,-1,31,33,std::numeric_limits<int>::max()})bad(g,w.ptr(),3,n,xp,yp);
    bad(g,static_cast<uint8_t*>(w.ptr())+1,3,32,xp,yp);
    bad(g,w.ptr(),3,32,reinterpret_cast<const float*>(static_cast<const uint8_t*>(x.ptr())+1),yp);
    bad(g,w.ptr(),3,32,xp,reinterpret_cast<float*>(static_cast<uint8_t*>(y.ptr())+1));
    // Recovery is a full output comparison after all 15 rejects.
    Buffer ref(a,g,Bytes(12,0xa5));
    a.ck(a.original(g,w.ptr(),8,3,32,xp,static_cast<float*>(ref.ptr())));
    a.ck(a.candidate(g,w.ptr(),8,3,32,xp,yp));a.ck(a.sync(g));
    require(y.read()==ref.read(),"recovery output");w.unchanged();x.unchanged();
    ref.release();y.release();x.release();w.release();a.ck(a.sync(g));
    // Non-Q8 dispatch must use the unchanged original entry point.
    std::vector<float> fw(3*32),fx(32);for(size_t i=0;i<fw.size();++i)fw[i]=float(int(i%17)-8)/16.f;
    for(int i=0;i<32;++i)fx[i]=float(i-16)/32.f;
    Buffer fwb(a,g,bytes(fw)),fxb(a,g,bytes(fx)),ya(a,g,Bytes(12,0xa5)),yb(a,g,Bytes(12,0xa5));
    a.ck(a.original(g,fwb.ptr(),0,3,32,static_cast<float*>(fxb.ptr()),static_cast<float*>(ya.ptr())));
    a.ck(a.candidate(g,fwb.ptr(),0,3,32,static_cast<float*>(fxb.ptr()),static_cast<float*>(yb.ptr())));
    a.ck(a.sync(g));require(ya.read()==yb.read(),"nonQ8 fallback bits");fwb.unchanged();fxb.unchanged();
    yb.release();ya.release();fxb.release();fwb.release();a.ck(a.sync(g));
    std::cout<<"REJECTS_PASS 15 full-no-write/recovery; F32 fallback bits PASS\n";
}
int main(int argc,char**argv){try{
    if(argc==2&&std::string(argv[1])=="--cpu-only"){
        require(bits(half(0x8000))==0x80000000u,"negative zero");require(half(1)==std::ldexp(1.f,-24),"subnormal");
        for(int rows:{1,2,3,7,255,256,257})for(int cols:{32,224,256,288,1024}){
            std::vector<int> owned(rows);for(int b=0;b<(rows+1)/2;++b)for(int j=0;j<2;++j)if(b*2+j<rows)owned[b*2+j]++;
            require(std::all_of(owned.begin(),owned.end(),[](int n){return n==1;}),"ownership");require(synthetic(rows,cols).size()==size_t(rows)*cols/32*34,"packed bytes");}
        std::cout<<"CPU_HELPERS_PASS\n";return 0;
    }
    require(argc==2||argc==5,"operator RUNTIME [ROWS COLS Q8_FILE]; NS_PROFILE=gpu required");
    void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);require(h,dlerror()?"dlopen failed":"dlopen");API a(h);
    {Context ctx(a);rejected(a,ctx.g);
    if(argc==5){int rows=std::stoi(argv[2]),cols=std::stoi(argv[3]);require(rows>0&&cols>0&&cols%32==0&&int64_t(rows)*cols<300000000,"geometry bound");
        std::ifstream f(argv[4],std::ios::binary);require(bool(f),"weights open");Bytes w((std::istreambuf_iterator<char>(f)),{});for(int p=0;p<4;++p)case_run(a,ctx.g,w,rows,cols,p);
    }else for(int rows:{1,2,3,7,255,256,257})for(int cols:{32,224,256,288,1024})for(int p=0;p<4;++p)case_run(a,ctx.g,synthetic(rows,cols),rows,cols,p);
    // Outside all measured intervals: retain the context long enough for the
    // external watchdog to observe driver allocations even for a tiny matrix.
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    }
    require(dlclose(h)==0,"dlclose");std::cout<<"NUMERIC_COMPLETE: fullbits/F64/repeat/redzones; successful explicit frees, no allocator-counter ABI claim\n";
    return 0;
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<std::endl;return 1;}}
