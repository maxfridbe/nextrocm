#pragma once
#include <cstdint>
#include <limits>
namespace ns_depth {
constexpr uint64_t max_elements = (uint64_t(1) << 30) / sizeof(float);
struct Geometry { uint64_t base, expanded; };
inline bool multiply(uint64_t& value, int64_t factor) {
    if (factor <= 0 || uint64_t(factor) > max_elements / value) return false;
    value *= uint64_t(factor); return true;
}
inline bool geometry(int64_t n,int64_t h,int64_t w,int64_t c,int64_t r,Geometry& g) {
    uint64_t size=1;
    if(!multiply(size,n)||!multiply(size,h)||!multiply(size,w)||!multiply(size,c))return false;
    g.base=size;
    if(!multiply(size,r)||!multiply(size,r))return false;
    g.expanded=size;return true;
}
struct Span { uintptr_t begin,end; };
inline bool span(const void* p,uint64_t elements,Span& s) {
    const auto start=reinterpret_cast<uintptr_t>(p);
    const uint64_t bytes=elements*sizeof(float);
    if(!p || start%alignof(float) || !elements || elements>max_elements ||
       bytes>std::numeric_limits<uintptr_t>::max()-start)return false;
    s={start,start+uintptr_t(bytes)};return true;
}
inline bool disjoint(Span a,Span b){return a.end<=b.begin || b.end<=a.begin;}
}
