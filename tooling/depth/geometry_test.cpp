#include "../../kernels/image/depthanything/depth_geometry.hpp"
#include <cassert>
#include <climits>
#include <iostream>
int main(){
 using namespace ns_depth;
 Geometry g{};
 assert(geometry(1,37,37,48,4,g)&&g.base==65712&&g.expanded==1051392);
 assert(geometry(2,3,5,7,2,g)&&g.base==210&&g.expanded==840);
 assert(!geometry(0,1,1,1,1,g));assert(!geometry(1,-1,1,1,1,g));
 assert(!geometry(1,1,1,1,0,g));assert(!geometry(INT64_MAX,2,2,2,2,g));
 assert(!geometry(1,1,1,1,INT64_MAX,g));
 assert(geometry(1,1,1,max_elements,1,g));assert(!geometry(1,1,1,max_elements,2,g));
 alignas(4) float data[64]{};Span a{},b{};
 assert(span(data,32,a)&&span(data+32,32,b)&&disjoint(a,b));
 assert(span(data+31,32,b)&&!disjoint(a,b));assert(!span(nullptr,1,b));
 assert(!span(reinterpret_cast<char*>(data)+1,1,b));
 assert(!span(reinterpret_cast<void*>(UINTPTR_MAX-3),2,b));
 assert(!span(data,max_elements+1,b));
 std::cout<<"PASS geometry/span bounds; no GPU or numerical claim\n";
}
