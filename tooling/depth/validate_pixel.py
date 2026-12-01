#!/usr/bin/env python3
"""Standalone stdlib GPU operator gate; caller supplies externally pinned runtime.
External watchdog/identity/memory limits are required. Never launches itself.
"""
import argparse,ctypes as C,hashlib,json,struct,itertools
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('runtime',type=Path);p.add_argument('runtime_sha256');p.add_argument('out',type=Path);a=p.parse_args()
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
if sha(a.runtime)!=a.runtime_sha256:raise RuntimeError('runtime pin mismatch')
a.out.mkdir(exist_ok=False)
lib=C.CDLL(str(a.runtime));P=C.c_void_p;I=C.c_int64

def bind(name,args,ret=C.c_int):
 f=getattr(lib,name);f.argtypes=args;f.restype=ret;return f
open_gpu=bind('ns_gpu_open',[C.c_int,C.POINTER(P)]);close_gpu=bind('ns_gpu_close',[P],None)
alloc=bind('ns_alloc',[P,C.c_size_t,C.POINTER(P)]);free=bind('ns_free',[P,P]);sync=bind('ns_sync',[P])
to=bind('ns_copy_to',[P,P,P,C.c_size_t]);fr=bind('ns_copy_from',[P,P,P,C.c_size_t])
stats=bind('nr_allocation_stats',[P,C.POINTER(C.c_uint64),C.POINTER(C.c_uint64)])
op=bind('ns_depth_pixel_shuffle_add',[P,P,C.c_int,I,I,I,I,I,P,P])
g=P();buffers=[];report={'status':'INCOMPLETE','cases':[],'runtime_sha256':a.runtime_sha256,'numeric_scope':'pixel shuffle only'}
def ok(rc):
 if rc:raise RuntimeError('native return '+str(rc))
def upload(blob):
 q=P();ok(alloc(g,len(blob),C.byref(q)));buffers.append(q)
 buf=C.create_string_buffer(blob);ok(to(g,q,buf,len(blob)));ok(sync(g));return q

def read(q,n):
 buf=C.create_string_buffer(n);ok(fr(g,buf,q,n));ok(sync(g));return buf.raw

def drop():
 while buffers:
  q=buffers[-1];ok(free(g,q));buffers.pop()

def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def pack(xs):return struct.pack('<'+'f'*len(xs),*xs)
guard=b'\x6a'*64
try:
 ok(open_gpu(0,C.byref(g)))
 live=C.c_uint64();peak=C.c_uint64();ok(stats(g,C.byref(live),C.byref(peak)))
 if live.value:raise RuntimeError('nonzero initial allocation')
 cases=[(n,h,w,c,r) for n,h,w,c in [(1,1,1,1),(2,3,5,7),(1,7,2,17),(1,1,9,3),(1,37,37,48)] for r in [1,2,4]]
 for n,h,w,c,r in cases:
  count=n*h*w*c;expanded=count*r*r
  x=[f32(((i*17)%113-56)*.03125) for i in range(expanded)]
  base=[f32(((i*13)%47-23)*.0625) for i in range(count)]
  expected=[None]*expanded
  # Independent scatter formulation, rather than inverse output-index mapping.
  for batch,y,xx,ch,iy,ix in itertools.product(range(n),range(h),range(w),range(c),range(r),range(r)):
   source=((((batch*h+y)*w+xx)*c+ch)*r+iy)*r+ix
   dst=(((batch*h*r+y*r+iy)*w*r+xx*r+ix)*c+ch)
   expected[dst]=f32(x[source]+base[((batch*h+y)*w+xx)*c+ch])
  if any(v is None for v in expected):raise RuntimeError('oracle ownership hole')
  xb=guard+pack(x)+guard;bb=guard+pack(base)+guard;yb=guard+b'\x45'*(expanded*4)+guard
  xp,bp,yp=upload(xb),upload(bb),upload(yb)
  args=[g,P(xp.value+64),0,n,h,w,c,r,P(bp.value+64),P(yp.value+64)]
  want=guard+pack(expected)+guard
  for repeat in range(2):
   ok(op(*args));ok(sync(g))
   if read(yp,len(want))!=want:raise RuntimeError('full F32/output guard mismatch')
  if read(xp,len(xb))!=xb or read(bp,len(bb))!=bb:raise RuntimeError('input changed')
  (a.out/('case-'+str(len(report['cases']))+'.f32')).write_bytes(want[64:-64])
  report['cases'].append({'shape':[n,h,w,c,r],'values':expanded,'full_bits':True})
  drop()
 # Guard rejection and valid recovery use independent small allocations.
 xb=guard+pack([1.0]*16)+guard;bb=guard+pack([2.0]*4)+guard;yb=guard+pack([-17.0]*16)+guard
 xp,bp,yp=upload(xb),upload(bb),upload(yb)
 args=[g,P(xp.value+64),0,1,1,1,4,2,P(bp.value+64),P(yp.value+64)]
 invalid=[]
 for index,value in [(0,None),(1,None),(2,1),(2,-1),(3,0),(4,-1),(5,0),(6,0),(7,0),(7,2**63-1),(3,2**63-1),(8,None),(9,None),(1,P(xp.value+65)),(9,P(yp.value+65)),(9,P(xp.value+64)),(9,P(bp.value+64)),(9,P(xp.value+68)),(1,P(2**64-4))]:
  bad=list(args);bad[index]=value;invalid.append(bad)
 for bad in invalid:
  if op(*bad)==0:raise RuntimeError('invalid arguments accepted')
  ok(sync(g))
  if read(xp,len(xb))!=xb or read(bp,len(bb))!=bb or read(yp,len(yb))!=yb:raise RuntimeError('reject wrote buffers')
 ok(op(*args));ok(sync(g))
 if read(yp,len(yb))!=guard+pack([3.0]*16)+guard:raise RuntimeError('recovery mismatch')
 if read(xp,len(xb))!=xb or read(bp,len(bb))!=bb:raise RuntimeError('recovery input changed')
 drop();ok(stats(g,C.byref(live),C.byref(peak)))
 if live.value or peak.value>32*1024*1024:raise RuntimeError('allocation cap/drop failure')
 if sha(a.runtime)!=a.runtime_sha256:raise RuntimeError('runtime changed')
 report.update(status='PIXEL_OPERATOR_PASS',invalid_cases=len(invalid),tracked_live=live.value,tracked_peak=peak.value)
finally:
 try:drop()
 finally:
  if g:close_gpu(g)
  (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
