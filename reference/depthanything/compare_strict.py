#!/usr/bin/env python3
"""Prospective full-array gate set prospectively by the parent before GPU output review.
Not an upstream executable acceptance policy. Frozen before ROCm output review.
Manifest required: schema=1, model_sha256, reference_script_sha256,
fixtures=[{stem,width,height,input_sha256,depth_sha256,picture_sha256}] (at least four; externally pinned manifest fixes the exact set).
Reference/native paths follow original ref.py. External run receipt binds actual
model/executable/runtime; this tool checks arrays, not GPU memory/lifecycle.
"""
import argparse, array, hashlib, json, math, pathlib, re, sys
MODEL='3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70'
REF_SCRIPT='d4ca3b00d88dba967dfb04276167f15c4de1cb7f83ae91c374b47742179e02e2'
INPUT_ABS=1e-6
DEPTH_RANGE=1e-4

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def load(p,count):
 if p.stat().st_size!=count*4:raise ValueError('wrong complete byte length: '+str(p))
 a=array.array('f');a.frombytes(p.read_bytes())
 if a.itemsize!=4:raise ValueError('unsupported native float width')
 if sys.byteorder!='little':a.byteswap()
 if not all(math.isfinite(x) for x in a):raise ValueError('nonfinite array: '+str(p))
 return a

def validate_manifest(m):
 if m.get('schema')!=1 or m.get('model_sha256')!=MODEL or m.get('reference_script_sha256')!=REF_SCRIPT:raise ValueError('wrong model/reference authority')
 fs=m.get('fixtures');seen=set()
 if not isinstance(fs,list) or len(fs)<4:raise ValueError('at least four predeclared fixtures required')
 for f in fs:
  stem=f['stem'];w=f['width'];h=f['height']
  if not isinstance(stem,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',stem) or stem in seen:raise ValueError('invalid/duplicate fixture stem')
  if any(type(v)is not int or v<=0 or v>4096 or v%14 for v in [w,h]):raise ValueError('invalid dimensions')
  if any(not re.fullmatch('[0-9a-f]{64}',f[k]) for k in ['input_sha256','depth_sha256','picture_sha256']):raise ValueError('missing source/reference hash')
  seen.add(stem)
 return fs

def compare(manifest,ref,native,expected_manifest_sha=None):
 before={str(manifest):digest(manifest),str(pathlib.Path(__file__)):digest(pathlib.Path(__file__))}
 if expected_manifest_sha is not None and before[str(manifest)]!=expected_manifest_sha:raise ValueError('frozen manifest SHA mismatch')
 m=json.loads(manifest.read_text());fixtures=validate_manifest(m)
 paths=[]
 for f in fixtures:
  name=f"{f['stem']}.{f['width']}x{f['height']}.f32"
  paths.extend([(ref/(name.replace('.', '.input.',1)),f['input_sha256']), (ref/(name.replace('.', '.ref.',1)),f['depth_sha256']), (native/(name.replace('.', '.input.',1)),None),(native/name,None)])
 for p,expected in paths:
  sha=digest(p);before[str(p)]=sha
  if expected and sha!=expected:raise ValueError('reference SHA mismatch: '+str(p))
 rows=[]
 for i,f in enumerate(fixtures):
  count=f['width']*f['height'];rp,rd,np,nd=[x[0] for x in paths[i*4:i*4+4]]
  x,y=load(rp,count*3),load(np,count*3)
  input_error=max(abs(a-b) for a,b in zip(x,y))
  x,y=load(rd,count),load(nd,count)
  span=max(x)-min(x);err=max(abs(a-b) for a,b in zip(x,y));mean=sum(abs(a-b) for a,b in zip(x,y))/count
  passed=input_error<=INPUT_ABS and (err==0 if span==0 else err/span<=DEPTH_RANGE)
  rows.append(dict(stem=f['stem'],values=count,input_max_absolute=input_error,depth_max_absolute=err,depth_mean_absolute=mean,reference_span=span,depth_max_over_range=err/span if span else None,pass_gate=passed))
 for p,sha in before.items():
  if digest(pathlib.Path(p))!=sha:raise ValueError('input/source changed during comparison: '+p)
 return dict(status='PASS' if all(r['pass_gate'] for r in rows) else 'FAIL',scope='All externally declared complete finite F32 input/depth arrays only; external model/run pins, memory, cleanup and API proof required',authority='Parent-frozen prospective limits: input1e-6/depth-range1e-4; CUDA1.5e-5 is an observation, not an upstream acceptance threshold',input_absolute_limit=INPUT_ABS,depth_range_limit=DEPTH_RANGE,zero_span_rule='exact',fixtures=rows,checked_sha256=before)

def main():
 p=argparse.ArgumentParser();p.add_argument('manifest',type=pathlib.Path);p.add_argument('reference',type=pathlib.Path);p.add_argument('native',type=pathlib.Path);p.add_argument('--output',required=True,type=pathlib.Path);p.add_argument('--manifest-sha256',required=True);a=p.parse_args()
 with a.output.open('x') as out:
  try:r=compare(a.manifest,a.reference,a.native,a.manifest_sha256)
  except Exception as e:r=dict(status='INCOMPLETE',error=str(e))
  json.dump(r,out,indent=2);out.write('\n')
 return 0 if r['status']=='PASS' else 1
if __name__=='__main__':sys.exit(main())
