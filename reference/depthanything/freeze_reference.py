#!/usr/bin/env python3
"""Freeze complete CPU outputs and input identities before running the native candidate."""
import argparse,array,hashlib,json,math,sys
from pathlib import Path
from compare_strict import MODEL,REF_SCRIPT,validate_manifest

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def check(p,n):
 if p.stat().st_size!=n*4:raise ValueError('wrong byte length: '+str(p))
 a=array.array('f');a.frombytes(p.read_bytes())
 if a.itemsize!=4:raise ValueError('unsupported float width')
 if sys.byteorder!='little':a.byteswap()
 if not all(math.isfinite(x) for x in a):raise ValueError('nonfinite CPU array: '+str(p))
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('pictures',type=Path,nargs='+');a=p.parse_args()
 source=Path(__file__).with_name('ref.py')
 if sha(a.model)!=MODEL or sha(source)!=REF_SCRIPT:raise ValueError('wrong checkpoint/original oracle source')
 pins={str(a.model):MODEL,str(source):REF_SCRIPT};rows=[]
 for picture in a.pictures:
  stem=picture.stem;found=list(a.reference.glob(stem+'.ref.*.f32'))
  if len(found)!=1:raise ValueError('expected exactly one CPU depth array for '+stem)
  depth=found[0];w,h=map(int,depth.name.split('.')[-2].split('x'));inp=a.reference/f'{stem}.input.{w}x{h}.f32'
  for f in [picture,depth,inp]:pins[str(f)]=sha(f)
  check(inp,w*h*3);check(depth,w*h)
  rows.append(dict(stem=stem,width=w,height=h,input_sha256=pins[str(inp)],depth_sha256=pins[str(depth)],picture_sha256=pins[str(picture)]))
 m=dict(schema=1,model_sha256=MODEL,reference_script_sha256=REF_SCRIPT,fixtures=rows);validate_manifest(m)
 for name,digest in pins.items():
  if sha(Path(name))!=digest:raise ValueError('CPU input/output changed while freezing')
 with a.out.open('x') as f:json.dump(m,f,indent=2);f.write('\n')
 print(sha(a.out))
if __name__=='__main__':main()
