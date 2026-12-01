"""Prospective full-array native donor/projection gates. No native code imported."""
import argparse,hashlib,json,math,pathlib,struct
import numpy as np
ROOT=pathlib.Path(__file__).parent
KEY_SHA='ac7800190af65e7dd51f6286d851c6cf362b93177106daddde1a5d744e43de34'
# CPU report authority is supplied explicitly by the caller.
def require(ok,why):
 if not ok:raise ValueError(why)
def sha(p):
 with pathlib.Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def gamma(n,u):return n*u/(1-n*u)
def key_arrays(path):
 require(sha(path)==KEY_SHA,'key pin')
 with path.open('rb') as f:
  size=struct.unpack('<Q',f.read(8))[0];require(size<1048576,'header size');h=json.loads(f.read(size));raw=f.read()
 out=[]
 for name,shape in [('R',[1024,5120]),('donor_mean',[1024]),('target_mean',[5120]),('scale',[1])]:
  d=h[name];require(d['dtype']=='F32' and d['shape']==shape,'key shape/type');a,b=d['data_offsets'];require(0<=a<b<=len(raw) and b-a==math.prod(shape)*4,'key extent');v=np.frombuffer(raw[a:b],dtype='<f4').reshape(shape).astype(np.float64);require(np.isfinite(v).all(),'key nonfinite');out.append(v)
 require(out[3].item()==1.,'this prospective bound requires exact scale=1')
 return out[:3]
def load(p,shape):
 raw=p.read_bytes();require(len(raw)==math.prod(shape)*4,'array size: '+str(p));a=np.frombuffer(raw,dtype='<f4').reshape(shape).astype(np.float64);require(np.isfinite(a).all(),'nonfinite: '+str(p));return a
def projection_reference(x,r,dm,tm):
 # Sequential F64 bias fold reproduces only specified data rounding, not native code.
 sums=np.zeros(5120,dtype=np.float64)
 for k in range(1024):sums+=dm[k]*r[k]
 bias64=tm-sums;bias32=bias64.astype(np.float32).astype(np.float64)
 oracle=(x-dm)@r+tm
 dot=x@r;sumabs=np.abs(x)@np.abs(r)
 bias_round=np.abs(bias32-bias64)
 # 4 multiply/add iterations per lane + eight reduction levels + conservative step.
 g=gamma(2*math.ceil(1024/256)+8+1,2**-24)
 reduction=g*sumabs
 addition=2**-24*(np.abs(dot)+reduction+np.abs(bias32))
 # Cover F64 centering, bias fold, dot/reference summations, and gradual underflow.
 f64=gamma(1030,2**-53)*(sumabs+np.abs(dm)@np.abs(r)+np.abs(tm)+np.abs(oracle))*4
 # gfx803 may flush subnormal operands/intermediates; cover minimum-normal scale.
 underflow=4096*2**-126*(1+np.abs(r).sum(axis=0)+np.abs(x).sum(axis=1)[:,None])
 gpu_bound=reduction+addition+bias_round+f64+underflow
 host_bound=bias_round+2**-24*(np.abs(dot)+np.abs(bias32))+f64+underflow
 return oracle,gpu_bound,host_bound

def compare(native,cpu_report,key,cpu_sha):
 require(sha(cpu_report)==cpu_sha,'CPU report external authority pin')
 nr=native/'report.json';native_raw=nr.read_bytes();native_report_sha=hashlib.sha256(native_raw).hexdigest();d=json.loads(native_raw);cpu=json.loads(cpu_report.read_text())
 require(cpu.get('model_sha256')=='49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30','native comparison requires pinned Q8 CPU model')
 ids=d['ids'];require(isinstance(ids,list) and all(type(i)==int for i in ids),'invalid IDs')
 cases=[c for c in cpu['cases'] if c['ids']==ids and c['mode']=='fp16kv'];require(len(cases)==1,'missing exact CPU fp16KV case');case=cases[0];n=len(ids)
 names={'inp_embd','result_norm'}|{f'l_out-{i}' for i in range(24)}
 allnames=names|{'projection_gpu','projection_folded_host_f64'}
 require(d.get('status')=='CAPTURE_ONLY' and d.get('sink')=='disabled' and d.get('donor_width')==1024 and d.get('target_width')==5120,'native capture contract')
 require(len(d['files'])==len(allnames) and set(d['files'])==allnames,'native reported coverage')
 require({p.name for p in native.iterdir()}=={'report.json'}|{k+'.f32' for k in allnames},'native directory coverage')
 def cpu_file(name):
  path=pathlib.Path(case['files'][name]['file'])
  return path if path.is_absolute() else cpu_report.parent/path
 paths=[nr,cpu_report,key,pathlib.Path(__file__)]+[native/(k+'.f32') for k in allnames]+[cpu_file(k) for k in names]
 before={str(p):sha(p) for p in paths};require(before[str(nr)]==native_report_sha,'native report changed before pin');require(before[str(cpu_report)]==cpu_sha and before[str(key)]==KEY_SHA,'authority changed')
 r,dm,tm=key_arrays(key);result={'status':'PASS','scope':'same Q8 donor vs independent fp16KV CPU; GPU projection vs unfused F64 of actual native norm. No BF16/H3 quality claim.','ids':ids,'inputs':before,'donor':{}}
 arrays={}
 for name in sorted(names):
  f=case['files'][name];require(f['shape']==[n,1024] and sha(cpu_file(name))==f['sha256'],'CPU array manifest')
  a=load(native/(name+'.f32'),[n,1024]);b=load(cpu_file(name),[n,1024]);e=np.abs(a-b);bound=.05+.01*np.abs(b);passed=bool(np.all(e<=bound));arrays[name]=a
  result['donor'][name]={'passed':passed,'max_abs':float(e.max()),'violations':int(np.count_nonzero(e>bound))}
 oracle,gb,hb=projection_reference(arrays['result_norm'],r,dm,tm);result['projection']={}
 for name,bound in [('projection_gpu',gb),('projection_folded_host_f64',hb)]:
  a=load(native/(name+'.f32'),[n,5120]);e=np.abs(a-oracle);result['projection'][name]={'passed':bool(np.all(e<=bound)),'max_abs':float(e.max()),'max_bound':float(bound.max()),'max_error_to_bound':float(np.max(e/bound)),'violations':int(np.count_nonzero(e>bound))}
 if not all(v['passed'] for group in ['donor','projection'] for v in result[group].values()):result['status']='FAIL'
 require(all(sha(p)==h for p,h in before.items()),'input changed during comparison')
 return result
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('native',type=pathlib.Path);a.add_argument('--cpu-report',type=pathlib.Path,required=True);a.add_argument('--key',type=pathlib.Path,required=True);a.add_argument('--out',type=pathlib.Path,required=True);a.add_argument('--cpu-report-sha256',required=True);args=a.parse_args()
 result=compare(args.native,args.cpu_report,args.key,args.cpu_report_sha256)
 with args.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 raise SystemExit(0 if result['status']=='PASS' else 1)
