"""Portable CPU-only donor oracle. Explicit assets; no downloads or native imports."""
import argparse,hashlib,importlib.util,importlib.metadata,inspect,json,pathlib,struct,time
ROOT=pathlib.Path(__file__).resolve().parent
SOURCE_SHA='8adc2b9e22564da856ebd875b4badafb8bba0e63d0d46a07850be12a7ae7a00f'
HF_SHA='2f2f22af459cbdf823bfd2deba38ad30992413742705fad325eeff2f80aac5d2'
KEY_SHA='ac7800190af65e7dd51f6286d851c6cf362b93177106daddde1a5d744e43de34'
MODELS={'49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30':'Q8_0','1ca0d083937afb71f6d8b21b509e99ffa03d16a9d94ac949dbdd75240357d4de':'BF16'}
def sha(p):
 with pathlib.Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok,message):
 if not ok:raise ValueError(message)
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--model',type=pathlib.Path,required=True);a.add_argument('--key',type=pathlib.Path,required=True);a.add_argument('--out',type=pathlib.Path,required=True);a.add_argument('--source',type=pathlib.Path,default=ROOT/'sources/qwen35_dense_reference.py');a.add_argument('--cases',type=pathlib.Path,help='JSON list of {input_ids:[...]}, or official raw tokenizer fixture');a.add_argument('--mode',choices=['fp32','fp16kv','both'],default='both');args=a.parse_args()
 require(sha(args.source)==SOURCE_SHA,'original oracle changed');require(sha(ROOT/'sources/modeling_qwen3_5.py')==HF_SHA,'HF equation source changed')
 model_sha=sha(args.model);require(model_sha in MODELS,'unknown model pin');require(sha(args.key)==KEY_SHA,'key pin')
 inputs=[args.model,args.key,args.source,pathlib.Path(__file__),ROOT/'fused_weight_views.py',ROOT/'sources/modeling_qwen3_5.py']
 if args.cases:inputs.append(args.cases)
 before={str(p.resolve()):sha(p) for p in inputs}
 spec=importlib.util.spec_from_file_location('original_oracle',args.source);o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
 import numpy as np
 import torch
 from fused_weight_views import weight_class
 torch.set_num_threads(4);torch.set_default_device('cpu')
 raw=o.Weights(args.model);meta={n:f.contents() for n,f in raw.reader.fields.items() if n.startswith('qwen35.') or n=='general.architecture'};c=o.config(meta)
 require(c['layers']==25 and meta['qwen35.nextn_predict_layers']==1,'unexpected main/draft geometry');c['layers']-=1;del raw
 w=weight_class(o.Weights)(args.model,c)
 with args.key.open('rb') as f:
  size=struct.unpack('<Q',f.read(8))[0];require(size<1048576,'key header size');header=json.loads(f.read(size));payload=f.read()
 def tensor(name,shape):
  d=header[name];require(d['dtype']=='F32' and d['shape']==shape,'key shape/type');start,end=d['data_offsets'];require(0<=start<end<=len(payload),'key extent')
  v=np.frombuffer(payload[start:end],dtype='<f4').reshape(shape).copy();require(np.isfinite(v).all(),'key nonfinite');return torch.from_numpy(v)
 R,dm,tm,scale=tensor('R',[1024,5120]),tensor('donor_mean',[1024]),tensor('target_mean',[5120]),tensor('scale',[1])
 if args.cases:
  cases=json.loads(args.cases.read_text());cases=cases['raw'] if isinstance(cases,dict) else cases
 else:cases=[{'input_ids':[1+(i*7919)%100000 for i in range(n)]} for n in [1,8,17,33]]
 require(isinstance(cases,list) and 0<len(cases)<=32,'case count')
 for case in cases:
  ids=case['input_ids'];require(isinstance(ids,list) and 0<len(ids)<=512 and all(type(i)==int and 0<=i<248320 for i in ids),'token IDs')
 args.out.mkdir(parents=True,exist_ok=False)
 report={'status':'CPU_REFERENCE_ONLY','model_sha256':model_sha,'weight_type':MODELS[model_sha],'key_sha256':KEY_SHA,'source_sha256':SOURCE_SHA,'hf_source_sha256':HF_SHA,'config':c,'input_pins':before,'cases':[],'versions':{k:importlib.metadata.version(k) for k in ['torch','numpy','gguf-connector']},'dequantizer_sha256':sha(inspect.getfile(w.dequantize)),'scope':'F32 CPU equations over pinned Q8 or BF16 GGUF weights; not actual BF16 activations, native equivalence, or H3 quality'}
 for index,case in enumerate(cases):
  ids=case['input_ids']
  for mode in ['fp32','fp16kv'] if args.mode=='both' else [args.mode]:
   target=args.out/f'case{index}-{mode}';target.mkdir();files={};hidden=[]
   def save(name,x):
    value=x.detach().float().cpu().contiguous().numpy();require(np.isfinite(value).all(),name+' nonfinite');p=target/(name+'.f32');p.write_bytes(value.astype('<f4').tobytes());files[name]={'shape':list(value.shape),'sha256':sha(p),'file':str(p.relative_to(args.out))}
   def tap(name,x):
    if name=='inp_embd' or name.startswith('l_out-') or name=='result_norm':save(name,x)
    if name=='result_norm':hidden.append(x.clone())
   start=time.monotonic();logits=o.forward(w,c,ids,tap,kv=mode);require(len(hidden)==1,'normalized rows missing');save('last_logits',logits)
   projected=((hidden[0].double()-dm.double())@R.double())*scale.double()+tm.double();save('projection_f64_rounded',projected)
   record={'ids':ids,'mode':mode,'files':files,'seconds':time.monotonic()-start};report['cases'].append(record);(target/'manifest.json').write_text(json.dumps(record,indent=2)+'\n');print(index,mode,'complete',flush=True)
 require(all(sha(p)==h for p,h in before.items()),'input changed');(args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
