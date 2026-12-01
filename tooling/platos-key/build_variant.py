"""Explicit opt-in Plato's Key Q8 variant; never installs or edits a silo catalogue."""
import argparse,hashlib,json,pathlib,subprocess
p=argparse.ArgumentParser();p.add_argument('--arch',choices=['gfx803','gfx1035'],required=True)
p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--hipcc',default='hipcc')
p.add_argument('--diagnostic-runtime',action='store_true',help='also link the private three-control operator runtime')
a=p.parse_args();root=pathlib.Path(__file__).resolve().parents[2];out=a.out.resolve()
if root==out or root in out.parents:raise ValueError('output must be outside repository')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(ok,text):
    if not ok:raise ValueError(text)
pins=json.loads((root/'tooling/platos-key/baseline-source-pins.json').read_text())
for name,h in pins.items():need(sha(root/name)==h,'baseline changed: '+name)
source=root/'kernels/llm/qwen35/two_rows.hip'
manifest=json.loads((root/'kernels/build-manifest.json').read_text())
units=manifest['units']
base=[u for u in units if u['source']=='kernels/llm/qwen35/qwen35.hip']
need(len(base)==1,'unique Qwen35 baseline required')
flags=base[0]['flags']
need(flags==['-Ikernels/ns','-std=c++17','-O2','-fPIC','-DNR_STARVECTOR_FFN_SMALL_M=1'],'unreviewed baseline floating-point flags')
before={name:sha(root/name) for name in pins}
before['kernels/llm/qwen35/two_rows.hip']=sha(source)
before['kernels/build-manifest.json']=sha(root/'kernels/build-manifest.json')
for name in ['tooling/platos-key/build_variant.py','tooling/platos-key/baseline-source-pins.json']:
    before[name]=sha(root/name)
out.mkdir(parents=True,exist_ok=False);commands=[]
def run(args):
    commands.append(args)
    with (out/'build.log').open('a') as f:subprocess.run(args,cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)
common=[a.hipcc,'--offload-arch='+a.arch,*flags]
obj=out/'two_rows.o'
run([*common,'-c',str(source),'-o',str(obj)])
run([*common,'--cuda-device-only','-S','-emit-llvm',str(source),'-o',str(out/'two_rows.ll')])
run([*common,'--cuda-device-only','-S',str(source),'-o',str(out/'two_rows.s')])
exports=out/'exports.map';exports.write_text('{ global: nq35_mv; local: *; };\n')
lib=out/'libnextrocm-qwen35@platos-two-rows.so'
run([a.hipcc,'--offload-arch='+a.arch,'-shared','-Wl,-Bsymbolic','-Wl,--version-script='+str(exports),str(obj),'-o',str(lib)])
symbols=subprocess.check_output(['nm','-D','--defined-only',str(lib)],text=True)
need({s.split()[-1] for s in symbols.splitlines()}=={'nq35_mv'},'unexpected exports')
(out/'defined.txt').write_text(symbols)
diagnostic=None
if a.diagnostic_runtime:
    objects=[str(obj)]
    for index,name in enumerate(['kernels/ns/ns.hip','kernels/llm/qwen35/scalar_fast.hip','kernels/llm/qwen35/batch.hip']):
        entries=[u for u in units if u['source']==name]
        need(len(entries)==1,'missing diagnostic unit '+name)
        unit_flags=list(entries[0]['flags'])
        if name=='kernels/ns/ns.hip':
            # The validated diagnostic ns object predates the generic recipe's
            # unused StarVector define. Reproduce its exact ordered flags.
            unit_flags=[f for f in unit_flags if f!='-DNR_STARVECTOR_FFN_SMALL_M=1']
            need(unit_flags==['-Ikernels/ns','-std=c++17','-O2','-fPIC'],'unreviewed diagnostic ns flags')
        target=out/f'diagnostic-{index}.o'
        run([a.hipcc,'--offload-arch='+a.arch,*unit_flags,'-c',name,'-o',str(target)])
        objects.append(str(target))
    diagnostic=out/'libplatos-operator-diagnostic.so'
    run([a.hipcc,'--offload-arch='+a.arch,'-shared',*objects,'-o',str(diagnostic)])
need(all(sha(root/name)==h for name,h in before.items()),'source changed during build')
(out/'build.json').write_text(json.dumps({'arch':a.arch,'commands':commands,'source_before_after':before,'runtime_sha256':sha(lib),'diagnostic_runtime_sha256':sha(diagnostic) if diagnostic else None,'exports':['nq35_mv'],'scope':'Compile-only optional Plato donor variant. No manifest generated, no installation, no general Qwen35 promotion. Hardware/model correctness and measured benefit require separate pinned receipts.'},indent=2)+'\n')
