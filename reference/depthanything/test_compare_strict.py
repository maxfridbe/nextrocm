import array, copy, importlib.util, json, pathlib, tempfile, unittest
s=importlib.util.spec_from_file_location('c',pathlib.Path(__file__).with_name('compare_strict.py'));c=importlib.util.module_from_spec(s);s.loader.exec_module(c)
class Tests(unittest.TestCase):
 def fixture(self,d):
  root=pathlib.Path(d);ref=root/'ref';native=root/'native';ref.mkdir();native.mkdir();fs=[]
  for n in range(7):
   stem='case'+str(n);inp=array.array('f',[0.]*588).tobytes();dep=array.array('f',range(196)).tobytes()
   for p,b in [(ref/f'{stem}.input.14x14.f32',inp),(native/f'{stem}.input.14x14.f32',inp),(ref/f'{stem}.ref.14x14.f32',dep),(native/f'{stem}.14x14.f32',dep)]:p.write_bytes(b)
   fs.append(dict(stem=stem,width=14,height=14,input_sha256=c.digest(ref/f'{stem}.input.14x14.f32'),depth_sha256=c.digest(ref/f'{stem}.ref.14x14.f32'),picture_sha256='a'*64))
  m=root/'manifest.json';m.write_text(json.dumps(dict(schema=1,model_sha256=c.MODEL,reference_script_sha256=c.REF_SCRIPT,fixtures=fs)))
  return m,ref,native
 def test_exact(self):
  with tempfile.TemporaryDirectory() as d:self.assertEqual(c.compare(*self.fixture(d))['status'],'PASS')
 def test_error_not_averaged(self):
  with tempfile.TemporaryDirectory() as d:
   m,r,n=self.fixture(d);p=n/'case0.14x14.f32';b=bytearray(p.read_bytes());b[:4]=array.array('f',[1.]).tobytes();p.write_bytes(b);self.assertEqual(c.compare(m,r,n)['status'],'FAIL')
 def test_missing_truncated_nonfinite(self):
  for variant in ['missing','short','nan']:
   with tempfile.TemporaryDirectory() as d:
    m,r,n=self.fixture(d);p=n/'case0.14x14.f32'
    if variant=='missing':p.unlink()
    elif variant=='short':p.write_bytes(p.read_bytes()[:-4])
    else:p.write_bytes(array.array('f',[float('nan')]*196).tobytes())
    with self.assertRaises((ValueError,FileNotFoundError)):c.compare(m,r,n)
 def test_external_manifest_pin(self):
  with tempfile.TemporaryDirectory() as d:
   m,r,n=self.fixture(d)
   with self.assertRaisesRegex(ValueError,'manifest SHA'):c.compare(m,r,n,'0'*64)
 def test_four_fixtures(self):
  with tempfile.TemporaryDirectory() as d:
   m,r,n=self.fixture(d);v=json.loads(m.read_text());v['fixtures']=v['fixtures'][:4];m.write_text(json.dumps(v));self.assertEqual(len(c.compare(m,r,n,c.digest(m))['fixtures']),4)
 def test_empty_manifest(self):
  with self.assertRaises(ValueError):c.validate_manifest(dict(schema=1,model_sha256=c.MODEL,reference_script_sha256=c.REF_SCRIPT,fixtures=[]))
 def test_zero_span_exact(self):
  with tempfile.TemporaryDirectory() as d:
   m,r,n=self.fixture(d);p=r/'case0.ref.14x14.f32';p.write_bytes(array.array('f',[0.]*196).tobytes());(n/'case0.14x14.f32').write_bytes(array.array('f',[1e-20]*196).tobytes());v=json.loads(m.read_text());v['fixtures'][0]['depth_sha256']=c.digest(p);m.write_text(json.dumps(v));self.assertEqual(c.compare(m,r,n)['status'],'FAIL')
if __name__=='__main__':unittest.main()
