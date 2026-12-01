import hashlib,json,pathlib,tempfile,unittest
from compare_native import compare
class Authority(unittest.TestCase):
 def test_bf16_reference_cannot_claim_q8_native_gate(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d);native=root/'native';native.mkdir();(native/'report.json').write_text('{}');p=root/'cpu.json';p.write_text(json.dumps({'model_sha256':'1ca0d083937afb71f6d8b21b509e99ffa03d16a9d94ac949dbdd75240357d4de'}));h=hashlib.sha256(p.read_bytes()).hexdigest()
   with self.assertRaisesRegex(ValueError,'pinned Q8 CPU model'):compare(native,p,root/'unused-key',h)
if __name__=='__main__':unittest.main()
