import pathlib,tempfile,unittest,numpy as np
from compare_native import load,projection_reference
class Tests(unittest.TestCase):
 def test_truncated_and_nonfinite(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x'
   for a in [np.array([1],dtype='<f4'),np.array([1,float('nan')],dtype='<f4')]:
    p.write_bytes(a.tobytes())
    with self.assertRaises(ValueError):load(p,[1,2])
 def test_exact_simple_and_wrong_output(self):
  r=np.zeros((1024,5120));r[0,0]=2;r[1,1]=-3;dm=np.zeros(1024);dm[0]=1;tm=np.ones(5120)*5;x=np.zeros((2,1024));x[:,0]=3;x[:,1]=2
  oracle,gb,hb=projection_reference(x,r,dm,tm)
  self.assertEqual(oracle[0,0],9);self.assertEqual(oracle[0,1],-1)
  self.assertTrue(np.all(gb>0));self.assertTrue(np.all(hb>0));self.assertTrue(np.all(np.abs(oracle.astype(np.float32)-oracle)<=gb))
  self.assertGreater(abs((oracle[0,0]+.1)-oracle[0,0]),gb[0,0])
 def test_fold_rounding_covered(self):
  r=np.zeros((1024,5120));r[0,:]=np.float32(.1234567);dm=np.zeros(1024);dm[0]=np.float32(1.234567);tm=np.ones(5120)*np.float32(.456789);x=np.zeros((1,1024))
  oracle,gb,hb=projection_reference(x,r,dm,tm);folded=oracle.astype(np.float32).astype(np.float64)
  self.assertTrue(np.all(np.abs(folded-oracle)<=gb));self.assertTrue(np.all(np.abs(folded-oracle)<=hb))
if __name__=='__main__':unittest.main()
