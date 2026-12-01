import unittest
from fused_weight_views import weight_class
class Fake:
 def __init__(self,path):
  self.tensors={'blk.0.attn_qkv_gate.weight':(16,3),'blk.0.ssm_beta_alpha.weight':(4,3),'other':(2,3)}
 def shape(self,n):return self.tensors[n]
 def get(self,n,expert=None,start=None,stop=None):return n,expert,start,stop
C={'layers':1,'interval':4,'kh':2,'kd':2,'vh':2,'vd':2,'hidden':3}
class Test(unittest.TestCase):
 def setUp(self):self.w=weight_class(Fake)(None,C)
 def test_complete_partition(self):
  self.assertEqual(self.w.shape('blk.0.attn_qkv.weight'),(12,3))
  for n,expect in [('attn_qkv',(0,12)),('attn_gate',(12,16)),('ssm_beta',(0,2)),('ssm_alpha',(2,4))]:
   got=self.w.get('blk.0.'+n+'.weight');self.assertEqual(got[2:],expect)
 def test_offset_slice(self):self.assertEqual(self.w.get('blk.0.attn_gate.weight',start=1,stop=3)[2:],(13,15))
 def test_invalid(self):
  for a,b in [(-1,1),(0,5),(2,2),(3,None)]:
   with self.assertRaises(ValueError):self.w.get('blk.0.attn_gate.weight',start=a,stop=b)
  with self.assertRaises(ValueError):self.w.get('blk.0.attn_gate.weight',expert=0)
 def test_passthrough(self):self.assertEqual(self.w.get('other',start=0,stop=1),('other',None,0,1))
 def test_shape_reject(self):
  with self.assertRaises(ValueError):weight_class(Fake)(None,{**C,'hidden':4})
if __name__=='__main__':unittest.main()
