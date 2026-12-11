# Verify periodic seam equivariance, nonperiodic y, and legacy checkpoint keys.
import unittest
import torch
from networks.full.channel_model import make_model
class PaddingTest(unittest.TestCase):
 def test_periodic(self):
  cfg=dict(c=2,n_blocks=1,dy=5,padding_xz='circular'); model=make_model(cfg,'cpu'); x=torch.randn(1,1,7,1,8); y=model(x)
  torch.testing.assert_close(model(x.roll((2,3),(2,4))),y.roll((2,3),(2,4)))
  stem=model.core[0]
  with torch.no_grad():
   stem.weight.fill_(1); stem.bias.zero_(); x=torch.zeros(1,1,7,5,8); x[0,0,0,0,0]=1; y=stem(x)
  self.assertEqual(y[0,0,-1,0,-1].item(),1); self.assertEqual(y[0,0,0,-1,0].item(),0)
  old=make_model(dict(c=2,n_blocks=1,dy=5),'cpu'); old.load_state_dict(model.state_dict(),strict=True); self.assertEqual(type(old.core[0]),torch.nn.Conv3d)
 def test_bad(self):
  with self.assertRaises(ValueError): make_model({'padding_xz':'bad'},'cpu')
