# Check analytic curl, reflected axial-vector signs and the approved job order.
import unittest
import numpy as np
from weekend import curl, orient, JOBS
class Weekend(unittest.TestCase):
 def test_curl(self):
  x=np.arange(16)*2*np.pi/16; y=np.array([0,.05,.2,.5,1.]); z=x.copy(); X,Y,Z=np.meshgrid(x,y,z,indexing='ij'); u=np.stack([Y**2,np.sin(Z),np.sin(X)]); np.testing.assert_allclose(curl(u,(x,y,z)),np.stack([-np.cos(Z),-np.cos(X),-2*Y]),atol=1e-10)
 def test_axial(self):
  a=np.arange(45).reshape(3,1,5,3); np.testing.assert_array_equal(orient(a,1,True),a[:, :, -1:-4:-1]*np.array([-1,1,-1])[:,None,None,None]); np.testing.assert_array_equal(orient(a,1,False),a[:, :, -1:-4:-1]*np.array([1,-1,1])[:,None,None,None])
 def test_order(self):
  self.assertEqual(JOBS,('b01','pressure','wp_vort','vort_vel','guastoni_near','guastoni_far','parikh'))
