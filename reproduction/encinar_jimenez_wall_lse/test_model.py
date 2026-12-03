# Test pressure-only spectral estimation on analytic paired synthetic fields.
import unittest
import torch
from reproduction.encinar_jimenez_wall_lse.model import SpectralLSE


class SpectralTests(unittest.TestCase):
    def test_streamed_fit_recovers_phase_and_training_mean(self):
        gen = torch.Generator().manual_seed(51)
        def fixture(n):
            p = torch.randn(n, 1, 7, 9, generator=gen, dtype=torch.float64)
            v = p - p.mean((-2,-1), keepdim=True)
            first = torch.cat((v.roll(2, -1), v.roll(-1, -2), 2*v), dim=1)
            offset = torch.arange(6, dtype=p.dtype).reshape(1,3,1,2,1)
            u = torch.stack((first, -.3*first), dim=3) + offset
            return p, u
        train, uv = fixture(7)
        p, expected = fixture(2)
        model = SpectralLSE.fit([(train[:3],uv[:3]),(train[3:],uv[3:])])
        torch.testing.assert_close(model(p), expected)
        torch.testing.assert_close(model(p + 10), expected)
        restored = SpectralLSE(torch.zeros_like(model.transfer), torch.zeros_like(model.mean))
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored(p), expected)

    def test_zero_pressure_energy_uses_only_mean(self):
        p=torch.zeros(2,1,4,6)
        field=torch.ones(2,3,4,1,6)
        model=SpectralLSE.fit([(p,field)])
        torch.testing.assert_close(model(p),field)
        with self.assertRaises(ValueError): model(p[:,:,:3,:])
        with self.assertRaises(ValueError): SpectralLSE.fit([])
