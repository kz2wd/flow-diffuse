import unittest

import torch
from torch import nn

from . import model as models


class TestPatchPOD(unittest.TestCase):
    def test_shared_basis_preserves_patch_order_and_signed_coefficients(self):
        pod = models.PatchPOD(patch_size=2, n_modes=1).double()
        mode = torch.arange(1., 13., dtype=torch.float64).reshape(1, 3, 2, 2)
        mode = mode / mode.norm()
        train = torch.cat((2 * mode, -mode, 6 * mode), dim=-1).requires_grad_()
        pod.fit_pod(train)
        target = torch.cat((torch.cat((mode, 3 * mode, -2 * mode), -1),
                            torch.cat((-4 * mode, 5 * mode, -mode), -1)), -2)
        coefficients = pod.project_velocity(target)
        orientation = (pod.modes.flatten() @ mode.flatten()).sign()
        expected = torch.tensor([[[[1., 3., -2.], [-4., 5., -1.]]]], dtype=torch.float64)
        torch.testing.assert_close(orientation * coefficients, expected)
        torch.testing.assert_close(pod.decode_coefficients(coefficients), target)
        self.assertFalse(pod.modes.requires_grad)
        self.assertIsNone(train.grad)

    def test_first_mode_is_chosen_by_uncentered_joint_energy(self):
        pod = models.PatchPOD(patch_size=1, n_modes=1).double()
        # Large steady u in these preprocessed snapshots; v has zero mean.
        train = torch.tensor([[10., 1., 0.], [10., -1., 0.]], dtype=torch.float64)
        pod.fit_pod(train[:, :, None, None])
        torch.testing.assert_close(pod.modes.abs(), torch.tensor([[1., 0., 0.]], dtype=torch.float64))

    def test_streamed_fit_matches_tensor_fit(self):
        train = torch.randn(7, 3, 4, 6, generator=torch.Generator().manual_seed(92), dtype=torch.float64)
        dense = models.PatchPOD(patch_size=2, n_modes=4).double().fit_pod(train)
        streamed = models.PatchPOD(patch_size=2, n_modes=4).double().fit_pod(iter(train.split(2)))
        torch.testing.assert_close(streamed.modes.T @ streamed.modes, dense.modes.T @ dense.modes)

    def test_empty_fit_does_not_make_a_basis(self):
        pod = models.PatchPOD(patch_size=2, n_modes=2)
        with self.assertRaisesRegex(ValueError, 'at least one'):
            pod.fit_pod(iter(()))
        with self.assertRaisesRegex(RuntimeError, 'fit_pod'):
            pod.project_velocity(torch.zeros(1, 3, 4, 4))

    def test_projection_requires_fit(self):
        with self.assertRaisesRegex(RuntimeError, 'fit_pod'):
            models.PatchPOD(patch_size=2, n_modes=2).project_velocity(torch.zeros(1, 3, 4, 4))

    def test_fit_validates_tile_shape(self):
        with self.assertRaisesRegex(ValueError, 'divisible'):
            models.PatchPOD(patch_size=2, n_modes=1).fit_pod(torch.zeros(1, 3, 4, 5))


class TestFCNPOD(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(456)

    def test_appendix_parameter_counts_minus_two_input_channels(self):
        for modes, paper_total in ((64, 4_733_248), (128, 5_028_224)):
            with self.subTest(modes=modes):
                net = models.FCNPOD(n_modes=modes)
                self.assertEqual(sum(p.numel() for p in net.parameters()), paper_total - 2 * 128 * 25)
                self.assertEqual(sum(isinstance(m, nn.MaxPool2d) for m in net.modules()), 5)

    def test_coefficient_grid_and_prediction_roll_by_whole_tiles(self):
        net = models.FCNPOD(n_modes=2).eval()
        train = torch.randn(2, 3, 32, 48)
        net.fit_pod(train)
        pressure = torch.randn(1, 1, 32, 48)
        with torch.no_grad():
            coefficients = net.predict_coefficients(pressure)
            pred = net(pressure)
            shifted = net(pressure.roll((16, -16), (-2, -1)))
        self.assertEqual(coefficients.shape, (1, 2, 2, 3))
        self.assertEqual(pred.shape, (1, 3, 32, 48))
        torch.testing.assert_close(pred, net.pod.decode_coefficients(coefficients))
        torch.testing.assert_close(shifted, pred.roll((16, -16), (-2, -1)))

    def test_coefficient_loss_backpropagates_without_updating_basis(self):
        net = models.FCNPOD(n_modes=2)
        pressure = torch.randn(2, 1, 16, 32, requires_grad=True)
        train = torch.randn(2, 3, 16, 32)
        net.fit_pod(train)
        modes = net.pod.modes.clone()
        loss = nn.functional.mse_loss(net.predict_coefficients(pressure), net.project_velocity(train))
        loss.backward()
        self.assertTrue(torch.isfinite(pressure.grad).all())
        self.assertGreater(pressure.grad.norm().item(), 0)
        self.assertIsNone(net.pod.modes.grad)
        torch.testing.assert_close(net.pod.modes, modes)

    def test_decoded_forward_requires_explicit_fit(self):
        with self.assertRaisesRegex(RuntimeError, 'fit_pod'):
            models.FCNPOD(n_modes=2).eval()(torch.zeros(1, 1, 16, 16))

    def test_rectangular_field_requires_exact_tiling(self):
        with self.assertRaisesRegex(ValueError, 'divisible'):
            models.FCNPOD(n_modes=2).predict_coefficients(torch.zeros(1, 1, 32, 17))

    def test_checkpoint_restores_fitted_decoder(self):
        net = models.FCNPOD(n_modes=2).eval()
        net.fit_pod(torch.randn(2, 3, 16, 32))
        clone = models.FCNPOD(n_modes=2).eval()
        clone.load_state_dict(net.state_dict())
        pressure = torch.randn(1, 1, 16, 16)
        with torch.no_grad():
            torch.testing.assert_close(clone(pressure), net(pressure))


class TestFCN(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_single_plane_shape_and_periodic_roll_on_both_axes(self):
        net = models.FCN().eval()
        pressure = torch.randn(2, 1, 11, 13)
        with torch.no_grad():
            velocity = net(pressure)
            shifted = net(pressure.roll((3, -4), (-2, -1)))
        self.assertEqual(velocity.shape, (2, 3, 11, 13))
        torch.testing.assert_close(shifted, velocity.roll((3, -4), (-2, -1)))

    def test_fig2_schedule(self):
        net = models.FCN()
        convs = [m for m in net.modules() if isinstance(m, nn.Conv2d)]
        self.assertEqual([(m.in_channels, m.out_channels, m.kernel_size) for m in convs],
                         [(1, 64, (5, 5)), (64, 128, (3, 3)), (128, 256, (3, 3)),
                          (256, 256, (3, 3)), (256, 128, (3, 3))] + [(128, 1, (3, 3))] * 3)
        self.assertEqual(sum(isinstance(m, nn.BatchNorm2d) for m in net.modules()), 5)

    def test_fcn_output_can_be_negative_for_all_three_components(self):
        net = models.FCN().eval()
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            for head, bias in zip(net.heads, (-1., -2., -3.)):
                head.bias.fill_(bias)
            output = net(torch.zeros(1, 1, 3, 4))
        torch.testing.assert_close(output, torch.tensor([-1., -2., -3.])[None, :, None, None].expand_as(output))

    def test_fcn_rejects_multiple_sensor_channels(self):
        with self.assertRaisesRegex(ValueError, 'pressure'):
            models.FCN()(torch.zeros(1, 3, 8, 9))
