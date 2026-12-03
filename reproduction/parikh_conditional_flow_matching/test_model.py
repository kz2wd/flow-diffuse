"""Synthetic CPU tests for the pressure-only Parikh reproduction."""
import unittest

import torch
from torch import nn

from . import model


class TrainingTests(unittest.TestCase):
    def test_gaussian_path_and_velocity_match_paper(self):
        x1 = torch.full((3, 3, 1, 1), 4.0)
        x0 = torch.full_like(x1, 2.0)
        t = torch.tensor([0.0, 0.5, 1.0])
        xt, target = model.flow_matching_path(x1, x0, t, sigma_min=0.25)
        torch.testing.assert_close(xt[:, 0, 0, 0], torch.tensor([2., 3.25, 4.5]))
        torch.testing.assert_close(target, torch.full_like(x1, 2.5))

    def test_unconditional_loss_backpropagates_on_rectangular_plane(self):
        prior = model.VelocityPrior(width=8)
        velocity = torch.randn(2, 3, 16, 24)
        pred = prior(torch.tensor([0.1, 0.6]), velocity)
        self.assertEqual(pred.shape, velocity.shape)
        loss = model.flow_matching_loss(prior, velocity)
        loss.backward()
        self.assertTrue(loss.isfinite())
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in prior.parameters()))

    def test_forward_loss_trains_one_pressure_channel(self):
        operator = model.PressureOperator(width=8)
        velocity = torch.randn(2, 3, 32, 32)
        pressure = torch.randn(2, 1, 32, 32)
        self.assertEqual(operator(velocity).shape, pressure.shape)
        loss = model.pressure_training_loss(operator, velocity, pressure)
        loss.backward()
        self.assertTrue(loss.isfinite())
        self.assertGreater(operator.out[-1].weight.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            model.pressure_training_loss(operator, velocity, velocity)


class SWAGTests(unittest.TestCase):
    def test_draw_uses_all_checkpoint_moments_and_last_k_deviations(self):
        operator = nn.Conv2d(3, 1, 1, bias=False, dtype=torch.float64)
        swag = model.SWAG(operator, max_rank=2)
        with self.assertRaises(RuntimeError):
            swag.draw()
        checkpoints = torch.tensor([[0., 1., 2.], [1., 2., 4.], [3., 6., 8.]], dtype=torch.float64)
        for i, weights in enumerate(checkpoints):
            with torch.no_grad():
                operator.weight.copy_(weights.view_as(operator.weight))
            swag.collect() if i < 2 else swag.collect(operator.state_dict())
        restored = model.SWAG(nn.Conv2d(3, 1, 1, bias=False, dtype=torch.float64), max_rank=2)
        restored.load_state_dict(swag.state_dict())
        rng = torch.Generator().manual_seed(44)
        theta = restored.draw(generator=rng)['weight']
        rng.manual_seed(44)
        z1 = torch.randn(3, generator=rng, dtype=torch.float64)
        z2 = torch.randn(2, generator=rng, dtype=torch.float64)
        mean = checkpoints.mean(0)
        expected = mean + (checkpoints.var(0, unbiased=False).sqrt() * z1
                           + (checkpoints[-2:] - mean).T @ z2) / 2**0.5
        torch.testing.assert_close(theta.flatten(), expected)

    def test_predictive_moments_agree_with_sampled_pressure_fields(self):
        operator = nn.Conv2d(3, 1, 1, bias=False)
        swag = model.SWAG(operator)
        swag.collect({'weight': torch.ones_like(operator.weight)})
        swag.collect({'weight': torch.zeros_like(operator.weight)})
        x = torch.ones(1, 3, 4, 5, requires_grad=True)
        rng = torch.Generator().manual_seed(11)
        mean, spread = swag.predictive_moments(x, draws=3, generator=rng)
        rng.manual_seed(11)
        values = torch.stack([swag.predict(x, swag.draw(generator=rng)) for _ in range(3)])
        torch.testing.assert_close(mean, values.mean(0))
        torch.testing.assert_close(spread, values.std(0, unbiased=False))
        mean.sum().backward()
        self.assertTrue(x.grad.abs().sum() > 0)
        self.assertIsNone(operator.weight.grad)


class _LinearPrior(nn.Module):
    def forward(self, t, x):
        u, v, w = x.split(1, dim=1)
        return torch.cat((2 * u + v, 0 * v, 0 * w), dim=1)


class SamplingTests(unittest.TestCase):
    def test_one_step_matches_paper_with_full_endpoint_jacobian(self):
        prior = _LinearPrior()
        operator = nn.Conv2d(3, 1, 1, bias=False)
        with torch.no_grad():
            operator.weight.copy_(torch.tensor([1., 0., 0.]).view_as(operator.weight))
        initial = torch.tensor([[1., 2., 0.], [1., 2., 0.]]).view(2, 3, 1, 1)
        pressure = torch.tensor([0., float('nan')]).view(2, 1, 1, 1)
        mask = torch.tensor([True, False]).view_as(pressure)
        with torch.no_grad():
            sample = model.sample_velocity(prior, pressure=pressure, mask=mask,
                                           operator=operator, initial=initial, steps=1)
        expected = torch.tensor([[5., 2., 0.], [5., 2., 0.]])
        expected[0] -= 4 * torch.tensor([3., 1., 0.]) / 10**0.5
        torch.testing.assert_close(sample.view(2, 3), expected)
        self.assertIsNone(operator.weight.grad)
        self.assertFalse(sample.requires_grad)

    def test_no_observation_uses_prior_euler_and_skips_swag(self):
        prior = _LinearPrior()
        operator = model.SWAG(nn.Conv2d(3, 1, 1))  # intentionally no checkpoints
        initial = torch.tensor([1., 2., 0.]).view(1, 3, 1, 1)
        kwargs = dict(initial=initial, steps=2)
        result = model.sample_velocity(prior, **kwargs)
        missing = torch.full((1, 1, 1, 1), float('nan'))
        ignored = model.sample_velocity(prior, pressure=missing, mask=torch.zeros_like(missing, dtype=torch.bool),
                                        operator=operator, **kwargs)
        torch.testing.assert_close(result.flatten(), torch.tensor([7., 2., 0.]))
        torch.testing.assert_close(ignored, result, rtol=0, atol=0)

    def test_real_swag_guidance_ignores_unobserved_pressure(self):
        torch.manual_seed(7)
        prior, forward = model.VelocityPrior(width=8).eval(), model.PressureOperator(width=8).eval()
        with torch.no_grad():
            prior.out[-1].weight.normal_(std=0.1)
            forward.out[-1].weight.normal_(std=0.1)
        swag = model.SWAG(forward)
        swag.collect()
        with torch.no_grad():
            forward.out[-1].weight.add_(0.02)
        swag.collect()
        y = torch.ones(1, 1, 16, 24)
        mask = torch.zeros_like(y, dtype=torch.bool)
        mask[..., ::4, ::4] = True

        def sample(pressure):
            return model.sample_velocity(prior, shape=(1, 3, 16, 24), pressure=pressure,
                                         mask=mask, operator=swag, steps=2,
                                         generator=torch.Generator().manual_seed(42))

        result = sample(y)
        torch.testing.assert_close(result, sample(y.masked_fill(~mask, float('nan'))))
        prior_sample = model.sample_velocity(prior, shape=(1, 3, 16, 24), steps=2,
                                             generator=torch.Generator().manual_seed(42))
        self.assertEqual(result.shape, (1, 3, 16, 24))
        self.assertTrue(result.isfinite().all())
        self.assertFalse(torch.allclose(result, prior_sample))
        self.assertTrue(all(p.grad is None for p in prior.parameters()))
        self.assertTrue(all(p.grad is None for p in forward.parameters()))

    def test_trajectory_draws_one_swag_network_even_with_multiple_steps(self):
        operator = nn.Conv2d(3, 1, 1, bias=False)
        swag = model.SWAG(operator)
        swag.collect({'weight': torch.ones_like(operator.weight)})
        swag.collect({'weight': -torch.ones_like(operator.weight)})
        rng = torch.Generator().manual_seed(19)
        initial = torch.ones(1, 3, 1, 1)
        y = torch.zeros(1, 1, 1, 1)
        result = model.sample_velocity(_LinearPrior(), initial=initial, pressure=y,
                                       operator=swag, steps=4, generator=rng)
        expected_rng = torch.Generator().manual_seed(19)
        swag.draw(generator=expected_rng)
        self.assertTrue(torch.equal(rng.get_state(), expected_rng.get_state()))
        self.assertTrue(result.isfinite().all())

    def test_minimum_documented_grid_works_for_single_trajectory(self):
        prior = model.VelocityPrior(width=8).eval()
        forward = model.PressureOperator(width=8).eval()
        with torch.inference_mode():
            y = torch.zeros(1, 1, 8, 8)
            result = model.sample_velocity(prior, pressure=y, operator=forward, steps=1)
        self.assertEqual(result.shape, (1, 3, 8, 8))
        self.assertTrue(result.isfinite().all())  # zero initialized residual/velocity
