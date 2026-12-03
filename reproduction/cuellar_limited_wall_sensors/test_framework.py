# Check the pressure-only generator and paired optimizer paths on synthetic data.
import copy
import math
import unittest

import torch

from reproduction.cuellar_limited_wall_sensors import framework


class PressureGANTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        self.generator = framework.PressureGenerator([0., .02, .11, .35, 1.], width=4)
        self.discriminator = framework.VelocityDiscriminator(width=4)
        self.pressure = torch.randn(2, 1, 7, 1, 9)
        self.truth = torch.randn(2, 3, 7, 5, 9)

    def test_generator_preserves_periodicity_and_distinguishes_depth(self):
        def roll(x):
            return x.roll((2, -1), (2, 4))

        with torch.no_grad():
            pred = self.generator(self.pressure)
            self.assertEqual(pred.shape, self.truth.shape)
            torch.testing.assert_close(self.generator(roll(self.pressure)), roll(pred))
            self.assertGreater((pred[:, :, :, 0] - pred[:, :, :, 3]).abs().max().item(), 0.01)
            with self.assertRaises(ValueError):
                self.generator(self.pressure.repeat(1, 2, 1, 1, 1))
            with self.assertRaises(ValueError):
                framework.PressureGenerator([0., .1, .1])

    def test_matched_optimization_steps(self):
        control_g = copy.deepcopy(self.generator)
        dopt = torch.optim.Adam(self.discriminator.parameters(), lr=1e-3)
        go = torch.optim.SGD(self.generator.parameters(), lr=0.01)
        co = torch.optim.SGD(control_g.parameters(), lr=0.01)
        g_before = [p.detach().clone() for p in self.generator.parameters()]
        d_before = [p.detach().clone() for p in self.discriminator.parameters()]
        control = framework.train_step(control_g, co, self.pressure, self.truth)
        self.assertTrue(all(torch.equal(p, b) for p, b in zip(self.discriminator.parameters(), d_before)))
        # A target may be produced by differentiable preprocessing; training must treat it as data.
        upstream = torch.zeros_like(self.truth, requires_grad=True)
        tracked_truth = self.truth + upstream.square()
        gan = framework.train_step(self.generator, go, self.pressure, tracked_truth,
                                   discriminator=self.discriminator, d_optimizer=dopt, adversarial_weight=.05)
        self.assertIsNone(upstream.grad)
        self.assertIsNone(control['discriminator'])
        self.assertAlmostEqual(control['generator'], control['mse'], places=7)
        self.assertAlmostEqual(control['mse'], gan['mse'], places=7)
        self.assertAlmostEqual(gan['generator'], gan['mse'] + .05 * gan['adversarial'], places=6)
        self.assertTrue(all(math.isfinite(v) for v in gan.values()))
        self.assertTrue(any(not torch.equal(p, b) for p, b in zip(self.generator.parameters(), g_before)))
        self.assertTrue(any(not torch.equal(p, b) for p, b in zip(self.discriminator.parameters(), d_before)))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(self.generator.parameters(), control_g.parameters())))
        self.assertTrue(all(p.grad is None for p in self.discriminator.parameters()))
        with self.assertRaises(ValueError):
            framework.train_step(self.generator, go, self.pressure, self.truth[:, :1])
        with self.assertRaises(ValueError):
            framework.train_step(self.generator, go, self.pressure, self.truth, adversarial_weight=.1)
