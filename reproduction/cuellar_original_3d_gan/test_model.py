"""Synthetic CPU contract tests for the Cuéllar 3D-GAN."""
import unittest

import torch


class GeneratorTests(unittest.TestCase):
    def test_local_and_native_shapes_and_centerline_extension(self):
        from reproduction.cuellar_original_3d_gan.model import Generator

        torch.manual_seed(12)
        wall = torch.randn(2, 1, 5, 1, 7)
        shallow = Generator(32, width=2).eval()
        native = Generator(64, width=2).eval()
        half = Generator(65, width=2).eval()
        half.load_state_dict(native.state_dict())
        with torch.no_grad():
            self.assertEqual(shallow(wall).shape, (2, 3, 5, 32, 7))
            base = native(wall)
            prediction = half(wall)
        self.assertEqual(prediction.shape, (2, 3, 5, 65, 7))
        torch.testing.assert_close(prediction[:, :, :, :64, :], base)
        self.assertFalse(torch.equal(prediction[:, :, :, 63, :], prediction[:, :, :, 64, :]))
        with self.assertRaisesRegex(ValueError, 'wall'):
            half(torch.randn(2, 3, 5, 1, 7))

    def test_published_widths_schedules_and_native_case_depths(self):
        from reproduction.cuellar_original_3d_gan.model import Generator

        sizes = {'A': 64, 'B': 48, 'C': 32, 'D': 32}
        schedules = {'A': (6, 12, 18, 24, 30), 'B': (5, 10, 15, 20),
                     'C': (6, 12, 18, 24, 30), 'D': (7, 14, 21, 28)}
        for case in sizes:
            with self.subTest(case=case):
                gen = Generator(architecture=case, in_channels=3)
                self.assertEqual(gen.width, 64)
                self.assertEqual(len(gen.residuals), 32)
                self.assertEqual(gen.upsample_after, schedules[case])
                self.assertEqual(gen.native_y, sizes[case])
                self.assertEqual(gen.head.in_channels, 256 if case == 'A' else 64)
                self.assertEqual(sum(p.numel() for p in gen.parameters()),
                                 9_001_603 if case == 'A' else 8_028_355)
                self.assertFalse(any(isinstance(m, torch.nn.BatchNorm3d) for m in gen.modules()))
                with torch.no_grad():
                    small = Generator(architecture=case, in_channels=3, width=2)
                    self.assertEqual(small(torch.randn(1, 3, 3, 1, 4)).shape,
                                     (1, 3, 3, sizes[case], 4))

    def test_coarse_input_is_equivalent_to_average_pooled_dense_input(self):
        from reproduction.cuellar_original_3d_gan.model import Generator

        coarse = Generator(architecture='limited', xz_scale=(2, 4), width=2)
        dense = Generator(architecture='limited', xz_scale=(2, 4),
                          pool_wall=True, width=2)
        dense.load_state_dict(coarse.state_dict())
        wall = torch.randn(1, 1, 6, 1, 8)
        pooled = torch.nn.functional.avg_pool3d(wall, (2, 1, 4))
        with torch.no_grad():
            from_coarse = coarse(pooled)
            from_dense = dense(wall)
        self.assertEqual(from_coarse.shape, (1, 3, 6, 64, 8))
        torch.testing.assert_close(from_coarse, from_dense)


class DiscriminatorTests(unittest.TestCase):
    def test_scalar_logits_and_native_probability_for_both_local_depths(self):
        from reproduction.cuellar_original_3d_gan.model import Discriminator

        for depth in (32, 65):
            with self.subTest(depth=depth):
                disc = Discriminator((9, depth, 11), width=2, dense_units=8)
                self.assertEqual(len(disc.features), 7 if depth == 32 else 8)
                real = torch.randn(2, 3, 9, depth, 11)
                with torch.no_grad():
                    logits = disc(real)
                    probabilities = disc.predict_proba(real)
                self.assertEqual(logits.shape, (2, 1))
                torch.testing.assert_close(probabilities, logits.sigmoid())
                with self.assertRaisesRegex(ValueError, 'velocity'):
                    disc(real[:, :, :-1])

    def test_dense_head_matches_published_native_a_and_c_parameter_counts(self):
        from reproduction.cuellar_original_3d_gan.model import Discriminator

        for case, depth, expected in [('A', 64, 18.2e6), ('C', 32, 23.8e6)]:
            with self.subTest(case=case):
                disc = Discriminator(architecture=case)
                self.assertEqual(disc.target_shape, (64, depth, 64))
                actual = sum(p.numel() for p in disc.parameters())
                self.assertAlmostEqual(actual / 1e6, expected / 1e6, places=1)


class LossTests(unittest.TestCase):
    def test_unsmoothed_terms_match_the_paper_and_author_discriminator_scaling(self):
        from reproduction.cuellar_original_3d_gan.model import discriminator_loss, generator_loss

        real = torch.tensor([[-1.0], [0.5]])
        fake = torch.tensor([[0.3], [1.0]])
        target = torch.zeros(2, 3, 3, 4, 5)
        prediction = target + 2
        g_expected = 4 - 1e-3 * fake.sigmoid().log().mean()
        d_expected = -real.sigmoid().log().mean() - (1 - fake.sigmoid()).log().mean()
        torch.testing.assert_close(generator_loss(prediction, target, fake, label_smoothing=0), g_expected)
        torch.testing.assert_close(discriminator_loss(real, fake, label_smoothing=0), d_expected / 2)
        torch.testing.assert_close(discriminator_loss(real, fake, label_smoothing=0, average_terms=False), d_expected)
        torch.testing.assert_close(generator_loss(prediction, target, adv_weight=0), torch.tensor(4.0))
        with self.assertRaisesRegex(ValueError, 'logits'):
            generator_loss(prediction, target)
        with self.assertRaisesRegex(ValueError, 'shape'):
            generator_loss(prediction, target[..., :1], adv_weight=0)

    def test_default_smoothing_replicates_author_target_ranges(self):
        from reproduction.cuellar_original_3d_gan.model import discriminator_loss, generator_loss

        fake = torch.tensor([[0.3], [1.0]])
        real = -fake
        target = torch.zeros(2, 3, 2, 2, 2)
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(82)
            expected = 1e-3 * bce(fake, 1 - 0.2 * torch.rand_like(fake))
            torch.manual_seed(82)
            torch.testing.assert_close(generator_loss(target, target, fake), expected)
            torch.manual_seed(83)
            expected = 0.5 * (bce(real, 1 - 0.2 * torch.rand_like(real)) + bce(fake, 0.2 * torch.rand_like(fake)))
            torch.manual_seed(83)
            torch.testing.assert_close(discriminator_loss(real, fake), expected)

    def test_single_mse_only_optimizer_step(self):
        from reproduction.cuellar_original_3d_gan.model import Generator, generator_loss

        torch.manual_seed(7)
        gen = Generator(32, width=2)
        opt = torch.optim.Adam(gen.parameters(), lr=1e-4)
        x = torch.randn(2, 1, 3, 1, 4)
        target = torch.randn(2, 3, 3, 32, 4)
        before = gen.head.weight.detach().clone()
        loss = generator_loss(gen(x), target, adv_weight=0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        opt.step()
        self.assertFalse(torch.equal(before, gen.head.weight))

    def test_single_adversarial_optimizer_step_for_each_network(self):
        from reproduction.cuellar_original_3d_gan.model import Discriminator, discriminator_loss, generator_loss
        from reproduction.cuellar_limited_wall_sensors.model import Generator
        from reproduction.cuellar_original_3d_gan.model import Generator as SharedGenerator

        self.assertIs(Generator, SharedGenerator)
        torch.manual_seed(6)
        gen = Generator(65, architecture='limited', xz_scale=2, width=2)
        disc = Discriminator((6, 65, 8), architecture='limited', width=2, dense_units=8)
        g_opt = torch.optim.Adam(gen.parameters(), lr=1e-4)
        d_opt = torch.optim.Adam(disc.parameters(), lr=1e-4)
        x = torch.randn(2, 1, 3, 1, 4)
        real = torch.randn(2, 3, 6, 65, 8)
        fake = gen(x)
        before_g = gen.head.weight.detach().clone()
        before_d = disc.classifier[-1].weight.detach().clone()
        d_loss = discriminator_loss(disc(real), disc(fake.detach()))
        d_loss.backward()
        self.assertTrue(all(p.grad is None for p in gen.parameters()))
        d_opt.step()
        d_opt.zero_grad(set_to_none=True)
        disc.requires_grad_(False)
        fake_logits = disc(fake)
        g_loss = generator_loss(fake, real, fake_logits)
        adversarial_grad = torch.autograd.grad(g_loss, fake_logits, retain_graph=True)[0]
        self.assertGreater(adversarial_grad.abs().sum().item(), 0)
        g_loss.backward()
        g_opt.step()
        self.assertTrue(torch.isfinite(d_loss) and torch.isfinite(g_loss))
        self.assertTrue(all(p.grad is None for p in disc.parameters()))
        self.assertFalse(torch.equal(before_d, disc.classifier[-1].weight))
        self.assertFalse(torch.equal(before_g, gen.head.weight))


if __name__ == '__main__':
    unittest.main()
