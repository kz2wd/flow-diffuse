# Verify both-wall field mapping, independent splits, and the shared trainer.
import unittest
from unittest.mock import patch

import numpy as np
import torch
import zarr

from networks.full import train_channel as trainer


class HalfChannelTest(unittest.TestCase):
    def test_field_mapping(self):
        from . import suite

        raw = np.arange(4 * 5 * 5 * 5 * 4, dtype=np.float32).reshape(4, 5, 5, 5, 4)
        store = zarr.array(raw, chunks=(1, 5, 5, 5, 4))
        fields = {
            'wall_pressure_to_q': ((3,), (4,), True),
            'full_q_to_velocity': ((4,), (0, 1, 2), False),
            'wall_pressure_q_to_velocity': ((3, 4), (0, 1, 2), True),
            'full_pressure_to_velocity': ((3,), (0, 1, 2), False),
            'wall_pressure_to_velocity': ((3,), (0, 1, 2), True),
        }
        fields.update({f'wall_pressure_to_{name}': ((3,), (ch,), True)
                       for ch, name in enumerate('uvw')})
        for task, (inputs, outputs, wall_p) in fields.items():
            with self.subTest(task=task):
                x, y = suite.load_halves(store, range(1, 4, 2), task, workers=2)
                self.assertEqual(len(x), 4)
                for i, snapshot in enumerate((1, 3)):
                    for upper in (False, True):
                        depths = [4, 3, 2] if upper else [0, 1, 2]
                        row = 2 * i + upper
                        for j, ch in enumerate(inputs):
                            field = raw[snapshot, ch, ::2, :, ::2]
                            expected = np.take(field, depths, axis=1)
                            if ch == 3 and wall_p:
                                expected = np.broadcast_to(expected[:, :1, :], expected.shape)
                                if len(inputs) == 1:
                                    expected = expected[:, :1, :]
                            np.testing.assert_array_equal(x[row, j], expected)
                        for j, ch in enumerate(outputs):
                            expected = np.take(raw[snapshot, ch, ::2, :, ::2], depths, axis=1)
                            np.testing.assert_array_equal(y[row, j], -expected if upper and ch == 1 else expected)

    def test_train_normalization_and_split(self):
        from . import suite

        raw = np.arange(301 * 5 * 3 * 4 * 3, dtype=np.float32).reshape(301, 5, 3, 4, 3)
        coords = {'x': np.arange(3), 'y': [-1, -.25, .25, 1], 'z': np.arange(3)}
        with (
            patch.object(trainer, '_open_data_zarr', side_effect=[raw, raw + 1e5]),
            patch.object(trainer, '_open_channel_axis', side_effect=lambda _, axis: np.asarray(coords[axis])),
        ):
            data = suite.prepare_data('wall_pressure_q_to_velocity', max_samples=3, workers=1)
        self.assertEqual(data.selection['train']['slice'], [200, 203, 1])
        self.assertEqual(data.selection['validation']['examples'], 6)
        self.assertFalse(data.selection['test']['loaded'])
        self.assertEqual(data.train[1].shape[3], 2)  # even grid: no shared center plane
        for tensor, mean, std in ((data.train[0], data.x_mean, data.x_std),
                                  (data.train[1], data.y_mean, data.y_std)):
            torch.testing.assert_close(mean, tensor.double().mean((0, 2, 4)).float())
            torch.testing.assert_close(std, tensor.double().std((0, 2, 4)).float())
        self.assertGreater(data.val[0].min(), data.train[0].max())

    def test_constant_layer_stays_finite_without_large_weight(self):
        from . import suite

        tensor = torch.arange(96, dtype=torch.float32).reshape(4, 2, 3, 2, 2)
        tensor[:, :, :, 0, :] = 6
        mean, scale = suite._stats(tensor)
        torch.testing.assert_close(mean[:, 0], torch.full((2,), 6.0))
        torch.testing.assert_close(scale[:, 0], torch.ones(2))
        torch.testing.assert_close(scale[:, 1], tensor[:, :, :, 1, :].std((0, 2, 3)))

    def test_wall_distance_is_nonuniform_and_unchanged_by_normalization(self):
        from . import suite

        rng = np.random.default_rng(42)
        raw = rng.normal(size=(301, 5, 3, 7, 3)).astype('f4')
        coords = {'x': np.arange(3), 'y': [-2., -1.9, -1., 0., 1., 1.9, 2.], 'z': np.arange(3)}
        with (
            patch.object(trainer, '_open_data_zarr', side_effect=[raw, raw, raw, raw]),
            patch.object(trainer, '_open_channel_axis', side_effect=lambda _, axis: np.asarray(coords[axis])),
        ):
            baseline = suite.prepare_data('wall_pressure_to_velocity', max_samples=2, workers=1)
            data = suite.prepare_data('wall_pressure_distance_to_velocity', max_samples=2, workers=1)
        for a, b in zip(data.train, baseline.train):
            torch.testing.assert_close(a, b)
        self.assertEqual(data.train[0].shape[3], 1)  # do not preload repeated planes
        expected_distance = torch.tensor([0., .05, .5, 1.])
        torch.testing.assert_close(data.wall_distance, expected_distance)
        dl, batches = trainer.make_dataloaders(*data.train, data.x_mean, data.y_mean, data.x_std, data.y_std,
                                              batch_size=4, num_workers=0, device='cpu', wall_distance=data.wall_distance)
        x, y = next(batches(dl))
        self.assertEqual(x.shape, (4, 2, 2, 4, 2))
        torch.testing.assert_close(x[:, 1], expected_distance[None, None, :, None].expand_as(x[:, 1]))
        normalized_pressure = (data.train[0] - data.x_mean[None, :, None, :, None]) / data.x_std[None, :, None, :, None]
        torch.testing.assert_close(x[:, :1], normalized_pressure.expand_as(x[:, :1]))
        torch.testing.assert_close(y.mean((0, 2, 4)), torch.zeros(3, 4), atol=1e-6, rtol=0)
        mean = data.y_mean[None, :, None, :, None]
        scale = data.y_std[None, :, None, :, None]
        torch.testing.assert_close(y * scale + mean, data.train[1])
        self.assertEqual(data.representation['input_fields'], ['p_wall', 'wall_distance'])

    def test_all_variants_train(self):
        from . import suite

        raw = np.random.default_rng(42).normal(size=(301, 5, 3, 5, 3)).astype('f4')
        coords = {'x': np.arange(3), 'y': [-1., -.8, 0., .8, 1.], 'z': np.arange(3)}
        for task in suite.TASKS:
            with (
                self.subTest(task=task),
                patch.object(trainer, '_open_data_zarr', side_effect=[raw, raw]),
                patch.object(trainer, '_open_channel_axis', side_effect=lambda _, axis: np.asarray(coords[axis])),
                patch.object(trainer, 'NUM_WORKERS', 0),
                patch.object(trainer, 'save_model_to_s3') as checkpoints,
            ):
                data = suite.prepare_data(task, max_samples=2, workers=1)
                result = trainer.run_trial({'c': 2, 'n_blocks': 1}, data=data, device='cpu', epochs=1)
                self.assertTrue(np.isfinite(result['val_mse']))
                self.assertEqual(result['arch']['in_ch'], len(data.representation['input_fields']))
                self.assertEqual(result['normalization']['y_mean'], data.y_mean.tolist())
                self.assertEqual(checkpoints.call_count, 2)

    def test_early_stop_allows_two_epochs_after_scheduler_reduces_lr(self):
        x = torch.zeros(2, 1, 2, 1, 2)
        y = torch.zeros(2, 3, 2, 2, 2)
        data = trainer.TrainingData((x, y), (x, y), torch.zeros(1), torch.ones(1),
                                    torch.zeros(3), torch.ones(3))
        rates = []

        def train(model, optimizer, loss, batches, loader):
            rates.append(optimizer.param_groups[0]['lr'])
            return 1.0

        with (
            patch.object(trainer, '_run_epoch', side_effect=train),
            patch.object(trainer, '_val_mse', return_value=1.0),
            patch.object(trainer, 'save_model_to_s3') as save,
        ):
            result = trainer.run_trial({'c': 2, 'n_blocks': 1}, data=data, device='cpu',
                                       epochs=15, lr=1e-4, num_workers=0, early_stop_patience=4)
        self.assertEqual(rates, [1e-4] * 5 + [5e-5] * 2)
        self.assertEqual(result['epochs_completed'], 7)
        self.assertEqual(result['stop_reason'], 'early_stopping')
        self.assertEqual(result['best_epoch'], 0)
        self.assertEqual(save.call_count, 2)
