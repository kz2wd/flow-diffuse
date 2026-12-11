# Prepare the paired half-channel ablations and launch one run at a time.
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import torch

from .. import train_channel as trainer

ARCH = {'c': 96, 'n_blocks': 15}
EPOCHS, LR, XZ_STRIDE, SEED = 20, 1e-4, 2, 42
DISTANCE_TASK = 'wall_pressure_distance_to_velocity'
STD_MIN = 1e-6
# (stored input fields, target fields, read wall pressure instead of volume pressure)
TASKS = {
    'wall_pressure_to_q': ((3,), (4,), True),
    'full_q_to_velocity': ((4,), (0, 1, 2), False),
    'wall_pressure_q_to_velocity': ((3, 4), (0, 1, 2), True),
    'full_pressure_to_velocity': ((3,), (0, 1, 2), False),
    'wall_pressure_to_velocity': ((3,), (0, 1, 2), True),
    'wall_pressure_to_u': ((3,), (0,), True),
    'wall_pressure_to_v': ((3,), (1,), True),
    'wall_pressure_to_w': ((3,), (2,), True),
    DISTANCE_TASK: ((3,), (0, 1, 2), True),
}
FIELD_NAMES = ('u', 'v', 'w', 'p', 'critq')


def representation(task):
    inputs, outputs, wall_p = TASKS[task]
    fields = ['p_wall' if c == 3 and wall_p else FIELD_NAMES[c] for c in inputs]
    cfg = {
        'input_fields': fields,
        'normalized_input_fields': fields.copy(),
        'normalization_scheme': 'train_per_field_per_y_v1',
        'near_constant_std_threshold': STD_MIN,
        'target_fields': [FIELD_NAMES[c] for c in outputs],
        'example_order': ['lower', 'upper'],
        'y_order': 'wall_to_center',
        'odd_grid_center': 'included_in_both',
        'upper_velocity_convention': 'negate_v',
        'xz_stride': XZ_STRIDE,
    }
    if task == DISTANCE_TASK:
        fields.append('wall_distance')
        cfg['wall_distance_scaling'] = 'physical_distance_divided_by_channel_half_gap'
    return cfg


def load_halves(source, snapshots, task, *, workers=4):
    """Return [2T,C,X,Y,Z] tensors; adjacent examples come from opposing walls."""
    inputs, targets, wall_p = TASKS[task]
    nt, nc, nx, ny, nz = source.shape
    if workers < 1 or ny < 2 or not snapshots or not (0 <= snapshots[0] <= snapshots[-1] < nt):
        raise ValueError('Need positive workers, two walls, and nonempty in-bounds increasing snapshots')
    first, last = min(inputs + targets), max(inputs + targets)
    if nc <= last:
        raise ValueError(f'Task {task} requires field index {last}, but only {nc} fields are available')
    sx, sz = len(range(0, nx, XZ_STRIDE)), len(range(0, nz, XZ_STRIDE))
    depth = (ny + 1) // 2
    x_depth = 1 if wall_p and len(inputs) == 1 else depth
    x = np.empty((2 * len(snapshots), len(inputs), sx, x_depth, sz), dtype=np.float32)
    y = np.empty((2 * len(snapshots), len(targets), sx, depth, sz), dtype=np.float32)
    stride = slice(None, None, XZ_STRIDE)

    def read(row):
        frame = np.asarray(source[snapshots[row], first:last + 1, stride, :, stride], dtype=np.float32)
        for side, planes in enumerate((slice(0, depth), slice(-1, -depth - 1, -1))):
            dst = 2 * row + side
            for j, field in enumerate(inputs):
                if field == 3 and wall_p:
                    wall = 0 if side == 0 else ny - 1
                    x[dst, j] = frame[field - first, :, wall:wall + 1, :]
                else:
                    x[dst, j] = frame[field - first, :, planes, :]
            for j, field in enumerate(targets):
                y[dst, j] = frame[field - first, :, planes, :]
                if side == 1 and field == 1:
                    y[dst, j] *= -1

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Bound queued work and temporary volume allocations.
        for start in range(0, len(snapshots), 32 * workers):
            for _ in pool.map(read, range(start, min(start + 32 * workers, len(snapshots)))):
                pass
    return torch.from_numpy(x), torch.from_numpy(y)


def _stats(tensor):
    """Fit [C,Y] statistics by merging float64 moments over examples, x and z."""
    n, mean, m2 = 0, 0, 0
    for chunk in tensor.split(8):
        x = chunk.double()
        size = x.shape[0] * x.shape[2] * x.shape[4]
        var, mu = torch.var_mean(x, dim=(0, 2, 4), correction=0)
        delta = mu - mean
        total = n + size
        m2 = m2 + var * size + delta.square() * (n * size / total)
        mean = mean + delta * (size / total)
        n = total
    std = (m2 / max(1, n - 1)).sqrt().float()
    # Still center constant or near-constant planes, but do not amplify their errors.
    return mean.float(), torch.where(std <= STD_MIN, torch.ones_like(std), std)


def prepare_data(task, *, max_samples=None, workers=4, log=False):
    train_path, val_path = trainer.STORE_PATH, trainer.VALIDATION_STORE_PATH
    train, val = [trainer._open_data_zarr(path) for path in (train_path, val_path)]
    if train.ndim != 5 or val.ndim != 5 or train.shape[2:] != val.shape[2:]:
        raise ValueError('Training and validation spatial grid shapes differ or are invalid')
    for axis, size in zip('xyz', train.shape[2:]):
        a, b = [np.asarray(trainer._open_channel_axis(path, axis), dtype=np.float64)
                for path in (train_path, val_path)]
        if (a.shape != (size,) or b.shape != (size,) or not np.isfinite(a).all()
                or not np.isfinite(b).all() or not np.allclose(a, b, rtol=1e-7, atol=1e-10)):
            raise ValueError(f'Training and validation grids differ or are invalid on {axis}')
        if axis == 'y':
            if (size < 2 or not (np.diff(a) > 0).all()
                    or not np.allclose(a - a[0], a[-1] - a[::-1], rtol=1e-7, atol=1e-10)):
                raise ValueError('Both-wall pairing requires a strictly increasing, mirror-symmetric y grid')
            y_axis = a
    distance = None
    if task == DISTANCE_TASK:
        depth = (len(y_axis) + 1) // 2
        half_gap = (y_axis[-1] - y_axis[0]) / 2
        distance = torch.tensor((y_axis[:depth] - y_axis[0]) / half_gap, dtype=torch.float32)
    ranges = trainer.select_training_ranges(train.shape[0], val.shape[0], max_samples=max_samples)
    selection = {
        name: {'uri': f's3://{trainer.S3_BUCKET}/{val_path if name == "validation" else train_path}/data.zarr',
               'slice': [r.start, r.stop, r.step], 'snapshots': len(r), 'examples': 2 * len(r),
               'loaded': name != 'test'}
        for name, r in ranges.items()
    }
    if log:
        print(json.dumps(selection, indent=2), flush=True)
        print('Loading training halves...', flush=True)
    xtr, ytr = load_halves(train, ranges['train'], task, workers=workers)
    if log:
        print('Loading validation halves...', flush=True)
    xva, yva = load_halves(val, ranges['validation'], task, workers=workers)
    x_mean, x_std = _stats(xtr)
    y_mean, y_std = _stats(ytr)
    return trainer.TrainingData((xtr, ytr), (xva, yva), x_mean, x_std, y_mean, y_std,
                                task=task, wall='both', half_y=True, xz_stride=XZ_STRIDE,
                                selection=selection, representation=representation(task),
                                wall_distance=distance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=TASKS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true', help='print configuration without accessing S3')
    mode.add_argument('--run', action='store_true', help='load DNS, train, and write checkpoints to S3')
    parser.add_argument('--max-samples', type=int, help='cap source snapshots per split before pairing')
    parser.add_argument('--allow-full-dataset', action='store_true', help='explicitly allow uncapped RAM loading')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--channels', type=int, default=ARCH['c'])
    parser.add_argument('--early-stop-patience', type=int, help='consecutive epochs without a new best')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--project', default='channel_half_ablation_per_y')
    parser.add_argument("--padding-xz", choices=("zeros", "circular"), default="zeros")
    parser.add_argument("--run-name")
    args = parser.parse_args()
    if args.epochs < 1 or (args.max_samples is not None and args.max_samples < 1):
        parser.error('--epochs and --max-samples must be positive')
    if args.channels < 1:
        parser.error('--channels must be positive')
    if args.early_stop_patience is not None and args.early_stop_patience <= trainer.SCHEDULER_PATIENCE:
        parser.error('--early-stop-patience must exceed LR scheduler patience')
    arch = dict(ARCH, c=args.channels)
    if args.padding_xz != "zeros":
        arch["padding_xz"] = args.padding_xz
    if args.run and args.max_samples is None and not args.allow_full_dataset:
        parser.error('--run requires --max-samples or --allow-full-dataset')
    if args.plan:
        print(json.dumps({'task': args.task, 'arch': arch, 'epochs': args.epochs, 'lr': LR,
                          'early_stop_patience': args.early_stop_patience,
                          'early_stop_lr_grace': trainer.EARLY_STOP_LR_GRACE,
                          'scheduler_patience': trainer.SCHEDULER_PATIENCE,
                          'seed': args.seed, 'batch_size': trainer.BATCH_SIZE, 'device': args.device,
                          'max_samples': args.max_samples, 'project': args.project, 'run_name': args.run_name,
                          **representation(args.task)}, indent=2))
        return
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; no DNS was loaded')
    data = prepare_data(args.task, max_samples=args.max_samples, log=True)
    result = trainer.run_trial(arch, data=data, device=args.device, epochs=args.epochs, lr=LR,
                               early_stop_patience=args.early_stop_patience,
                               seed=args.seed, num_workers=0, log=True,
                               trackio_project=args.project, trackio_name=args.run_name, trial_label=args.task)
    print(json.dumps({k: v for k, v in result.items() if k != 'model'}, indent=2))


if __name__ == '__main__':
    main()
