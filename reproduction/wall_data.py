# Read pressure-only wall examples and reflect upper-wall targets into inward coordinates.
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
from types import MappingProxyType

import numpy as np
import torch
from torch.utils.data import Dataset

# Lower-wall DNS indices, verified on the common 129-plane A1/validation grid.
PAPER_DEPTHS = MappingProxyType({
    'guastoni_near': (13,), 'guastoni_far': (35,),
    'parikh_near': (17,), 'parikh_far': (30,),
    'near_wall_slab': tuple(range(32)), 'half_channel': tuple(range(65)),
})


class WallDataset(Dataset):
    """Retained CPU arrays with the source snapshot index and wall label per example."""
    def __init__(self, pressure, velocity, snapshots, walls, distance):
        self.pressure = torch.from_numpy(pressure)
        self.velocity = torch.from_numpy(velocity)
        self.snapshots, self.walls = snapshots, walls
        self.distance = distance

    def __len__(self):
        return len(self.pressure)

    def __getitem__(self, index):
        row, wall = divmod(index, len(self.walls))
        return {'pressure': self.pressure[index], 'velocity': self.velocity[index],
                'snapshot': self.snapshots[row], 'wall': self.walls[wall]}


def load_wall_split(source, y, snapshots, depths, *, split, workers=4):
    """Materialize only the requested wall pairs from a caller-selected split source.

    Source layout: [snapshot, field, X, Y, Z], with u,v,w,p first. Train uses
    both walls from one source read per snapshot; validation uses lower only.
    Train and validation must be passed as separate, preselected sources and
    ranges. No source is opened here. Returned fields are in raw export units.
    Plane output: pressure [1,X,Z], velocity [3,X,Z]. Multi-depth output:
    pressure [1,X,1,Z], velocity [3,X,Y,Z]. Pass Y=1 explicitly to a volume
    consumer by unsqueezing the plane batch at dimension 3, if needed.
    """
    if split not in ('train', 'validation'):
        raise ValueError('split must be train or validation; reserved test is not loaded here')
    shape = source.shape
    if len(shape) != 5 or shape[1] < 4 or min(shape) < 1:
        raise ValueError('source must have [snapshot,field,X,Y,Z] with u,v,w,p first')
    nt, _, nx, ny, nz = shape
    if not isinstance(snapshots, range) or not snapshots or snapshots.step < 1 or not (0 <= snapshots[0] <= snapshots[-1] < nt):
        raise ValueError('snapshots must be a nonempty increasing range inside the source')
    if not isinstance(workers, Integral) or workers < 1:
        raise ValueError('workers must be positive')
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (ny,) or ny < 2 or not np.isfinite(y).all() or not (np.diff(y) > 0).all():
        raise ValueError('y must match the source and be finite and strictly increasing')
    inward = y - y[0]
    walls = ('lower', 'upper') if split == 'train' else ('lower',)
    if len(walls) == 2 and not np.allclose(inward, y[-1] - y[::-1], rtol=1e-7, atol=1e-10):
        raise ValueError('both-wall pairing requires a mirror-symmetric y grid')
    depths = tuple(depths)
    if (not depths or not all(isinstance(d, Integral) and 0 <= d <= (ny-1)//2 for d in depths)
            or any(a >= b for a,b in zip(depths,depths[1:]))):
        raise ValueError('depths must be distinct increasing lower half-channel indices')
    lo = np.asarray(depths, dtype=np.intp)
    hi = ny-1-lo
    n = len(snapshots)*len(walls)
    # For one depth, use the same pressure and target layout as the 2D models.
    pressure = np.empty((n, 1, nx, nz) if len(lo)==1 else (n, 1, nx, 1, nz), dtype=np.float32)
    velocity = np.empty((n, 3, nx, nz) if len(lo)==1 else (n, 3, nx, len(lo), nz), dtype=np.float32)

    def read_and_store(row):
        # One selection: pressure and targets are stored in the same full-snapshot chunk.
        frame = np.asarray(source[snapshots[row], :4, :, :, :], dtype=np.float32)
        for i, wall in enumerate(walls):
            target_y = lo if wall == 'lower' else hi
            wall_y = 0 if wall == 'lower' else ny-1
            out = row*len(walls)+i
            if len(lo) == 1:
                pressure[out] = frame[3:4,:,wall_y,:]
                velocity[out] = frame[:3,:,target_y[0],:]
            else:
                pressure[out] = frame[3:4,:,wall_y:wall_y+1,:]
                velocity[out] = np.take(frame[:3],target_y,axis=2)
            if wall == 'upper':
                velocity[out,1] *= -1

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Limit in-flight tasks and propagate exceptions before returning a partial dataset.
        for start in range(0,len(snapshots),workers):
            for _ in pool.map(read_and_store, range(start,min(start+workers,len(snapshots)))):
                pass
    return WallDataset(pressure, velocity, snapshots, walls, inward[lo])
