# Pressure-only datasets for the paper reproductions

The `reproduction.wall_data.load_wall_split` loader takes an already-open source array and a snapshot range. It reads each requested snapshot once, retains only one pressure plane and the requested velocity depths per example, and does not write a cache or alter the DNS. Training returns lower and upper as **separate examples**, not as two input channels. The upper view indexes velocity from the upper wall inward and flips `v` only. Each example carries `snapshot` and `wall`. The center plane is observed in both views; those examples are not independent.

| Split | Source | Snapshot indices | Wall examples |
|---|---|---|---|
| Train | `s3://simulations/flow_export/A1/data.zarr` | `[200:3196)` | 5,992 from 2,996 snapshots |
| Validation | `s3://simulations/validation/re200-sr1etot/data.zarr` | `[200:1001)` | 801 lower-wall examples |
| Reserved test | A1 | `[3607:3999)` | Not passed to this loader |

The loader returns raw float32 fields at native `128×128` x–z, with no downsampling or normalization. Fit pressure normalization and velocity means on the reflected training pairs only. Inspect `dataset.distance` for the target distances in export units. The preflight budget for those two full windows was about 136 GB of encoded objects per pass, irrespective of the number of retained planes. The full two-wall volume has a much larger RAM footprint than a single velocity plane; budget that separately before materializing it. Designate an independent validation source before opening the arrays; split assignment is the caller's responsibility, not inferred from filenames.

```python
# Build a single paper's pair of datasets from approved read-only arrays and matching y axes.
from reproduction.wall_data import PAPER_DEPTHS, load_wall_split

levels = PAPER_DEPTHS['parikh_near']  # use one model per target plane
train = load_wall_split(a1, y_a1, range(200, 3196), levels, split='train')
val = load_wall_split(validation, y_val, range(200, 1001), levels, split='validation')
```

`PAPER_DEPTHS` also contains `guastoni_near`, `guastoni_far`, `parikh_far`, `near_wall_slab`, and `half_channel`. Multi-depth examples are `[1,X,1,Z]` pressure and `[3,X,Y,Z]` velocity; single-plane examples are `[1,X,Z]` and `[3,X,Z]`. For the spectral linear estimator's single-plane case, insert a singleton y axis in the batched velocity. The data loader is separate from the existing `networks/full` trainer.

Synthetic test: `OMP_NUM_THREADS=1 python -m unittest -v reproduction.test_wall_data`.
