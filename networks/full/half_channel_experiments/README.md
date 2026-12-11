# Both-wall half-channel ablations

Run 10 (`channel_full3_ptov/merry-cloud-10`) is the architecture reference: DataNet with 15 two-convolution blocks, 96 hidden channels, x/z stride 2, Adam at `1e-4`, batch size 4 and 20 epochs. It used one wall, so use the matched both-wall control for direct comparisons rather than comparing against Run 10's score. The suite uses seed 42 by default.

| Benchmark | CLI task | Question |
|---|---|---|
| B03 control (run first) | `wall_pressure_to_velocity` | Direct wall-only baseline on the new normalization. |
| Coordinate ablation (run second) | `wall_pressure_distance_to_velocity` | Does explicit physical wall distance improve the pressure-only model? Match all other settings to B03. |
| B01 | `wall_pressure_to_q` | How much DNS Q can be inferred from wall pressure? |
| B02 | `full_q_to_velocity` | How much velocity can be inferred from DNS Q in the same half? |
| B04 | `wall_pressure_q_to_velocity` | Does adding wall pressure improve over Q alone, and does DNS Q improve over wall pressure alone? |
| B07 | `wall_pressure_to_u` | Does a dedicated streamwise model beat the u channel of B03? |
| B08 | `wall_pressure_to_v` | Does a dedicated wall-normal model beat the v channel of B03? |
| B09 | `wall_pressure_to_w` | Does a dedicated spanwise model beat the w channel of B03? |
| Diagnostic | `full_pressure_to_velocity` | How much does pressure throughout the corresponding half improve over wall pressure alone? |

`Q` is the exported `critq`, not predicted Q. B02, B04 and volume pressure use privileged DNS inputs and are diagnostics, not wall-only results. “Full pressure” means **all y planes in the sample's half-channel**, not both halves supplied to a single prediction. In B04, wall pressure is broadcast over y and stacked with Q as the second model input. Predicted-Q staging (B05) is not part of this suite.

The coordinate ablation stacks `p_wall` (broadcast over y after normalization) with the **physical distance from the corresponding wall divided by the half-gap**. This comes from the actual nonuniform y grid, not the plane index. It is 0 at the wall and 1 at the centerline if sampled, identical for the reflected halves, and never z-scored. Only the pressure planes are retained in RAM; the coordinate channel is assembled per batch.

## Data contract

- Split by source and time first: A1 training (`200:3196` for the current export), independent validation (`200:1001`), and the untouched A1 test tail (`3607:3999`). Endpoints are exclusive. `--max-samples` caps snapshots per training/validation split, not the number of halves.
- Each snapshot yields two examples, lower then upper. Read wall to center from each side, reversing the upper y order and negating upper-wall `v` to express velocity in the inward-pointing coordinates. `u`, `w`, `p`, and Q are not sign-flipped. To assemble a whole-channel velocity field, undo the upper reflection and count the center only once.
- On the 129-plane y grid each half has 65 planes; the center plane belongs to both. Use every other x and z grid point, without averaging. The retained grid is `64 × 65 × 64` on the current export.
- Both halves stay in the same split. Fit means and sample standard deviations **per field and y index**, pooling training examples (both walls), x, and z. A wall-pressure plane still has a single mean/std; volume inputs and targets use depth profiles. Center layers whose std is at or below `1e-6` in export units but use a scale of 1 there to avoid over-weighting a numerically constant plane.
- Freeze those statistics for validation, inference, and test. Checkpoints store `[field][y]` means and scales (only DNS fields in the input stats) and, for the ablation, `wall_distance_profile`. To recover DNS units, multiply by the saved target scale and add the saved target mean before computing physical-unit errors or derivatives. A zero normalized prediction gives the training mean profile. Q still denotes the exported Q field, not Q recomputed from velocity fluctuations.
- Compare velocity variants using the same physical-unit, per-component scores versus distance to the wall. Compare Q prediction against a mean-Q baseline, not velocity MSE. The old smoke checkpoint and Run 10 used per-field stats pooled across y; do not compare their normalized losses with this suite.

## Running (from the repo root, in the project environment)

```sh
# No DNS or S3 access: inspect a configuration.
python -m networks.full.half_channel_experiments.suite wall_pressure_distance_to_velocity --plan

# After approving DNS access, run a small real-data smoke test first.
python -m networks.full.half_channel_experiments.suite wall_pressure_q_to_velocity --run --max-samples 8 --epochs 1 --project channel_half_ablation_per_y_smoke

# After checking available RAM, launch the baseline first and the matched ablation next.
python -m networks.full.half_channel_experiments.suite wall_pressure_to_velocity --run --allow-full-dataset
python -m networks.full.half_channel_experiments.suite wall_pressure_distance_to_velocity --run --allow-full-dataset
```

The trainer preloads one task at a time, writes best checkpoints to S3, and logs to Trackio when available. On the current grid and splits the wall pressure + DNS Q run retains about 38 GiB of float32 CPU tensors before process/IO overhead. Confirm RAM before loading; stride 2 reduces the retained arrays and model grid, but may not reduce S3 traffic proportionately when Zarr chunks cover a full snapshot. Keep real-data smoke runs separate from benchmark scores.

```sh
# Synthetic tests only; no DNS data or S3 checkpoint writes.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest -v networks.full.half_channel_experiments.test_suite
```

The trainer keeps the legacy batch-averaged validation objective for checkpoint selection and Trackio spectral logs. For final benchmark reporting, aggregate physical-unit squared errors by sample count, including the last batch.
