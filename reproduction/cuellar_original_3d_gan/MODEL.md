# Cuéllar 3D-GAN: PyTorch architecture

This module implements the two generators' shared convolutional architecture and discriminator. It is not a port of the older limited-sensor `framework.py` prototype or of the DNS training pipeline.

## Generator nodes

`wall_pool → stem (C9) → wall_upsample → stem_activation (PReLU) → first_lift → residuals / lifts → trunk_end (C3) + skip_upsample(first_lift output) → pre_head → head (linear C9)`.

- `C9` and `C3` use 9³ and 3³ kernels, respectively, stride 1 and zero SAME padding. The stem/trunk have 64 features, each residual block is `h + C3(PReLU(C3(h)))`, and there is no batch normalization. A wall-normal lift is nearest-neighbor replication in Y followed by a learned C3 and PReLU; the global shortcut uses replication only. PReLU slopes are per channel and start at zero.[1][3][4]
- In case A and the sensor follow-up, the authors' executed architectures add a **linear 64→256 C3** before the final three-channel C9. This node is not explicit in Figure 3's width description; including it matches the author code and the original case A parameter count.[1][3][4]
- The sensor follow-up's wall-parallel nearest upsampling is between `stem` and `stem_activation`. `xz_scale` takes an integer or `(scale_x, scale_z)`. Provide already-coarse observations, or set `pool_wall=True` for the author H-script order (average-pool dense input, apply C9 on the coarse wall, then upsample features). Dense input must be divisible by the scale in each wall-parallel direction. Point-strided or independently preprocessed observations should enter as coarse inputs, not be pooled again.[2][4]

| `architecture` | Native target `[X,Y,Z]` | Pre-residual Y lift | Y lifts after zero-based residual indices | C3 pre-head |
|---|---|---|---|---|
| `A` | `[64,64,64]` | ×2 | `6,12,18,24,30` | 64→256 |
| `B` | `[64,48,64]` | ×3 | `5,10,15,20` | no |
| `C` | `[64,32,64]` | none | `6,12,18,24,30` | no |
| `D` | `[64,32,64]` | ×2 | `7,14,21,28` | no |
| `limited` | `[64,64,64]` | ×2 | `6,12,18,24,30` | 64→256 |

The original schedules and 32 residuals in every case follow Table 2 and Appendix A. For C, use the topology of `run_trainingCnp.py::architecture04` with the paper's 32 residuals; the script's `main()` instead selects a 48-block sensitivity variant (`architecture05`). A/B/D map to `run_trainingA.py::architecture03`, `run_trainingB.py::architecture04`, and `run_trainingDnp.py::architecture04`; the sensor case maps to `run_trainingH-64.py` and the coarser `H-*` variants (`architecture01`).[1][3][4]

## Discriminator and losses

`Discriminator.features → channels-last-order flatten → Linear(1024) → LeakyReLU(.2) → Linear(1)`; each feature node is `C3 → LeakyReLU(.2)`. The `(width,stride)` sequence is `(64,1),(64,4),(128,1),(128,2),(256,1),(256,2),(512,1),(512,2)`; C/D omit the final `(512,2)`. Strided padding follows Keras SAME. `forward(velocity)` returns a `[B,1]` logit for stable BCE; `predict_proba(velocity)` applies the published sigmoid. It sees velocity only and is not conditioned directly on the wall.[1][3][4]

`generator_loss(prediction, target, fake_logits, adv_weight=1e-3, label_smoothing=0.2)` implements component/voxel/batch mean MSE plus the non-saturating generator BCE. Use `adv_weight=0` and omit logits for the original paper's MSE-only ablation. `discriminator_loss(real_logits, fake_logits)` averages real and fake BCEs with the factor `0.5` used in the author scripts; `average_terms=False` recovers the printed sum. Each loss draws fresh uniform per-example label offsets from `[0,0.2)` by default (subtract from positive labels, add to negative labels as in the released code); `label_smoothing=0` recovers the unsmoothed equations. These are single-process scalar means, not the author TensorFlow distribution reductions.[1][3][4]

## Local shape choices

- Input is `[B,1,X,1,Z]` with pressure only. `in_channels=3` is an explicit opt-in to the original input width; the code never synthesizes or inserts shear channels. Output is `[B,3,X,Y,Z]`, ordered `u,v,w` by the caller's target. X/Z are dynamic in G and fixed at D construction because of its dense head.
- `Generator(32)` selects C for the near-wall slab; `Generator(65)` selects A and extends the **upper Y padding of the final C9 by one plane**. Given the same generator weights and inputs, the first 64 output planes are unchanged from `Generator(64)`, and the extra output is computed by the learned C9, not a repeat or interpolation of the final velocity. This is a project grid adaptation, not a learned physical remapping or a publication result. D at Y=65 retains A's stride pattern but has a correspondingly wider flattened input to `Linear(1024)`.
- `Generator(65, architecture='limited', xz_scale=4)` maps a coarse `[B,1,16,1,16]` measurement to `[B,3,64,65,64]`. Pair it with `Discriminator((64,65,64), architecture='limited')`. `Generator(architecture='A', in_channels=3)` and `Discriminator(architecture='A')` select the source-width/native-shape A graph. Smaller `width`/`dense_units` are for tests and are not paper settings.
- The modules do not select physical Y planes, convert grids, normalize DNS, or implement a training loop. The caller is responsible for target coordinates, pressure preprocessing, train-only statistics and any physical diagnostics.

## Verification

`OMP_NUM_THREADS=1 python -m unittest -v reproduction.cuellar_original_3d_gan.test_model` from the project root. Tests cover A–D depth/schedule and representative source parameter counts, both local tensor geometries, sensor lifting, loss formulas and one Adam step in each of MSE-only and adversarial modes on synthetic CPU tensors. No DNS data, checkpoints or training runs are used.
## Sources

[1] https://doi.org/10.1017/jfm.2024.432
[2] https://doi.org/10.1007/s00162-024-00718-w
[3] https://github.com/erc-nextflow/3D-GAN/tree/02849c65b6209264761a4313df30b2fa8414d276
[4] https://github.com/erc-nextflow/3D-GAN-limited-sensors/tree/f8d290a1110fdfeef77a7f32e18de19bc02f7be4
