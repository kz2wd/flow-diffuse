# Pressure-only turbulence reconstruction: comparison plan

Start with [the context audit](00_context_audit.ipynb). These are executable planning notebooks, not completed paper reproductions. No DNS payload, model weights or training are accessed by running them. The paper-native and local-adaptation tracks are distinct: no result on A1 should be labeled a paper reproduction without the paper-native data, sensor operator, targets and protocol.

## What the current setup actually is

- `networks/full/BENCHMARKS.md`: A1 train `[200:3196)`, independent re200-sr1etot validation `[200:1001)`, and reserved A1 test `[3607:3999)`. Index ranges, not verified physical times. Fit all preprocessing on training only. Keep the test tail unopened until settings freeze.
- `networks/full/full_3.ipynb` cell 3: effective `wall_pressure_to_velocity`, lower wall (resolved by trainer), `HALF_Y=True`, `XZ_STRIDE=2`. This is a **coarsened regular pressure plane**, not a point-sparse sensor mask. Project goal is full gap, but the current comparison anchor B03 targets the lower half, including the center plane. `train_channel.py` defaults to a different task: set B03 explicitly.
- Tracked A1 normalization manifest: x/y/z `128 × 129 × 128`, raw field order traced through the trainer: `u,v,w,p` plus the separate Q diagnostic. With stride 2, current input/target spatial shapes are `64×1×64` and `64×65×64` respectively; the trainer point-strides both without filtering. This is derived from tracked configuration, not a live read. Do not reuse the tracked stride-1 normalization for stride 2.
- `validation.md` documents target Reτ=200 and nominal `Lx/δ=4π, Ly/δ=2, Lz/δ≈4π/3`. Before any DNS run confirm the exact A1 and validation coordinates, viscosity and friction scaling, pressure definition/gauge, output cadence, and stationarity. Match physical spacings or common resolved wavelengths, not equal array indices. At nominal Reτ, a 64×64 project grid is about Δx⁺=39, Δz⁺=13, unlike the GAN minimal box (~10, ~5); equal pixel count is not equal sensor density.[2]

## Ranked experiments

- **R00 — pressure-only linear and B03 anchors:** [Encinar & Jiménez](encinar_jimenez_wall_lse/01_adaptation.ipynb) is the cheapest way to map linearly recoverable scales and depths; its pressure-only figures are from higher-Re data. The project B03 residual CNN and a training mean profile provide the other references.[5]
- **R01 — closest scientific comparison:** [Cuéllar's limited-sensor 3D-GAN](cuellar_limited_wall_sensors/01_adaptation.ipynb), §3.3 Fig. 11. It measures pressure only at Reτ=200 and predicts all three fluctuations through the half-channel, but uses a minimal box and a different y grid. Compare wall-distance/component trends, not raw scores.[1][2]
- **R02 — cheap planar control:** [Guastoni's FCN](guastoni_convolutional_networks/01_adaptation.ipynb) predicts independent x–z planes in open-channel flow with pressure plus both shear channels. Use a one-channel retrained FCN and matched B03 slices. FCN-POD is optional, not the first pass.[3]
- **R03 — probabilistic comparison:** [Parikh's flow matching](parikh_conditional_flow_matching/01_adaptation.ipynb) models velocity planes, not a jointly coherent volume. Start with one plane. Keep the unconditional prior design and train a one-output pressure likelihood/forward operator; compare conditional, unconditional and deterministic predictors.[4]
- **R04 — architecture and quadrant reference:** [Cuéllar's original 3D-GAN](cuellar_original_3d_gan/01_adaptation.ipynb) documents learned depth lifting, slab definitions and quadrant analysis. Its three-sensor results are not a pressure-only comparison; don't duplicate R01 just to reproduce a second GAN on A1.[2]

### Other articles worth reading, not first implementations

- Güemes et al.: coarse wall measurements to velocity planes; useful when input resolution and target resolution are varied independently, but uses pressure and shear.[7]
- Wang, Wang & Zaki: adjoint-variational observability with time-resolved wall data; useful physical interpretation, not a single-frame leaderboard entry.[6]
- Amaral et al.: resolvent-based spatial/temporal estimation from wall pressure and shear; useful follow-on when cadence, history and forcing-statistics assumptions are specified.[9]
- He et al.: continuous pressure-only data assimilation via the pressure Poisson equation; relevant to the project's physics guidance but uses time evolution rather than an instantaneous map.[8]
- Parikh et al., Patched Flow Matching: directly relevant if sparse pressure samples must first be turned into a dense pressure map; it reconstructs the pressure field, not the velocity volume. Benchmark the end-to-end chain separately.[10]

## Run order and decision gates

1. **Lock the context:** verify small coordinate metadata and pressure convention, actual `y+` plane nearest the requested distance (report mismatch), and split timing. Choose the first shared output plane around `y+≈20` and a half-channel profile. Inventory touched Zarr chunks and encoded bytes before requesting a bounded payload run. Do not cut periodic x/z subwindows without revisiting padding/wavenumbers.
2. **Calibrate the baseline:** same exact held-out snapshots, target grid, component order, train-only centering and velocity units for mean profile, LSE and B03. Pin a B03 checkpoint trained on that split/grid or retrain it; do not reuse an incompatible artifact. Evaluate validation first. Use the stride-2 setup for the initial same-grid comparison. If later testing sensor density, hold the output grid fixed; run point subsampling and area averaging as distinct sensor operators and don't assume sparse-mask equivalence.
3. **Isolate model effects:** planar FCN and half-channel GAN can progress independently after R00. For GAN, run the same depth-lifting generator with MSE alone and then with the adversarial term, holding preprocessing, checkpoint rule and training budget fixed. Optional three-sensor ablation only as privileged diagnostic using solver-consistent wall shear derived from DNS (verify viscosity, derivative and wall sign); not a deployment result. If depth/grid changes, rerun all comparators on common physical coordinates. Test a shallow near-wall slab before full gap.
4. **Assess the stochastic model:** run pressure-only flow matching near `y+≈20` with a fixed ensemble size and an unconditional control, then expand to the shallower/deeper planes. Score ensemble mean for paired fidelity and individual samples for statistics. Separately assess the forward operator on held-out DNS so reusing it for guidance and reporting its residual isn't mistaken for independent validation. Quantify reliability using empirical interval coverage and spread–skill, not spread alone.
5. **Score and freeze:** per-component pooled physical MSE and skill against the actual training mean profile on identical points; report DNS-variance-normalized MSE separately and mask near-zero variance. Add RMS, Reynolds stress, x–z spectra and spectral error (phase-sensitive, check Parseval), 3D divergence/wall BCs and quadrants where applicable. For FM add CRPS and interval coverage by depth/component. Report seed variability, paired temporal-block intervals if cadence supports them, parameter count, memory, runtime and per-draw versus per-ensemble cost. After freezing, score the untouched A1 test tail separately from independent-run validation.

Status: literature/context audit and synthetic notebook checks only. No scored DNS runs, external installs, or trainer changes.

## Sources

[1] https://doi.org/10.1007/s00162-024-00718-w — Cuéllar et al. (2024), Some effects of limited wall-sensor availability on flow estimation with 3D-GANs
[2] https://doi.org/10.1017/jfm.2024.432 — Cuéllar et al. (2024), Three-dimensional generative adversarial networks for turbulent flow estimation from wall measurements
[3] https://doi.org/10.1017/jfm.2021.812 — Guastoni et al. (2021), Convolutional-network models to predict wall-bounded turbulence from wall quantities
[4] https://doi.org/10.1017/jfm.2026.11193 — Parikh et al. (2026), Conditional flow matching for generative modelling of near-wall turbulence with quantified uncertainty
[5] https://doi.org/10.1103/PhysRevFluids.4.114603 — Encinar & Jiménez (2019), Logarithmic-layer turbulence: A view from the wall
[6] https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/what-is-observable-from-wall-data-in-turbulent-channel-flow/F27C812082A7CC452A2DBFC62910CCF7 — Wang et al. (2022), What is observable from wall data in turbulent channel flow?
[7] https://arxiv.org/abs/2103.07387 — Güemes et al., From coarse wall measurements to turbulent velocity fields through deep learning
[8] https://doi.org/10.1017/jfm.2026.11922 — Modulation of vorticity flux from wall-pressure footprints via continuous data assimilation
[9] https://doi.org/10.1017/jfm.2021.764 — Amaral et al. (2021), Resolvent-based estimation of turbulent channel flow using wall measurements
[10] https://arxiv.org/abs/2606.22084 — Parikh et al. (2026), Patched Flow Matching: Generative Wall-Pressure Reconstruction Beyond Training-Domain Scales from Sparse Sensors
