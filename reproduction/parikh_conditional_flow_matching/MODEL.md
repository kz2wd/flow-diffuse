# Parikh pressure-only model

This single-plane adaptation of Parikh, Fan & Wang uses one clean velocity fluctuation plane (`[B,3,X,Z]`, channels `u′,v′,w′`) and one aligned wall-pressure fluctuation plane (`[B,1,X,Z]`). Train a separate instance for the selected height; the prior sees neither pressure nor masks during training. Prepare velocity/pressure fluctuations and any normalization upstream, consistently across training and inference. The paper's prior instead encodes three wall-normal heights, and its forward model predicts pressure and two shear stresses.[1]

## Exact flow boxes

**Prior training, §2.3, (2.5), (2.7a,b).** Clean velocity `x1`, independent `x0 ~ N(0,I)`, and independent `t ~ Uniform[0,1]` per item → `s(t)=1-(1-sigma_min)t`, `xt=t*x1+s(t)*x0` → time-conditioned U-Net `vθ(t,xt)` → MSE against `x1-(1-sigma_min)*x0`. This target is algebraically identical to (2.7b) on the sampled path for `s(t)>0` and avoids division. The *standard deviation*, not the variance, evolves linearly, as in the displayed equation. Default `sigma_min=1e-3` comes from the authors' configuration.[1][2]

**Pressure training, §2.5 and Appendix A.** Aligned full-observation 32×32 velocity/pressure patches → residual pressure U-Net `Fφ: 3→1` → supervised pressure MSE → optimizer update → collect post-burn-in weight checkpoints. The patch extraction and optimizer loop belong to the caller; the same weights evaluate the full grid directly rather than stitching patches. `SWAG.collect()` captures the live model, or `SWAG.collect(pressure_state_dict)` captures a matching checkpoint. The authors' released configuration uses Adam, `lr=1e-3`, rank five, and collects at zero-based epochs greater than four that are multiples of five, plus the last epoch.[1][2]

**SWAG, (2.12)–(2.15).** All collected weights → `μ=E[φ]`, `d=E[φ²]-μ²` → last `K` weight vectors centered on final `μ` form the columns of `H` → `φ*=μ+sqrt(d)⊙z1/sqrt(2)+H z2/sqrt(2*(K-1))`, with independent standard-normal vectors. The implementation holds moments and the last `max_rank` raw vectors in checkpointable buffers, using the number available up to `max_rank=5` and requiring at least two. The paper's displayed final-mean centering differs from the authors' code, which stores deviations from the *running* mean at collection. The default variance floor is zero (clip negative roundoff); opt into the released code's positive floor with `variance_floor=1e-6`. `predictive_moments` returns pressure mean and population standard deviation across independent weight draws; this spread does not include sensor noise.[1][2]

**Zero-shot conditional inference, (2.8)–(2.11), §3.3.** Start from `xt ~ N(0,I)` at `t=0` → draw one `φ*` per observed trajectory, fixed across its integration → prior `v=vθ(t,xt)` → endpoint predictor `xhat1=xt+(1-t)*v` → forward pressure `yhat=Fφ*(xhat1)` → binary mask selects observed cells → `D=mean_observed((yhat-y)^2)` → `g=∇xt D` through **both** `vθ` inside `xhat1` and `Fφ*` → corrector `v'=−b*||v||₂*g/||g||₂` per sample (`v'=0` when `g=0`) → `x_next=xt+Δt*(v+v')`. This is one predictor/corrector evaluation per Euler step, not a second ODE integrator or a pressure-conditioned prior. Default `b=1`, `steps=250` uniform updates on `[0,1]` (`t_i=i/250`); the authors' conditional script uses 250 grid *points* (249 updates) when configured with 250. With no observations or an empty mask, the correction and pressure operator are skipped, yielding §2.3's unconditional Euler integrator. A plain pressure operator is an explicit deterministic ablation.[1][2]

`D` has the direction of a fixed-variance Gaussian negative log likelihood up to a positive scale; normalization in (2.11) cancels that scale. This is guided sampling with a terminal extrapolation, not an exact conditional density solver. `sensor_std=0` matches the released default clean measurement setting. Setting `sensor_std>0` adds independent Gaussian noise to the *predicted* pressure at each guided step, as an explicit Monte Carlo reading of (2.10), not the released script's optional corruption of the measured input. To use actual noisy observations without drawing additional noise, keep `sensor_std=0`. Masks operate at input resolution; spatial downsampling operators, shear stress, and training/evaluation datasets are outside this module.[1][2]

## Network implementation and use

Four scales with Appendix A widths `[128,256,512,512]` (prior) and `[64,128,128,128]` (pressure), scale factors of two, residual convolutional blocks, GroupNorm/SiLU, and nearest-neighbor upsampling followed by convolution. Two residual blocks per encoder level plus three per decoder level consume all saved feature maps as in the author implementation. Both U-Nets have bottleneck attention, the prior also has encoder/decoder attention at its deepest scale (40×25 for 320×200). The prior has sinusoidal time and FiLM; no height embedding. Reimplemented in PyTorch with scaled dot-product attention and parameter names not intended to load upstream weights. Input spatial dimensions must be multiples of eight, and smaller `width` values are supported for synthetic tests (fewer channels/attention heads and altered GroupNorm grouping at small widths).[1][2]

```python
from reproduction.parikh_conditional_flow_matching.model import (
    PressureOperator, SWAG, VelocityPrior, flow_matching_loss,
    pressure_training_loss, sample_velocity,
)

prior, forward = VelocityPrior().to(device), PressureOperator().to(device)
swag = SWAG(forward)  # shares the live pressure network
# Use independently optimized models:
# flow_matching_loss(prior, velocity_full).backward()
# pressure_training_loss(forward, velocity_patch, pressure_patch).backward()
# Call swag.collect() after selected optimizer checkpoints, then save its state_dict().
# With at least two collected checkpoints:
prior.eval()
swag.eval()
velocity_sample = sample_velocity(prior, pressure=y, mask=observed, operator=swag)
```

Synthetic CPU verification from the project root:

```sh
OMP_NUM_THREADS=1 python -m unittest -v reproduction.parikh_conditional_flow_matching.test_model
```

Use the JFM version for the equation numbering and defaults above. An earlier preprint is also available.[3]

## Sources

[1] https://doi.org/10.1017/jfm.2026.11193 — Parikh, Fan & Wang, JFM 1029 A32
[2] https://github.com/jx-wang-s-group/FM-SWAG-FlowReconstruct
[3] https://arxiv.org/abs/2504.14485
