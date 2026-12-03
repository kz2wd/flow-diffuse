# Guastoni pressure-only FCN and FCN-POD

Both PyTorch models map one instantaneous wall-pressure plane `[B,1,X,Z]` to `[B,3,X,Z]` in `(u′,v′,w′)` order. Create and fit one model per target `y`; the paper uses both wall-shear components in addition to pressure.[1]

## Exact flow boxes

`CBR(c,k)` = stride-1 circular Conv2d (`c` filters, `k×k`, same shape) → batch normalization → ReLU. `MP(k,s)` = max pool (`k×k`, stride `s`).

- **FCN:** `Wall pressure [B,1,X,Z]` → `CBR(64,5)` → `CBR(128,3)` → `CBR(256,3)` → `CBR(256,3)` → `CBR(128,3)` → `3 parallel linear circular 3×3 heads (u′,v′,w′)` → `Channel concat [B,3,X,Z]`. The paper/author implementation gives the channel, kernel and head schedule; per-layer circular padding replaces the paper's input halo and output crop. This has the same evaluation receptive field (15×15) but not identical boundary statistics during BN training. The signed heads are linear rather than the author's configured thresholded ReLU. Any pressure normalization and optional FCN velocity RMS scaling/unscaling are caller-owned, with statistics computed only on training data.[1][2]
- **FCN-POD:** `Wall pressure [B,1,X,Z]` → `CBR(128,5) → MP(2,2)` → `CBR(256,3) → MP(2,2)` → `CBR(256,3) → MP(2,2)` → `CBR(512,3) → MP(2,2)` → `CBR(512,3) → circular pad(1) → MP(3,1)` → `Linear circular 3×3 coefficient head [B,R,X/16,Z/16]` → `Frozen shared POD basis synthesis per tile` → `Stitch nonoverlapping 16×16 tiles [B,3,X,Z]`. The POD widths are inferred: reinstating the two input shear channels matches both Appendix A parameter totals (4,733,248 at `R=64`; 5,028,224 at `R=128`). The exact stride/kernel placement of max pooling was not specified in the article; the chosen schedule makes five pools and the Table 3 tile grid. `X` and `Z` must both be divisible by 16. The inference path is equivariant to whole-tile periodic rolls, not general pixel rolls, and stitched tile seams need not be smooth.[1]
- **Training-only POD side path:** `Training velocity fluctuations [B,3,X,Z]` → `Tile 16×16, flatten jointly across u′,v′,w′` → `Accumulate UᵀU across snapshots and tiles in float64` → `Top R eigenvectors (descending energy)` → `Frozen shared basis Φ [R,768]`. To form coefficient targets: `Velocity tiles U → UΦᵀ → [B,R,X/16,Z/16]`; use coefficient MSE against the pressure predictor. Do not component-normalize or further center these precomputed fluctuations within the basis fit. The same frozen basis is used at test time; it is never fitted in `forward`.[1]

```python
from torch.nn.functional import mse_loss
from reproduction.guastoni_convolutional_networks.model import FCN, FCNPOD

fcn = FCN()
pod = FCNPOD(n_modes=64).fit_pod(train_velocity_batches)  # tensor or iterable of tensors
loss = mse_loss(pod.predict_coefficients(pressure_batch),
                pod.project_velocity(velocity_batch))
velocity_pred = pod.eval()(test_pressure)
```

Synthetic CPU tests from the repo root (no DNS required):

```sh
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -B -m unittest -v reproduction.guastoni_convolutional_networks.test_model
```

EPOD is not implemented here.

## Sources

[1] https://doi.org/10.1017/jfm.2021.812 — Guastoni et al. (2021), Convolutional-network models to predict wall-bounded turbulence from wall quantities
[2] https://github.com/KTH-FlowAI/FCN-turbulence-predictions-from-wall-quantities/tree/e0afc5b50e345de4d1c39aee5fdb958af65310fd — KTH-FlowAI FCN author implementation
