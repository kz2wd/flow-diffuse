"""Single-plane, pressure-only flow matching. See MODEL.md for paper mapping."""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _plane(x: Tensor, channels: int) -> None:
    if x.ndim != 4 or x.shape[1] != channels or min(x.shape) < 1:
        raise ValueError(f"expected a nonempty [B,{channels},X,Z] tensor")
    if not x.is_floating_point():
        raise ValueError("plane tensors must be floating point")


def _same_layout(x: Tensor, other: Tensor) -> bool:
    return x.device == other.device and x.dtype == other.dtype


def _time(t: Tensor | float, x: Tensor) -> Tensor:
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
    if t.ndim == 0:
        return t.expand(x.shape[0])
    if t.shape != (x.shape[0],):
        raise ValueError("flow time must be a scalar or [B]")
    return t


def _randn(x: Tensor, generator: torch.Generator | None = None) -> Tensor:
    return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)


def flow_matching_path(x1: Tensor, x0: Tensor, t: Tensor | float, *,
                       sigma_min: float = 1e-3) -> tuple[Tensor, Tensor]:
    """Return x_t and the CFM training target, JFM (2.7a,b)."""
    _plane(x1, 3)
    if x0.shape != x1.shape or not _same_layout(x1, x0):
        raise ValueError("x0 must match the velocity plane's shape, device and dtype")
    if not 0 <= sigma_min <= 1:
        raise ValueError("sigma_min must be in [0,1]")
    t = _time(t, x1)[:, None, None, None]
    return t * x1 + ((1 - t) + sigma_min * t) * x0, x1 - (1 - sigma_min) * x0


def flow_matching_loss(prior: nn.Module, x1: Tensor, *, sigma_min: float = 1e-3,
                       t: Tensor | float | None = None, x0: Tensor | None = None,
                       generator: torch.Generator | None = None) -> Tensor:
    """Pressure-free CFM loss, JFM (2.5); optional fixed time/noise for tests."""
    _plane(x1, 3)
    if t is None:
        t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype, generator=generator)
    if x0 is None:
        x0 = _randn(x1, generator)
    t = _time(t, x1)
    xt, target = flow_matching_path(x1, x0, t, sigma_min=sigma_min)
    pred = prior(t, xt)
    if pred.shape != target.shape:
        raise ValueError("prior output must match its input shape")
    return F.mse_loss(pred, target)


def _norm(ch: int) -> nn.GroupNorm:
    groups = math.gcd(32, ch)
    # Reduced-width CPU variants still need two channels per group at a 1×1 bottleneck.
    return nn.GroupNorm(groups // 2 if groups == ch else groups, ch)


def _zero(layer: nn.Conv2d) -> nn.Conv2d:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class _Residual(nn.Module):
    def __init__(self, ci: int, co: int, emb: int):
        super().__init__()
        self.first = nn.Sequential(_norm(ci), nn.SiLU(), nn.Conv2d(ci, co, 3, padding=1))
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(emb, 2 * co)) if emb else None
        self.norm = _norm(co)
        self.last = _zero(nn.Conv2d(co, co, 3, padding=1))
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x: Tensor, emb: Tensor | None) -> Tensor:
        h = self.norm(self.first(x))
        if self.film is not None:
            scale, shift = self.film(emb)[:, :, None, None].chunk(2, dim=1)
            h = h * (1 + scale) + shift
        return self.skip(x) + self.last(F.silu(h))


class _Attention(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.norm = _norm(ch)
        self.head_width = math.gcd(ch, 64)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.out = _zero(nn.Conv2d(ch, ch, 1))

    def forward(self, x: Tensor) -> Tensor:
        b, ch, nx, nz = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, ch // self.head_width,
                                                 self.head_width, nx * nz).unbind(1)
        h = F.scaled_dot_product_attention(*(a.transpose(-1, -2).contiguous() for a in (q, k, v)))
        return x + self.out(h.transpose(-1, -2).reshape_as(x))


class _Block(nn.Module):
    def __init__(self, ci: int, co: int, emb: int, attention: bool):
        super().__init__()
        self.residual = _Residual(ci, co, emb)
        self.attention = _Attention(co) if attention else nn.Identity()

    def forward(self, x: Tensor, emb: Tensor | None) -> Tensor:
        return self.attention(self.residual(x, emb))


class _UNet(nn.Module):
    """Appendix A topology: four scales, residual skips and bottleneck attention."""

    def __init__(self, width: int, multiples: tuple[int, ...], out: int, conditioned: bool):
        super().__init__()
        if width < 2:
            raise ValueError("width must be at least two")
        emb = 4 * width if conditioned else 0
        self.width = width
        self.time_mlp = (nn.Sequential(nn.Linear(width, emb), nn.SiLU(), nn.Linear(emb, emb))
                         if conditioned else None)
        self.stem = nn.Conv2d(3, width, 3, padding=1)
        self.encoder = nn.ModuleList()
        self.down = nn.ModuleList()
        skips = [width]
        ch = width
        for level, mult in enumerate(multiples):
            co = width * mult
            blocks = nn.ModuleList()
            for _ in range(2):
                blocks.append(_Block(ch, co, emb, conditioned and level == len(multiples) - 1))
                ch = co
                skips.append(ch)
            self.encoder.append(blocks)
            if level < len(multiples) - 1:
                self.down.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
                skips.append(ch)
        self.middle1 = _Block(ch, ch, emb, True)
        self.middle2 = _Residual(ch, ch, emb)
        self.decoder = nn.ModuleList()
        self.up = nn.ModuleList()
        for level in reversed(range(len(multiples))):
            co = width * multiples[level]
            blocks = nn.ModuleList()
            for _ in range(3):
                blocks.append(_Block(ch + skips.pop(), co, emb, conditioned and level == len(multiples) - 1))
                ch = co
            self.decoder.append(blocks)
            if level:
                self.up.append(nn.Conv2d(ch, ch, 3, padding=1))
        self.out = nn.Sequential(_norm(ch), nn.SiLU(), _zero(nn.Conv2d(ch, out, 3, padding=1)))

    def _run(self, x: Tensor, t: Tensor | float | None = None) -> Tensor:
        _plane(x, 3)
        stride = 2 ** len(self.down)
        if any(n % stride for n in x.shape[-2:]):
            raise ValueError(f"X and Z must be divisible by {stride}")
        emb = None
        if self.time_mlp is not None:
            t = _time(t, x)
            half = self.width // 2
            freqs = torch.exp((-math.log(10000) / half) * torch.arange(half, device=x.device))
            phase = t[:, None] * freqs[None]
            pos = torch.cat((phase.cos(), phase.sin()), dim=1)
            emb = self.time_mlp(F.pad(pos, (0, self.width % 2)).to(x.dtype))
        h = self.stem(x)
        skips = [h]
        for i, blocks in enumerate(self.encoder):
            for block in blocks:
                h = block(h, emb)
                skips.append(h)
            if i < len(self.down):
                h = self.down[i](h)
                skips.append(h)
        h = self.middle2(self.middle1(h, emb), emb)
        for i, blocks in enumerate(self.decoder):
            for block in blocks:
                h = block(torch.cat((h, skips.pop()), dim=1), emb)
            if i < len(self.up):
                h = self.up[i](F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.out(h)


class VelocityPrior(_UNet):
    """Transport velocity ν(t,x) on one fixed wall-normal plane."""

    def __init__(self, width: int = 128):
        super().__init__(width, (1, 2, 4, 4), 3, True)

    def forward(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self._run(x, t)


class PressureOperator(_UNet):
    """Predict a single pressure channel from three velocity channels."""

    def __init__(self, width: int = 64):
        super().__init__(width, (1, 2, 2, 2), 1, False)

    def forward(self, x: Tensor) -> Tensor:
        return self._run(x)


def _paired_pressure(pressure: Tensor, x: Tensor) -> None:
    _plane(pressure, 1)
    if pressure.shape != x[:, :1].shape or not _same_layout(pressure, x):
        raise ValueError("pressure must match the velocity batch, grid, device and dtype")


def pressure_training_loss(operator: nn.Module, velocity: Tensor, pressure: Tensor) -> Tensor:
    """Supervised pressure MSE on paired patches (32×32 in the paper)."""
    _plane(velocity, 3)
    _paired_pressure(pressure, velocity)
    pred = operator(velocity)
    _paired_pressure(pred, velocity)
    return F.mse_loss(pred, pressure)


class SWAG(nn.Module):
    """Checkpoint posterior of a pressure operator, JFM (2.12)–(2.15).

    Collect only post-burn-in snapshots. ``draw`` returns weights without mutating
    the operator; ``predict`` remains differentiable with respect to velocity.
    """

    def __init__(self, operator: nn.Module, max_rank: int = 5, *, variance_floor: float = 0.):
        super().__init__()
        if not isinstance(max_rank, int) or max_rank < 2:
            raise ValueError("max_rank must be an integer >= 2")
        if not math.isfinite(variance_floor) or variance_floor < 0:
            raise ValueError("variance_floor must be finite and nonnegative")
        self.operator = operator
        self.max_rank = max_rank
        params = tuple(operator.named_parameters())
        if not params or any(not _same_layout(p, params[0][1]) for _, p in params):
            raise ValueError("operator needs parameters with a common device and dtype")
        self._spec = [(name, p.shape, p.numel()) for name, p in params]
        template = params[0][1]
        n = sum(size for _, _, size in self._spec)
        self.register_buffer("mean", template.new_zeros(n))
        self.register_buffer("mean_square", template.new_zeros(n))
        self.register_buffer("recent", template.new_zeros(max_rank, n))
        self.register_buffer("count", torch.zeros((), dtype=torch.long, device=template.device))
        self.register_buffer("variance_floor", template.new_tensor(variance_floor))

    @torch.no_grad()
    def collect(self, checkpoint: Mapping[str, Tensor] | None = None) -> None:
        """Update moments from the live operator or a matching operator state dict."""
        if checkpoint is None:
            checkpoint = dict(self.operator.named_parameters())
        values = []
        for name, shape, _ in self._spec:
            if name not in checkpoint or checkpoint[name].shape != shape:
                raise ValueError(f"missing or incompatible checkpoint parameter: {name}")
            values.append(checkpoint[name].reshape(-1).to(self.mean))
        flat = torch.cat(values)
        n = int(self.count)
        self.mean.lerp_(flat, 1 / (n + 1))
        self.mean_square.lerp_(flat.square(), 1 / (n + 1))
        self.recent[n % self.max_rank].copy_(flat)
        self.count.add_(1)

    @torch.no_grad()
    def draw(self, *, generator: torch.Generator | None = None) -> dict[str, Tensor]:
        """Draw Eq. (2.14), using the currently available rank (at least two)."""
        n = int(self.count)
        k = min(n, self.max_rank)
        if k < 2:
            raise RuntimeError("SWAG requires at least two collected checkpoints")
        variance = (self.mean_square - self.mean.square()).clamp_min(self.variance_floor)
        z1, z2 = _randn(self.mean, generator), _randn(self.mean[:1].expand(k), generator)
        # Ring buffer in chronological order, centered on the final SWA mean.
        start = (n - k) % self.max_rank
        first = min(k, self.max_rank - start)
        low = self.recent[start:start + first].T @ z2[:first]
        if first < k:
            low = low + self.recent[:k - first].T @ z2[first:]
        low = low - self.mean * z2.sum()
        flat = self.mean + variance.sqrt() * z1 / math.sqrt(2) + low / math.sqrt(2 * (k - 1))
        parts = flat.split([size for _, _, size in self._spec])
        return {name: part.view(shape) for (name, shape, _), part in zip(self._spec, parts)}

    def predict(self, velocity: Tensor, weights: Mapping[str, Tensor]) -> Tensor:
        """Evaluate one draw at a velocity plane without changing model weights."""
        _plane(velocity, 3)
        pressure = torch.func.functional_call(self.operator, dict(weights), (velocity,))
        _paired_pressure(pressure, velocity)
        return pressure

    def predictive_moments(self, velocity: Tensor, *, draws: int = 10,
                           generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
        """Monte Carlo pressure mean and population standard deviation (2.15)."""
        if not isinstance(draws, int) or draws < 1:
            raise ValueError("draws must be a positive integer")
        samples = torch.stack([self.predict(velocity, self.draw(generator=generator)) for _ in range(draws)])
        std, mean = torch.std_mean(samples, dim=0, unbiased=False)
        return mean, std


def _integrate(prior, state, steps, predict, pressure, mask, strength, sensor_std, generator):
    dt = 1 / steps
    if predict is not None:
        n_obs = mask.flatten(1).sum(1).clamp_min(1)
    for i in range(steps):
        t = i * dt
        time = _time(t, state)
        if predict is None:
            velocity = prior(time, state)
        else:
            with torch.enable_grad():
                x = state.detach().requires_grad_(True)
                velocity = prior(time, x)
                endpoint = x + (1 - t) * velocity
                y_hat = predict(endpoint)
                _paired_pressure(y_hat, x)
                if sensor_std:
                    y_hat = y_hat + sensor_std * _randn(y_hat, generator)
                residual = torch.where(mask, y_hat - pressure, 0.)
                loss = (residual.square().flatten(1).sum(1) / n_obs).sum()
                grad = torch.autograd.grad(loss, x, allow_unused=True)[0] if loss.requires_grad else None
            if grad is not None:
                g_norm = torch.linalg.vector_norm(grad, dim=(1, 2, 3), keepdim=True)
                v_norm = torch.linalg.vector_norm(velocity, dim=(1, 2, 3), keepdim=True)
                velocity = velocity - strength * v_norm * (grad / g_norm.masked_fill(g_norm == 0, 1.))
        if velocity.shape != state.shape:
            raise ValueError("prior output must match its input shape")
        state = state + dt * velocity
    return state


@torch.inference_mode(False)
@torch.no_grad()
def sample_velocity(prior: nn.Module, *, shape: tuple[int, int, int, int] | None = None,
                    initial: Tensor | None = None, pressure: Tensor | None = None,
                    mask: Tensor | None = None, operator: nn.Module | None = None,
                    steps: int = 250, guidance_strength: float = 1., sensor_std: float = 0.,
                    generator: torch.Generator | None = None) -> Tensor:
    """Draw velocity with one JFM (2.8)–(2.11) predictor/corrector per Euler step.

    Use eval-mode models. Supply a shape or pressure to start from standard
    Gaussian noise, or pass an explicit initial plane. A boolean mask selects
    measured pressure cells (missing values may be NaN). A SWAG operator draws
    one pressure network per observed trajectory, fixed across all its steps.
    A plain pressure network is supported for deterministic ablations.
    """
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not math.isfinite(guidance_strength) or guidance_strength < 0:
        raise ValueError("guidance_strength must be finite and nonnegative")
    if not math.isfinite(sensor_std) or sensor_std < 0:
        raise ValueError("sensor_std must be finite and nonnegative")
    if mask is not None and pressure is None:
        raise ValueError("a mask requires a pressure plane")
    if pressure is not None:
        _plane(pressure, 1)
    if initial is None:
        if shape is None:
            if pressure is None:
                raise ValueError("provide shape, initial velocity or observed pressure")
            shape = (pressure.shape[0], 3, *pressure.shape[2:])
        if len(shape) != 4 or shape[1] != 3 or min(shape) < 1:
            raise ValueError("shape must describe a nonempty [B,3,X,Z] plane")
        template = next(prior.parameters(), pressure)
        options = {} if template is None else dict(dtype=template.dtype, device=template.device)
        state = torch.randn(shape, generator=generator, **options)
    else:
        _plane(initial, 3)
        if shape is not None and tuple(shape) != tuple(initial.shape):
            raise ValueError("shape must match the provided initial plane")
        state = initial.detach().clone()
    if pressure is not None:
        _paired_pressure(pressure, state)
        if mask is None:
            mask = torch.ones_like(pressure, dtype=torch.bool)
        elif mask.dtype != torch.bool or mask.device != pressure.device:
            raise ValueError("mask must be boolean and on the pressure device")
        else:
            try:
                mask = torch.broadcast_to(mask, pressure.shape).clone()
            except RuntimeError as exc:
                raise ValueError("mask must broadcast to [B,1,X,Z]") from exc
        pressure = torch.where(mask, pressure, 0.)
        if not pressure.isfinite().all():
            raise ValueError("observed pressure must be finite")
    if pressure is None or not guidance_strength or not mask.any():
        return _integrate(prior, state, steps, None, None, None, 0., 0., generator)
    if operator is None:
        raise ValueError("observed pressure requires a forward operator")
    if not isinstance(operator, SWAG):
        return _integrate(prior, state, steps, operator, pressure, mask,
                          guidance_strength, sensor_std, generator)
    samples = []
    observed = mask.flatten(1).any(1).tolist()
    for i, has_obs in enumerate(observed):
        sl = slice(i, i + 1)
        if has_obs:
            weights = operator.draw(generator=generator)

            def predict(x):
                return operator.predict(x, weights)

            sample = _integrate(prior, state[sl], steps, predict, pressure[sl], mask[sl],
                                guidance_strength, sensor_std, generator)
        else:
            sample = _integrate(prior, state[sl], steps, None, None, None, 0., 0., generator)
        samples.append(sample)
    return torch.cat(samples)
