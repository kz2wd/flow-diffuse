"""Pressure-only Guastoni models; one instance per target wall-normal plane."""

import torch
from torch import nn


def _check_pressure(pressure):
    if pressure.ndim != 4 or pressure.shape[1] != 1 or not all(pressure.shape):
        raise ValueError('pressure must have nonempty shape [B, 1, X, Z]')


def _conv_block(in_channels, out_channels, kernel):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2,
                  padding_mode='circular'),
        nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01),
        nn.ReLU(),
    )


class FCN(nn.Module):
    """Periodic fully convolutional map from wall pressure to signed (u, v, w)."""

    def __init__(self):
        super().__init__()
        widths = (1, 64, 128, 256, 256, 128)
        self.trunk = nn.Sequential(*(
            _conv_block(src, dst, kernel)
            for src, dst, kernel in zip(widths, widths[1:], (5, 3, 3, 3, 3))
        ))
        self.heads = nn.ModuleList(nn.Conv2d(128, 1, 3, padding=1, padding_mode='circular')
                                   for _ in range(3))

    def forward(self, pressure):
        _check_pressure(pressure)
        # Circular Conv2d cannot pad by more than one wrap; tile only tiny axes.
        nx, nz = pressure.shape[-2:]
        if min(nx, nz) == 1:
            pressure = pressure.repeat(1, 1, 2 if nx == 1 else 1, 2 if nz == 1 else 1)
        features = self.trunk(pressure)
        return torch.cat([head(features) for head in self.heads], dim=1)[..., :nx, :nz]


def _tile_grid(field, patch_size):
    x, z = field.shape[-2:]
    if x % patch_size or z % patch_size:
        raise ValueError(f'X and Z must be divisible by patch_size={patch_size}')
    return x // patch_size, z // patch_size


class PatchPOD(nn.Module):
    """One joint, energy-ordered velocity basis shared by all nonoverlapping tiles."""

    def __init__(self, patch_size, n_modes):
        super().__init__()
        if not isinstance(patch_size, int) or patch_size < 1:
            raise ValueError('patch_size must be a positive integer')
        self.patch_size = patch_size
        self.n_modes = n_modes
        width = 3 * patch_size**2
        if not isinstance(n_modes, int) or not 1 <= n_modes <= width:
            raise ValueError(f'n_modes must be an integer between 1 and {width}')
        self.register_buffer('modes', torch.zeros(n_modes, width))
        self.register_buffer('_fitted', torch.tensor(False))

    def _patch_rows(self, velocity):
        if (velocity.ndim != 4 or velocity.shape[1] != 3 or not all(velocity.shape)
                or not velocity.is_floating_point()):
            raise ValueError('velocity must be floating point with nonempty shape [B, 3, X, Z]')
        gx, gz = _tile_grid(velocity, self.patch_size)
        p = self.patch_size
        return velocity.reshape(-1, 3, gx, p, gz, p).permute(0, 2, 4, 1, 3, 5).reshape(
            velocity.shape[0], gx, gz, 3 * p**2)

    @torch.no_grad()
    def fit_pod(self, train_velocity):
        """Fit from training velocity fluctuations only (no extra centering or scaling).

        Pass already-computed fluctuations at one y plane as a tensor or an iterable
        of batch tensors. Do not pass validation/test snapshots. The frozen buffers
        move with the module and are checkpointed.
        """
        width = self.modes.shape[1]
        batches = train_velocity.split(16) if torch.is_tensor(train_velocity) else train_velocity
        gram = None
        # Accumulate on the first training batch's device without retaining snapshots.
        for batch in batches:
            rows = self._patch_rows(batch).reshape(-1, width).to(torch.float64)
            if gram is None:
                gram = rows.new_zeros((width, width))
            gram.addmm_(rows.T, rows)
        if gram is None:
            raise ValueError('fit_pod requires at least one training batch')
        if not torch.isfinite(gram).all():
            raise ValueError('training velocity produces a nonfinite POD Gram matrix')
        _, columns = torch.linalg.eigh(gram)
        self.modes.copy_(columns[:, -self.n_modes:].flip(1).T)
        self._fitted.fill_(True)
        return self

    def _require_fit(self):
        if not self._fitted:
            raise RuntimeError('call fit_pod on training velocity before projection or decoding')

    def project_velocity(self, velocity):
        """Project [B, 3, X, Z] onto the frozen basis: [B, n_modes, X/p, Z/p]."""
        self._require_fit()
        return (self._patch_rows(velocity) @ self.modes.T).permute(0, 3, 1, 2).contiguous()

    def decode_coefficients(self, coefficients):
        """Decode [B, n_modes, gx, gz] and stitch the tiles into [B, 3, X, Z]."""
        self._require_fit()
        if coefficients.ndim != 4 or coefficients.shape[1] != self.n_modes or not all(coefficients.shape):
            raise ValueError(f'coefficients must have nonempty shape [B, {self.n_modes}, gx, gz]')
        b, _, gx, gz = coefficients.shape
        p = self.patch_size
        rows = coefficients.permute(0, 2, 3, 1) @ self.modes
        return rows.reshape(b, gx, gz, 3, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, 3, gx * p, gz * p)


class FCNPOD(nn.Module):
    """Predict a grid of signed POD coefficients and reconstruct one velocity plane."""

    def __init__(self, n_modes=64):
        super().__init__()
        self.pod = PatchPOD(patch_size=16, n_modes=n_modes)
        widths = (1, 128, 256, 256, 512, 512)
        layers = []
        for layer, (src, dst, kernel) in enumerate(zip(widths, widths[1:], (5, 3, 3, 3, 3))):
            layers.extend(_conv_block(src, dst, kernel))
            if layer < 4:
                layers.append(nn.MaxPool2d(2, stride=2))
            else:
                # The fifth pooling operation preserves the 16x-downsampled tile grid.
                layers.extend((nn.CircularPad2d(1), nn.MaxPool2d(3, stride=1)))
        self.trunk = nn.Sequential(*layers)
        self.coefficient_head = nn.Conv2d(512, n_modes, 3, padding=1, padding_mode='circular')

    def fit_pod(self, train_velocity):
        """Fit the shared frozen tile basis explicitly on training velocity only."""
        self.pod.fit_pod(train_velocity)
        return self

    def project_velocity(self, velocity):
        """Build coefficient-space targets using the fitted basis."""
        return self.pod.project_velocity(velocity)

    def predict_coefficients(self, pressure):
        """Return [B, n_modes, X/16, Z/16] from [B, 1, X, Z]."""
        _check_pressure(pressure)
        _tile_grid(pressure, self.pod.patch_size)
        return self.coefficient_head(self.trunk(pressure))

    def forward(self, pressure):
        self.pod._require_fit()
        return self.pod.decode_coefficients(self.predict_coefficients(pressure))
