# Implement a pressure-only Cuellar-style 3D-GAN adaptation and its MSE control.
from math import isfinite

import torch
from torch import nn
from torch.nn import functional as F

class _XZPeriodicConv3d(nn.Conv3d):
    def forward(self, x):
        # Layout [B,C,X,Y,Z]: wrap Z and X, then zero-pad Y only.
        x = F.pad(x, (1, 1, 0, 0, 1, 1), mode='circular')
        return super().forward(F.pad(x, (0, 0, 1, 1, 0, 0)))


class _ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.path = nn.Sequential(_XZPeriodicConv3d(width, width, 3), nn.PReLU(width),
                                  _XZPeriodicConv3d(width, width, 3))

    def forward(self, x):
        return x + self.path(x)


class PressureGenerator(nn.Module):
    """One pressure field -> three velocity fields, with learned depth lifting."""

    def __init__(self, wall_distance, *, width=16, depth_modes=4, blocks=2):
        super().__init__()
        y = torch.as_tensor(wall_distance, dtype=torch.float32).detach().clone().cpu()
        if (y.ndim != 1 or y.numel() < 2 or not torch.isfinite(y).all() or
                y[0] < 0 or not (y[1:] > y[:-1]).all()):
            raise ValueError('wall_distance must be finite, nonnegative and strictly increasing')
        if min(width, depth_modes, blocks) < 1:
            raise ValueError('width, depth_modes and blocks must be positive')
        eta = (y - y[0]) / (y[-1] - y[0])
        self.register_buffer('wall_distance', y)
        self.register_buffer('eta', eta)
        self.encoder = nn.Sequential(nn.Conv2d(1, width, 3, padding=1, padding_mode='circular'),
                                     nn.PReLU(width), nn.Conv2d(width, width * depth_modes, 1))
        # Seed a depth-varying basis on the actual y grid; train the basis and the pressure-dependent weights.
        self.basis = nn.Parameter(torch.stack([torch.cos(torch.pi * k * eta) for k in range(depth_modes)]))
        self.width = width
        self.merge = _XZPeriodicConv3d(width + 1, width, 3)
        self.blocks = nn.Sequential(*(_ResidualBlock(width) for _ in range(blocks)))
        self.output = _XZPeriodicConv3d(width, 3, 3)

    def forward(self, pressure):
        if pressure.ndim != 5 or pressure.shape[1] != 1 or pressure.shape[3] != 1:
            raise ValueError('pressure must have shape [B,1,X,1,Z]')
        b, _, nx, _, nz = pressure.shape
        coeff = self.encoder(pressure.squeeze(3)).reshape(b, self.width, -1, nx, nz)
        volume = torch.einsum('bckxz,ky->bcxyz', coeff, self.basis)
        depth = self.eta.view(1, 1, 1, -1, 1).to(volume).expand(b, 1, nx, -1, nz)
        lifted = self.merge(torch.cat((volume, depth), dim=1))
        return self.output(self.blocks(lifted))


class VelocityDiscriminator(nn.Module):
    """Velocity-only real/fake classifier; returns a logit per volume."""

    def __init__(self, *, width=16):
        super().__init__()
        self.features = nn.Sequential(
            _XZPeriodicConv3d(3, width, 3, stride=2), nn.LeakyReLU(.2),
            _XZPeriodicConv3d(width, 2 * width, 3, stride=2), nn.LeakyReLU(.2),
        )
        self.head = nn.Linear(2 * width, 1)

    def forward(self, velocity):
        if velocity.ndim != 5 or velocity.shape[1] != 3:
            raise ValueError('velocity must have shape [B,3,X,Y,Z]')
        return self.head(self.features(velocity).mean(dim=(2, 3, 4))).squeeze(1)


def train_step(generator, g_optimizer, pressure, truth, *, discriminator=None,
               d_optimizer=None, adversarial_weight=0.0):
    """Update on one paired batch; caller controls train mode, scaling and sampling."""
    use_gan = adversarial_weight > 0
    if not isfinite(adversarial_weight) or adversarial_weight < 0:
        raise ValueError('adversarial_weight must be finite and nonnegative')
    if use_gan and (discriminator is None or d_optimizer is None):
        raise ValueError('adversarial training requires a discriminator and its optimizer')

    pred = generator(pressure)
    if pred.shape != truth.shape:
        raise ValueError(f'prediction {tuple(pred.shape)} does not match paired target {tuple(truth.shape)}')
    truth = truth.detach()  # Fixed supervision for both optimizers, even after differentiable preprocessing.
    mse = F.mse_loss(pred, truth)
    if not use_gan:
        g_optimizer.zero_grad(set_to_none=True)
        mse.backward()
        g_optimizer.step()
        return {'generator': mse.detach().item(), 'mse': mse.detach().item(),
                'adversarial': 0.0, 'discriminator': None}

    d_optimizer.zero_grad(set_to_none=True)
    real_logits = discriminator(truth)
    fake_logits = discriminator(pred.detach())
    # BCE-with-logits written as stable softplus terms, balanced across real and fake batches.
    d_loss = F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()
    d_loss.backward()
    d_optimizer.step()
    d_optimizer.zero_grad(set_to_none=True)

    params = tuple(discriminator.parameters())
    original_flags = tuple(p.requires_grad for p in params)
    try:
        for p in params:
            p.requires_grad_(False)
        # Preserve the derivative through D's input, without updating D on G's step.
        g_optimizer.zero_grad(set_to_none=True)
        adv = F.softplus(-discriminator(pred)).mean()
        g_loss = mse + adversarial_weight * adv
        g_loss.backward()
        g_optimizer.step()
    finally:
        for p, enabled in zip(params, original_flags):
            p.requires_grad_(enabled)
    return {'generator': g_loss.detach().item(), 'mse': mse.detach().item(),
            'adversarial': adv.detach().item(), 'discriminator': d_loss.detach().item()}
