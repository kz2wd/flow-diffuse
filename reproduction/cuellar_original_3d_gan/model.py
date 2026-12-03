"""Cuéllar 3D-GAN for channels-first wall planes and velocity volumes.

See MODEL.md for the paper/author-code mapping and local grid adaptations.
"""
from dataclasses import dataclass
from math import isfinite, prod

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class _Architecture:
    native_y: int
    first_lift: int
    upsample_after: tuple[int, ...]
    wide_head: bool = False
    full_discriminator: bool = False


_ARCHITECTURES = {
    'A': _Architecture(64, 2, (6, 12, 18, 24, 30), True, True),
    'B': _Architecture(48, 3, (5, 10, 15, 20), False, True),
    'C': _Architecture(32, 1, (6, 12, 18, 24, 30)),
    'D': _Architecture(32, 2, (7, 14, 21, 28)),
}
_ARCHITECTURES['limited'] = _ARCHITECTURES['A']


def _resolve_architecture(architecture: str | None, target_y: int | None):
    if architecture is None:
        architecture = {32: 'C', 48: 'B'}.get(target_y, 'A')
    if architecture not in _ARCHITECTURES:
        raise ValueError(f'architecture must be one of {tuple(_ARCHITECTURES)}')
    spec = _ARCHITECTURES[architecture]
    target_y = spec.native_y if target_y is None else target_y
    if target_y != spec.native_y and not (target_y == 65 and spec.native_y == 64):
        raise ValueError(f'{architecture} has native Y={spec.native_y}, not Y={target_y}')
    return architecture, spec, target_y


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _conv(in_channels, out_channels, kernel_size, *, stride=1, padding=0):
    layer = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class ResidualBlock(nn.Module):
    """C3 → channel-shared-in-space PReLU → C3 with an identity shortcut."""

    def __init__(self, width: int):
        super().__init__()
        self.conv1 = _conv(width, width, 3, padding=1)
        self.prelu = nn.PReLU(width, init=0.0)
        self.conv2 = _conv(width, width, 3, padding=1)

    def forward(self, volume: Tensor) -> Tensor:
        return volume + self.conv2(self.prelu(self.conv1(volume)))


class UpsamplingBlock(nn.Sequential):
    """Wall-normal nearest replication followed by learned C3 and PReLU."""

    def __init__(self, width: int, factor: int = 2):
        super().__init__(nn.Upsample(scale_factor=(1, factor, 1), mode='nearest'),
                         _conv(width, width, 3, padding=1), nn.PReLU(width, init=0.0))


class Generator(nn.Module):
    """Map ``[B,Cin,X,1,Z]`` to ``[B,Cout,X,Y,Z]`` (pressure-only by default).

    X and Z are dynamic. For ``architecture='limited'``, use integer
    ``xz_scale`` with either coarse inputs or ``pool_wall=True`` for dense
    inputs to be average-pooled before the stem and restored after it.
    """

    def __init__(self, target_y: int | None = None, *, architecture: str | None = None,
                 in_channels: int = 1, out_channels: int = 3, width: int = 64,
                 xz_scale: int | tuple[int, int] = 1, pool_wall: bool = False):
        super().__init__()
        self.architecture, spec, self.target_y = _resolve_architecture(architecture, target_y)
        if not all(_positive_int(v) for v in (in_channels, out_channels, width)):
            raise ValueError('in_channels, out_channels and width must be positive integers')
        xz = (xz_scale, xz_scale) if isinstance(xz_scale, int) else xz_scale
        if not isinstance(xz, tuple) or len(xz) != 2 or not all(_positive_int(v) for v in xz):
            raise ValueError('xz_scale must be a positive integer or (X, Z) pair')
        if (xz != (1, 1) or pool_wall) and self.architecture != 'limited':
            raise ValueError('xz_scale and pool_wall are only for the limited architecture')
        xz_factor = (xz[0], 1, xz[1])
        self.xz_scale = xz
        self.pool_wall = pool_wall
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.width = width
        self.native_y = spec.native_y
        self.upsample_after = spec.upsample_after
        self.wall_pool = nn.AvgPool3d(xz_factor) if pool_wall else nn.Identity()
        self.stem = _conv(in_channels, width, 9, padding=4)
        self.wall_upsample = (nn.Upsample(scale_factor=xz_factor, mode='nearest')
                              if xz != (1, 1) else nn.Identity())
        self.stem_activation = nn.PReLU(width, init=0.0)
        self.first_lift = (UpsamplingBlock(width, spec.first_lift)
                           if spec.first_lift != 1 else nn.Identity())
        self.residuals = nn.ModuleList(ResidualBlock(width) for _ in range(32))
        self.lifts = nn.ModuleDict({str(i): UpsamplingBlock(width) for i in self.upsample_after})
        self.skip_upsample = nn.Upsample(scale_factor=(1, 2**len(self.lifts), 1), mode='nearest')
        self.trunk_end = _conv(width, width, 3, padding=1)
        self.pre_head = _conv(width, 4 * width, 3, padding=1) if spec.wide_head else nn.Identity()
        self.head = _conv(4 * width if spec.wide_head else width, out_channels, 9, padding=4)

    def forward(self, wall: Tensor) -> Tensor:
        if wall.ndim != 5 or wall.shape[1] != self.in_channels or wall.shape[3] != 1:
            raise ValueError(f'wall must have shape [B,{self.in_channels},X,1,Z]')
        if self.pool_wall and (wall.shape[2] % self.xz_scale[0] or wall.shape[4] % self.xz_scale[1]):
            raise ValueError('dense wall X and Z must be divisible by xz_scale')
        stem = self.stem(self.wall_pool(wall))
        shortcut = self.first_lift(self.stem_activation(self.wall_upsample(stem)))
        volume = shortcut
        for i, block in enumerate(self.residuals):
            volume = block(volume)
            if i in self.upsample_after:
                volume = self.lifts[str(i)](volume)
        volume = self.pre_head(self.trunk_end(volume) + self.skip_upsample(shortcut))
        if self.target_y != self.native_y:
            # Extend only the upper y boundary of C9 by one output location.
            volume = F.pad(volume, (0, 0, 0, 1, 0, 0))
        return self.head(volume)


class _DiscriminatorBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int,
                 shape: tuple[int, int, int]):
        super().__init__()
        self.output_shape = tuple((size + stride - 1) // stride for size in shape)
        # Keras SAME: odd padding goes at the high end, in contrast to fixed
        # symmetric padding which would shift the sampled centers.
        padding = [max(0, (out - 1) * stride + 3 - size)
                   for out, size in zip(self.output_shape, shape)]
        self.pad = tuple(side for p in reversed(padding) for side in (p // 2, p - p // 2))
        self.conv = _conv(in_channels, out_channels, 3, stride=stride,
                          padding=1 if stride == 1 else 0)
        self.activation = nn.LeakyReLU(0.2)
        self.needs_pad = stride != 1 and any(self.pad)

    def forward(self, volume: Tensor) -> Tensor:
        if self.needs_pad:
            volume = F.pad(volume, self.pad)
        return self.activation(self.conv(volume))


class Discriminator(nn.Module):
    """Unconditional volume classifier; ``forward`` returns [B,1] logits."""

    def __init__(self, target_shape: tuple[int, int, int] | None = None, *,
                 architecture: str | None = None, in_channels: int = 3,
                 width: int = 64, dense_units: int = 1024):
        super().__init__()
        if target_shape is not None:
            target_shape = tuple(target_shape)
            if len(target_shape) != 3 or not all(_positive_int(v) for v in target_shape):
                raise ValueError('target_shape must contain positive integer X, Y, Z sizes')
        self.architecture, spec, depth = _resolve_architecture(
            architecture, None if target_shape is None else target_shape[1],
        )
        if target_shape is None:
            target_shape = (64, depth, 64)
        if not all(_positive_int(v) for v in (in_channels, width, dense_units)):
            raise ValueError('in_channels, width and dense_units must be positive integers')
        self.target_shape = target_shape
        self.in_channels = in_channels
        layers = []
        shape = target_shape
        channels = in_channels
        stages = [(1, 1), (1, 4), (2, 1), (2, 2), (4, 1), (4, 2), (8, 1)]
        if spec.full_discriminator:
            stages.append((8, 2))
        for multiple, stride in stages:
            layer = _DiscriminatorBlock(channels, width * multiple, stride, shape)
            layers.append(layer)
            shape = layer.output_shape
            channels = width * multiple
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Linear(prod(shape) * channels, dense_units),
                                        nn.LeakyReLU(0.2), nn.Linear(dense_units, 1))
        for layer in (self.classifier[0], self.classifier[-1]):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, velocity: Tensor) -> Tensor:
        if velocity.ndim != 5 or tuple(velocity.shape[1:]) != (self.in_channels, *self.target_shape):
            raise ValueError(f'velocity must have shape [B,{self.in_channels},'
                             f'{self.target_shape[0]},{self.target_shape[1]},{self.target_shape[2]}]')
        spatial = self.features(velocity)
        # Match the channels-last Keras Flatten ordering in the dense head.
        return self.classifier(spatial.permute(0, 2, 3, 4, 1).flatten(1))

    def predict_proba(self, velocity: Tensor) -> Tensor:
        """Return the published sigmoid output, rather than logits for BCE."""
        return self(velocity).sigmoid()


PAPER_ADV_WEIGHT = 1e-3


def _binary_loss(logits: Tensor, *, positive: bool, smoothing: float) -> Tensor:
    if not 0 <= smoothing <= 1:
        raise ValueError('label_smoothing must lie in [0, 1]')
    offset = smoothing * torch.rand_like(logits) if smoothing else torch.zeros_like(logits)
    return F.binary_cross_entropy_with_logits(logits, 1 - offset if positive else offset)


def generator_loss(prediction: Tensor, target: Tensor, fake_logits: Tensor | None = None,
                   *, adv_weight: float = PAPER_ADV_WEIGHT, label_smoothing: float = 0.2) -> Tensor:
    """Voxel/component mean MSE plus non-saturating BCE; ``adv_weight=0`` is MSE only."""
    if prediction.ndim != 5 or prediction.shape != target.shape:
        raise ValueError('prediction and target must have the same [B,C,X,Y,Z] shape')
    if not isfinite(adv_weight) or adv_weight < 0:
        raise ValueError('adv_weight must be finite and nonnegative')
    mse = F.mse_loss(prediction, target)
    if adv_weight == 0:
        return mse
    if fake_logits is None or fake_logits.shape != (prediction.shape[0], 1):
        raise ValueError('fake logits must have shape [B,1] for the adversarial generator loss')
    return mse + adv_weight * _binary_loss(fake_logits, positive=True, smoothing=label_smoothing)


def discriminator_loss(real_logits: Tensor, fake_logits: Tensor, *, label_smoothing: float = 0.2,
                       average_terms: bool = True) -> Tensor:
    """Real BCE + fake BCE, halved by default as in the authors' implementations."""
    if (real_logits.shape != fake_logits.shape or real_logits.ndim != 2
            or real_logits.shape[1] != 1):
        raise ValueError('real and fake logits must have matching shape [B,1]')
    real = _binary_loss(real_logits, positive=True, smoothing=label_smoothing)
    fake = _binary_loss(fake_logits, positive=False, smoothing=label_smoothing)
    return (real + fake) * (0.5 if average_terms else 1.0)
