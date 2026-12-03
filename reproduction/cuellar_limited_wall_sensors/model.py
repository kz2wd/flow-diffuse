"""Shared Cuéllar 3D-GAN; pass ``architecture='limited'`` for sensor-grid lifting."""
from ..cuellar_original_3d_gan.model import (
    PAPER_ADV_WEIGHT,
    Discriminator,
    Generator,
    discriminator_loss,
    generator_loss,
)

__all__ = [
    'PAPER_ADV_WEIGHT', 'Discriminator', 'Generator', 'discriminator_loss', 'generator_loss',
]
