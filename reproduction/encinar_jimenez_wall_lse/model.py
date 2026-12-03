# Fit and apply a pressure-only, mode-wise linear wall estimator in PyTorch.
from math import isfinite
import torch
from torch import nn


class SpectralLSE(nn.Module):
    """Map [B,1,X,Z] wall pressure to [B,3,X,Y,Z] velocity.

    One complex transfer coefficient is fitted per component, depth and x–z
    mode. Fit only on the training split. The identifiable, nonzero spatial
    modes use the single-observable linear stochastic estimator; spatial DC
    receives the training mean profile, not a snapshot-wise pressure gauge.
    """

    def __init__(self, transfer, mean):
        super().__init__()
        if (transfer.ndim != 4 or transfer.shape[0] != 3 or not transfer.is_complex()
                or mean.shape != (3, 1, transfer.shape[2], 1)):
            raise ValueError('expected complex [3,X,Y,Z] transfer and [3,1,Y,1] mean')
        self.register_buffer('transfer', transfer.detach())
        self.register_buffer('mean', mean.detach())

    @classmethod
    @torch.no_grad()
    def fit(cls, batches, *, ridge=0.0):
        """Accumulate in float64, then store coefficients in the first batch's precision.

        `ridge` adds a nonnegative scalar to mean pressure-mode power in the
        unnormalized FFT convention. With ridge=0 missing modes predict zero
        fluctuation. Full Fourier layout keeps the axis convention explicit.
        """
        if not isfinite(ridge) or ridge < 0:
            raise ValueError('ridge must be finite and nonnegative')
        count = 0
        geometry = None
        for pressure, velocity in batches:
            if (pressure.ndim != 4 or pressure.shape[1] != 1 or velocity.ndim != 5
                    or velocity.shape != (pressure.shape[0], 3, pressure.shape[2], velocity.shape[3], pressure.shape[3])
                    or min(velocity.shape) == 0 or pressure.device != velocity.device
                    or pressure.dtype not in (torch.float32, torch.float64)
                    or velocity.dtype != pressure.dtype):
                raise ValueError('expected matched float [B,1,X,Z] and [B,3,X,Y,Z] tensors')
            signature = (velocity.shape[1:], pressure.dtype, pressure.device)
            if geometry is None:
                geometry = signature
                cross = torch.zeros_like(velocity[0], dtype=torch.complex128)
                power = torch.zeros_like(pressure[0,0], dtype=torch.float64)
                mean_sum = torch.zeros_like(velocity[0,:,0,:,0], dtype=torch.float64)
            elif geometry != signature:
                raise ValueError('training geometry, dtype and device must stay fixed')
            p = torch.fft.fft2(pressure[:,0].double(), dim=(-2,-1))
            u = torch.fft.fft2(velocity.double(), dim=(2,4))
            cross += (u * p.conj()[:,None,:,None,:]).sum(dim=0)
            power += p.abs().square().sum(dim=0)
            mean_sum += velocity.double().mean(dim=(2,4)).sum(dim=0)
            count += len(pressure)
        if not count:
            raise ValueError('fit requires at least one training example')
        power = (power/count+ridge)[None,:,None,:]
        safe = torch.where(power > 0, power, 1.)
        transfer = torch.where(power > 0, (cross/count)/safe, 0.)
        transfer[:,0,:,0] = 0.
        dtype = geometry[1]
        return cls(transfer.to(torch.complex64 if dtype==torch.float32 else torch.complex128),
                   (mean_sum/count)[:,None,:,None].to(dtype))

    def forward(self, pressure):
        if (pressure.ndim != 4 or pressure.shape[1] != 1
                or pressure.shape[2:] != (self.transfer.shape[1], self.transfer.shape[3])
                or pressure.dtype not in (torch.float32, torch.float64)):
            raise ValueError('expected real [B,1,X,Z] on the fitted Fourier grid')
        p = torch.fft.fft2(pressure[:,0],dim=(-2,-1))
        y = torch.fft.ifft2(p[:,None,:,None,:] * self.transfer, dim=(2,4)).real
        return y + self.mean
