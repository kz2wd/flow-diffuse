"""DataNet architecture and factory for Channel-flow reconstruction."""
import torch.nn as nn
import torch.nn.functional as F


class CircularXZConv3d(nn.Conv3d):
    """Wrap wall-parallel coordinates while keeping zero padding in y."""

    def forward(self, x):
        x = F.pad(x, (1, 1, 0, 0, 1, 1), mode="circular")
        return F.conv3d(x, self.weight, self.bias, padding=(0, 1, 0))


class ConvBlock3D(nn.Module):
    def __init__(self, ch, conv=nn.Conv3d):
        super().__init__()
        self.block = nn.Sequential(
            conv(ch, ch, 3, padding="same"),
            nn.SiLU(),
            conv(ch, ch, 3, padding="same"),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.block(x)


class DataNet(nn.Module):
    def __init__(self, c: int = 64, n_blocks: int = 3, dy: int = 129, out_ch: int = 3,
                 in_ch: int = 1, padding_xz: str = "zeros"):
        super().__init__()
        self.dy = dy
        self.c = c
        if padding_xz not in {"zeros", "circular"}:
            raise ValueError(f"Unknown x/z padding: {padding_xz}")
        conv = CircularXZConv3d if padding_xz == "circular" else nn.Conv3d
        self.core = nn.Sequential(
            conv(in_ch, c, 3, padding="same"),
            *[ConvBlock3D(c, conv) for _ in range(n_blocks)],
            conv(c, out_ch, 3, padding="same"),
        )

    def forward(self, p):
        x = p.expand(-1, -1, -1, self.dy, -1)
        return self.core(x)


def make_model(arch: dict, device: str) -> DataNet:
    return DataNet(
        c=int(arch.get("c", 64)),
        n_blocks=int(arch.get("n_blocks", 3)),
        dy=int(arch.get("dy", 129)),
        out_ch=int(arch.get("out_ch", 3)),
        in_ch=int(arch.get("in_ch", 1)),
        padding_xz=arch.get("padding_xz", "zeros"),
    ).to(device)
