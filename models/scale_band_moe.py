"""Scale-Band Mixture of Experts (SB-MoE) for radial DCT frequency routing."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DCT2d(nn.Module):
    """Orthonormal 2D DCT-II implemented via fixed matrix multiplication."""

    def __init__(self, size: int):
        super().__init__()
        self.register_buffer('D', self._dct_matrix(size))

    @staticmethod
    def _dct_matrix(size: int) -> torch.Tensor:
        mat = torch.zeros(size, size)
        for k in range(size):
            for n in range(size):
                if k == 0:
                    mat[k, n] = math.sqrt(1.0 / size)
                else:
                    mat[k, n] = math.sqrt(2.0 / size) * math.cos(
                        math.pi * (2 * n + 1) * k / (2 * size)
                    )
        return mat

    def forward(self, x):
        return torch.matmul(torch.matmul(self.D, x), self.D.t())

    def inverse(self, x):
        return torch.matmul(torch.matmul(self.D.t(), x), self.D)


def build_radial_band_masks(size: int, num_bands: int = 3, device='cpu') -> torch.Tensor:
    """Build complementary equal-area radial DCT band masks [num_bands, size, size]."""
    yy, xx = torch.meshgrid(
        torch.arange(size, device=device),
        torch.arange(size, device=device),
        indexing='ij',
    )
    rr = torch.sqrt(yy.float() ** 2 + xx.float() ** 2)
    r_max = math.sqrt(2) * (size - 1) + 1e-6
    rr_norm = rr / r_max
    edges = [(i / num_bands) ** 0.5 for i in range(num_bands + 1)]
    masks = []
    for band in range(num_bands):
        lo, hi = edges[band], edges[band + 1]
        if band == num_bands - 1:
            mask = (rr_norm >= lo) & (rr_norm <= hi + 1e-6)
        else:
            mask = (rr_norm >= lo) & (rr_norm < hi)
        masks.append(mask.float())
    return torch.stack(masks, dim=0)


class ScaleExpert(nn.Module):
    """Depthwise-separable convolutional expert for one radial DCT band."""

    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv2d(dim, dim, kernel_size, padding=pad, groups=dim)
        self.pw = nn.Conv2d(dim, dim, 1)
        self.norm = nn.GroupNorm(min(32, dim), dim)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.norm(self.pw(self.dw(x))))


class ScaleBandMoE(nn.Module):
    """Radial DCT frequency-band MoE with dense per-pixel routing."""

    def __init__(self, dim: int = 256, spatial_size: int = 32, num_bands: int = 3):
        super().__init__()
        self.dim = dim
        self.num_bands = num_bands
        self.size = spatial_size
        self.dct = DCT2d(spatial_size)
        self.register_buffer('band_masks', build_radial_band_masks(spatial_size, num_bands))

        # Receptive fields matched to low/mid/high frequency bands (7x7, 5x5, 3x3 for N=3).
        kernel_sizes = [max(3, 7 - 2 * band) for band in range(num_bands)]
        self.experts = nn.ModuleList([ScaleExpert(dim, k) for k in kernel_sizes])
        self.router = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 1),
            nn.GELU(),
            nn.Conv2d(dim // 2, num_bands, 1),
        )

    def _band_decompose(self, f):
        if f.shape[-1] != self.size or f.shape[-2] != self.size:
            if f.shape[-1] != f.shape[-2]:
                raise ValueError(
                    'ScaleBandMoE expects square feature maps, got {}'.format(tuple(f.shape[-2:]))
                )
            size = f.shape[-1]
            dct = DCT2d(size).to(f.device)
            masks = build_radial_band_masks(size, self.num_bands, f.device)
        else:
            dct = self.dct
            masks = self.band_masks

        freq = dct(f)
        return [dct.inverse(freq * masks[band]) for band in range(self.num_bands)]

    def forward(self, f, return_routing: bool = False):
        bands = self._band_decompose(f)
        routing = F.softmax(self.router(f), dim=1)

        out = f.new_zeros(f.shape)
        for band in range(self.num_bands):
            out = out + routing[:, band:band + 1] * self.experts[band](bands[band])
        fused = out + f
        if return_routing:
            return fused, routing
        return fused


def moe_balance_loss(routing: torch.Tensor) -> torch.Tensor:
    """KL(mean expert usage || uniform) to prevent expert collapse."""
    p = routing.mean(dim=(0, 2, 3))
    p = p / (p.sum() + 1e-8)
    n = p.shape[0]
    entropy = -(p * (p + 1e-8).log()).sum()
    return math.log(n) - entropy


if __name__ == '__main__':
    torch.manual_seed(0)
    moe = ScaleBandMoE(dim=256, spatial_size=32, num_bands=3)
    f = torch.randn(2, 256, 32, 32)
    fused, routing = moe(f, return_routing=True)
    mask_sum = moe.band_masks.sum(0)
    print(f'fused={tuple(fused.shape)} routing={tuple(routing.shape)} '
          f'mask_sum=[{float(mask_sum.min())}, {float(mask_sum.max())}] '
          f'balance_loss={float(moe_balance_loss(routing)):.6f}')
