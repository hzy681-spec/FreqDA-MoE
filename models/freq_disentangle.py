"""Amplitude-Phase Decoupling (APD) for spectral appearance intervention."""

import math
import random
from collections import deque

import torch
import torch.nn as nn


def build_radial_lowpass_mask(h: int, w: int, radius_ratio: float = 0.1,
                              soft: bool = True, device='cpu') -> torch.Tensor:
    """Build a centered radial low-pass mask [H, W] in [0, 1]."""
    cy, cx = h // 2, w // 2
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device) - cy,
        torch.arange(w, device=device) - cx,
        indexing='ij',
    )
    rr = torch.sqrt(yy.float() ** 2 + xx.float() ** 2)
    r_max = math.sqrt(cy ** 2 + cx ** 2) + 1e-6
    r_cut = radius_ratio * r_max
    if soft:
        sharp = 0.1 * r_max + 1e-6
        mask = torch.sigmoid((r_cut - rr) / sharp)
    else:
        mask = (rr <= r_cut).float()
    return mask


class AmplitudeBank:
    """FIFO memory bank caching labeled-image Fourier amplitude spectra on CPU."""

    def __init__(self, max_size: int = 128):
        self.buf = deque(maxlen=max_size)

    @torch.no_grad()
    def push(self, amp: torch.Tensor):
        """Push a batch of amplitude spectra [B, 3, H, W] into the FIFO bank."""
        amp = amp.detach().float().cpu()
        for i in range(amp.shape[0]):
            self.buf.append(amp[i])

    @torch.no_grad()
    def sample(self, n: int, device) -> torch.Tensor:
        """Sample n reference amplitude spectra and move them to device."""
        idx = [random.randrange(len(self.buf)) for _ in range(n)]
        amp = torch.stack([self.buf[i] for i in idx], dim=0)
        return amp.to(device)

    def __len__(self):
        return len(self.buf)


class AmplitudePhaseDecouple(nn.Module):
    """Low-frequency Fourier amplitude interpolation with phase preservation."""

    def __init__(self, radius_ratio: float = 0.1, beta: float = 0.5,
                 soft_mask: bool = True, bank_size: int = 128):
        super().__init__()
        self.radius_ratio = radius_ratio
        self.beta = beta
        self.soft_mask = soft_mask
        self.bank = AmplitudeBank(bank_size)
        self._mask_cache = {}

    def decompose(self, x: torch.Tensor):
        """Centered 2D FFT decomposition into amplitude and phase spectra."""
        fft = torch.fft.fft2(x.float(), dim=(-2, -1))
        fft = torch.fft.fftshift(fft, dim=(-2, -1))
        return fft.abs(), fft.angle()

    def _get_mask(self, h: int, w: int, device) -> torch.Tensor:
        key = (h, w)
        if key not in self._mask_cache:
            self._mask_cache[key] = build_radial_lowpass_mask(
                h, w, self.radius_ratio, self.soft_mask, device
            )
        return self._mask_cache[key].to(device)

    @torch.no_grad()
    def update_bank(self, x_labeled: torch.Tensor):
        """Cache centered Fourier amplitudes of the current labeled batch."""
        amp, _ = self.decompose(x_labeled)
        self.bank.push(amp)

    def synthesize(self, x: torch.Tensor, amp_ref: torch.Tensor = None,
                   lam: torch.Tensor = None) -> torch.Tensor:
        """Synthesize an appearance-shifted view while preserving source phase."""
        b, _, h, w = x.shape
        fft = torch.fft.fft2(x.float(), dim=(-2, -1))
        fft = torch.fft.fftshift(fft, dim=(-2, -1))
        amp, pha = fft.abs(), fft.angle()

        if amp_ref is None:
            if len(self.bank) == 0:
                return x
            amp_ref = self.bank.sample(b, x.device)
        if amp_ref.shape[0] != b:
            sel = torch.randint(0, amp_ref.shape[0], (b,), device=amp_ref.device)
            amp_ref = amp_ref[sel]
        amp_ref = amp_ref.to(x.device).float()

        mask = self._get_mask(h, w, x.device)
        if lam is None:
            lam = torch.rand(b, 1, 1, 1, device=x.device) * self.beta
        amp_mix = amp + lam * mask * (amp_ref - amp)

        fft_mix = amp_mix * torch.exp(1j * pha)
        fft_mix = torch.fft.ifftshift(fft_mix, dim=(-2, -1))
        x_apd = torch.fft.ifft2(fft_mix, dim=(-2, -1)).real
        return x_apd.to(x.dtype)


if __name__ == '__main__':
    torch.manual_seed(0)
    apd = AmplitudePhaseDecouple(radius_ratio=0.1, beta=0.5)
    x_l = torch.randn(4, 3, 256, 256)
    x_u = torch.randn(4, 3, 256, 256)
    apd.update_bank(x_l)
    x_apd = apd.synthesize(x_u)
    _, pha_u = apd.decompose(x_u)
    _, pha_a = apd.decompose(x_apd)
    phase_diff = (torch.cos(pha_u) - torch.cos(pha_a)).abs().mean().item()
    print(f'x_u={tuple(x_u.shape)} x_apd={tuple(x_apd.shape)} bank={len(apd.bank)} phase_diff={phase_diff:.4e}')
