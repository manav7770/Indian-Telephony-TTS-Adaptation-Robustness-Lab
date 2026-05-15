"""Multi-resolution STFT loss (HiFi-GAN-style).

Combines spectral-convergence and log-magnitude L1 loss at three FFT sizes,
so the post-filter is supervised on both fine and coarse spectral structure —
this is far more stable than waveform-domain L1 alone.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _STFTLoss(nn.Module):
    def __init__(self, n_fft: int, hop: int, win: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.register_buffer("window", torch.hann_window(win))

    def _mag(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T) — return (B, F, T') magnitudes.
        spec = torch.stft(
            x.float(),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=self.window.to(x.device),
            return_complex=True,
            center=True,
        )
        return spec.abs().clamp_min(1e-7)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m_hat = self._mag(y_hat.squeeze(1) if y_hat.dim() == 3 else y_hat)
        m_ref = self._mag(y.squeeze(1) if y.dim() == 3 else y)
        # Spectral convergence: ||M_hat - M_ref||_F / ||M_ref||_F
        sc = torch.norm(m_hat - m_ref, p="fro") / (torch.norm(m_ref, p="fro") + 1e-7)
        # Log-magnitude L1.
        log_mag = F.l1_loss(torch.log(m_hat), torch.log(m_ref))
        return sc, log_mag


class MultiResSTFTLoss(nn.Module):
    """Sum of STFT losses at multiple FFT resolutions."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (512, 1024, 2048),
        hop_sizes: tuple[int, ...] = (128, 256, 512),
        win_sizes: tuple[int, ...] = (512, 1024, 2048),
        l1_weight: float = 0.1,
    ):
        super().__init__()
        assert len(fft_sizes) == len(hop_sizes) == len(win_sizes)
        self.losses = nn.ModuleList([
            _STFTLoss(n, h, w) for n, h, w in zip(fft_sizes, hop_sizes, win_sizes)
        ])
        self.l1_weight = l1_weight

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        sc_total = 0.0
        log_total = 0.0
        for l in self.losses:
            sc, log = l(y_hat, y)
            sc_total = sc_total + sc
            log_total = log_total + log
        sc_total = sc_total / len(self.losses)
        log_total = log_total / len(self.losses)
        wav_l1 = F.l1_loss(y_hat, y)
        total = sc_total + log_total + self.l1_weight * wav_l1
        return {
            "loss": total,
            "spectral_convergence": sc_total.detach(),
            "log_mag_l1": log_total.detach(),
            "wav_l1": wav_l1.detach(),
        }
