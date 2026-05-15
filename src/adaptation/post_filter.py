"""Lightweight 1D U-Net post-filter applied to raw 16 kHz waveforms.

Design choices:
- Residual output (`y = x + f(x) * scale`) — identity-safe at init so an
  untrained checkpoint never produces silence or distortion.
- ~100K parameters — trains in seconds on CPU, runs as a no-op transform once
  saved, and is small enough that recruiters can reason about it end-to-end.
- Operates on (B, 1, T) tensors at the project sample rate; downsamples and
  upsamples internally via strided convolutions.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _Block(nn.Module):
    """Conv1d + GELU + Conv1d residual block at fixed temporal resolution."""

    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PostFilter(nn.Module):
    """Symmetric 1D U-Net for waveform-domain residual adaptation."""

    def __init__(self, channels: int = 32, num_blocks: int = 3, residual_scale: float = 1.0):
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks

        self.in_proj = nn.Conv1d(1, channels, 7, padding=3)

        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.mid = nn.ModuleList()

        for _ in range(num_blocks):
            self.down.append(
                nn.Sequential(_Block(channels), nn.Conv1d(channels, channels, 4, stride=2, padding=1))
            )
        for _ in range(num_blocks):
            self.mid.append(_Block(channels))
        for _ in range(num_blocks):
            self.up.append(
                nn.Sequential(
                    nn.ConvTranspose1d(channels, channels, 4, stride=2, padding=1),
                    _Block(channels),
                )
            )

        self.out_proj = nn.Conv1d(channels, 1, 7, padding=3)
        # Zero-initialize the final layer so the residual is exactly zero at init
        # — the model starts as identity.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.residual_scale = residual_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, T) float waveform at the project sample rate."""
        # Pad to a multiple of 2**num_blocks so strided convs round-trip cleanly.
        factor = 2 ** self.num_blocks
        T = x.shape[-1]
        pad = (factor - (T % factor)) % factor
        if pad > 0:
            x_pad = nn.functional.pad(x, (0, pad))
        else:
            x_pad = x

        h = self.in_proj(x_pad)
        for d in self.down:
            h = d(h)
        for m in self.mid:
            h = m(h)
        for u in self.up:
            h = u(h)
        residual = self.out_proj(h)
        out = x_pad + self.residual_scale * residual
        return out[..., :T]


def num_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
