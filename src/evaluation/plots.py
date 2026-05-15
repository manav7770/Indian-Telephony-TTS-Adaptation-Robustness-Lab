"""Waveform + mel-spectrogram comparison plots."""
from __future__ import annotations

from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _mel(wav: np.ndarray, sr: int) -> np.ndarray:
    S = librosa.feature.melspectrogram(
        y=wav, sr=sr, n_fft=1024, hop_length=256, n_mels=80, fmax=sr // 2
    )
    return librosa.power_to_db(S + 1e-12, ref=np.max)


def compare_grid(
    title: str,
    clips: dict[str, tuple[np.ndarray, int]],
    out_path: str | Path,
) -> None:
    """Write a 2-row x N-col PNG: row 0 waveforms, row 1 mel-spectrograms.

    clips: dict mapping label -> (waveform, sample_rate).
    """
    labels = list(clips.keys())
    n = len(labels)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 5.2), squeeze=False)
    for i, label in enumerate(labels):
        wav, sr = clips[label]
        t = np.arange(len(wav)) / sr
        ax_w = axes[0][i]
        ax_w.plot(t, wav, linewidth=0.5, color="#225599")
        ax_w.set_title(label, fontsize=10)
        ax_w.set_ylim(-1.05, 1.05)
        ax_w.set_xlabel("time (s)", fontsize=8)
        ax_w.tick_params(labelsize=7)

        ax_m = axes[1][i]
        S_db = _mel(wav, sr)
        img = librosa.display.specshow(
            S_db, sr=sr, hop_length=256, x_axis="time", y_axis="mel",
            ax=ax_m, fmax=sr // 2, cmap="magma",
        )
        ax_m.set_title("mel-spectrogram (dB)", fontsize=9)
        ax_m.tick_params(labelsize=7)
        fig.colorbar(img, ax=ax_m, format="%+2.0f dB", fraction=0.04)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
