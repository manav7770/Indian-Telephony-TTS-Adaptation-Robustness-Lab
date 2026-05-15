"""Audio helpers shared across stages."""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_wav(path: str | Path, sr: int = 16000) -> np.ndarray:
    """Load mono float32 waveform resampled to `sr`."""
    wav, in_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if in_sr != sr:
        wav = librosa.resample(wav, orig_sr=in_sr, target_sr=sr)
    return wav.astype(np.float32, copy=False)


def save_wav(path: str | Path, wav: np.ndarray, sr: int = 16000) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    # Soft-cap to [-1, 1] to avoid soundfile clipping warnings.
    peak = float(np.max(np.abs(wav))) if wav.size else 1.0
    if peak > 1.0:
        wav = wav / (peak + 1e-9)
    sf.write(str(path), wav, sr, subtype="PCM_16")


def trim_silence(wav: np.ndarray, top_db: float = 30.0) -> np.ndarray:
    if wav.size == 0:
        return wav
    trimmed, _ = librosa.effects.trim(wav, top_db=top_db)
    return trimmed.astype(np.float32, copy=False)


def normalize_peak(wav: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak < 1e-6:
        return wav
    return (wav * (target_peak / peak)).astype(np.float32, copy=False)


def duration_seconds(wav: np.ndarray, sr: int = 16000) -> float:
    return float(len(wav)) / float(sr)
