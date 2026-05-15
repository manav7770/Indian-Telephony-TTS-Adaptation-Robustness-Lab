"""Signal-level metrics computed per audio clip."""
from __future__ import annotations

import librosa
import numpy as np


def rms(wav: np.ndarray) -> float:
    if wav.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))


def silence_ratio(wav: np.ndarray, frame: int = 320, thresh: float = 0.01) -> float:
    """Fraction of 20 ms frames whose RMS is below `thresh`."""
    if wav.size == 0:
        return 1.0
    n = len(wav) - (len(wav) % frame)
    if n <= 0:
        return 1.0
    frames = wav[:n].reshape(-1, frame).astype(np.float64)
    rms_per = np.sqrt((frames ** 2).mean(axis=1))
    return float((rms_per < thresh).mean())


def clipping_ratio(wav: np.ndarray, thresh: float = 0.98) -> float:
    if wav.size == 0:
        return 0.0
    return float((np.abs(wav) > thresh).mean())


def spectral_centroid_hz(wav: np.ndarray, sr: int) -> float:
    if wav.size < 256:
        return 0.0
    spec = np.abs(np.fft.rfft(wav * np.hanning(len(wav))))
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / sr)
    denom = float(spec.sum()) + 1e-9
    return float((freqs * spec).sum() / denom)


def all_metrics(wav: np.ndarray, sr: int, silence_thresh: float = 0.01) -> dict[str, float]:
    return {
        "duration_s": round(len(wav) / sr, 3),
        "rms": round(rms(wav), 5),
        "silence_ratio": round(silence_ratio(wav, thresh=silence_thresh), 4),
        "clipping_ratio": round(clipping_ratio(wav), 5),
        "spectral_centroid_hz": round(spectral_centroid_hz(wav, sr), 1),
    }


def _mean_log_mel(wav: np.ndarray, sr: int, n_mels: int = 80) -> np.ndarray:
    """Time-averaged log-mel spectrum — captures the speaker/channel envelope
    without requiring time alignment between waveforms of differing lengths."""
    if wav.size < 512:
        return np.zeros(n_mels, dtype=np.float64)
    S = librosa.feature.melspectrogram(
        y=wav.astype(np.float32), sr=sr, n_fft=1024, hop_length=256, n_mels=n_mels
    )
    log_S = np.log(S + 1e-6)
    return log_S.mean(axis=1).astype(np.float64)


def mean_log_spectral_distance(wav_a: np.ndarray, wav_b: np.ndarray, sr: int) -> float:
    """Mean log-spectral distance (dB) between two waveforms' time-averaged
    mel spectra. Lower = the two clips have more similar spectral envelopes.
    """
    a = _mean_log_mel(wav_a, sr)
    b = _mean_log_mel(wav_b, sr)
    diff = a - b
    # Convert from log-power to dB: dB = 10 * log10(power) = 10 * (loge(power)/ln(10))
    return float(np.sqrt(np.mean(diff ** 2)) * (10.0 / np.log(10.0)))


def cap_wer(value: float | None, ceiling: float = 1.0) -> float | None:
    """Cap a WER value at 1.0 (standard convention — values >1 only mean the
    hypothesis was longer than the reference and don't carry quality signal)."""
    if value is None:
        return None
    return float(min(value, ceiling))
