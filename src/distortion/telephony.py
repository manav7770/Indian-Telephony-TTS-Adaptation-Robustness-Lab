"""Telephony channel simulation — composable degradation chain applied to
clean TTS outputs to mimic the conditions a call-center voice has to survive.

Order (toggle-able from config.yaml):
  1. 16k -> 8k -> 16k resample round-trip   (narrowband)
  2. μ-law (G.711) round-trip via audioop    (PCMU codec)
  3. 300–3400 Hz Butterworth bandpass        (handset band)
  4. Additive pink noise at target SNR        (line / room noise)
  5. Soft-clip near unity                    (gain stage saturation)
  6. Light schroeder reverb                   (optional, off by default)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.signal as sps

from src.utils.audio import load_wav, normalize_peak, save_wav
from src.utils.io import ensure_dir, load_config, project_path

try:
    import audioop  # available in Python <=3.12
except ImportError:  # Python 3.13+
    import audioop_lts as audioop  # type: ignore


def resample_via_8k(wav: np.ndarray, sr: int) -> np.ndarray:
    """Down-resample to 8 kHz and back to `sr` — kills everything above 4 kHz."""
    down = sps.resample_poly(wav, up=1, down=sr // 8000)
    up = sps.resample_poly(down, up=sr // 8000, down=1)
    return up[: len(wav)].astype(np.float32)


def mu_law_roundtrip(wav: np.ndarray, sr: int) -> np.ndarray:
    """G.711 μ-law encode/decode at 8 kHz, then back to `sr`."""
    down = sps.resample_poly(wav, up=1, down=sr // 8000)
    pcm = np.clip(down * 32767.0, -32768, 32767).astype(np.int16).tobytes()
    encoded = audioop.lin2ulaw(pcm, 2)
    decoded = audioop.ulaw2lin(encoded, 2)
    decoded_arr = np.frombuffer(decoded, dtype=np.int16).astype(np.float32) / 32767.0
    up = sps.resample_poly(decoded_arr, up=sr // 8000, down=1)
    return up[: len(wav)].astype(np.float32)


def bandpass(wav: np.ndarray, sr: int, low: float, high: float, order: int = 4) -> np.ndarray:
    nyq = sr / 2.0
    sos = sps.butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sps.sosfilt(sos, wav).astype(np.float32)


def add_pink_noise(wav: np.ndarray, sr: int, snr_db: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Generate pink noise via 1/f spectrum shaping of white noise.
    n = len(wav)
    white = rng.standard_normal(n).astype(np.float32)
    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    safe_freqs = np.where(freqs > 0, freqs, 1.0)
    weights = np.where(freqs > 0, 1.0 / np.sqrt(safe_freqs), 0.0).astype(np.float32)
    pink = np.fft.irfft(fft * weights, n=n).astype(np.float32)
    # Scale noise to target SNR.
    sig_power = float(np.mean(wav ** 2) + 1e-12)
    noise_power = float(np.mean(pink ** 2) + 1e-12)
    target_noise_power = sig_power / (10 ** (snr_db / 10))
    scale = np.sqrt(target_noise_power / noise_power)
    return (wav + scale * pink).astype(np.float32)


def soft_clip(wav: np.ndarray, threshold: float = 0.9) -> np.ndarray:
    return (np.tanh(wav / threshold) * threshold).astype(np.float32)


def light_reverb(wav: np.ndarray, sr: int, decay: float = 0.25) -> np.ndarray:
    """Cheap Schroeder-style reverb: a couple of comb filters in parallel."""
    delays_ms = [29, 37, 41, 53]
    out = wav.copy()
    for d in delays_ms:
        n = int(sr * d / 1000)
        if n <= 0 or n >= len(wav):
            continue
        shifted = np.zeros_like(wav)
        shifted[n:] = wav[:-n] * (decay / len(delays_ms))
        out = out + shifted
    return out.astype(np.float32)


def apply_chain(wav: np.ndarray, sr: int, cfg: dict, seed: int = 0) -> np.ndarray:
    x = wav.astype(np.float32, copy=True)
    if cfg.get("enable_resample_8k", False):
        x = resample_via_8k(x, sr)
    if cfg.get("enable_mu_law", False):
        x = mu_law_roundtrip(x, sr)
    if cfg.get("enable_bandpass", False):
        x = bandpass(x, sr, float(cfg["bandpass_low"]), float(cfg["bandpass_high"]))
    if cfg.get("enable_pink_noise", False):
        x = add_pink_noise(x, sr, float(cfg["noise_snr_db"]), seed=seed)
    if cfg.get("enable_soft_clip", False):
        x = soft_clip(x, float(cfg["clip_threshold"]))
    if cfg.get("enable_reverb", False):
        x = light_reverb(x, sr, float(cfg["reverb_decay"]))
    return normalize_peak(x, 0.95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", choices=["baseline", "adapted", "both"], default="both")
    args = ap.parse_args()

    cfg = load_config()
    sr = int(cfg["audio"]["sample_rate"])
    dcfg = cfg["distortion"]

    branches = ["baseline", "adapted"] if args.branch == "both" else [args.branch]
    for branch in branches:
        src_dir = project_path("outputs", "clean", branch)
        dst_dir = ensure_dir(project_path("outputs", "distorted", branch))
        wavs = sorted(src_dir.glob("*.wav"))
        if not wavs:
            print(f"  [{branch}] no clean wavs found in {src_dir}; skipping.")
            continue
        for i, wav_path in enumerate(wavs):
            wav = load_wav(wav_path, sr=sr)
            distorted = apply_chain(wav, sr, dcfg, seed=i)
            out_path = dst_dir / wav_path.name
            save_wav(out_path, distorted, sr)
            print(f"  [{branch}] {wav_path.stem}  -> {out_path.name}  ({len(distorted)/sr:.2f}s)")
        print(f"Wrote {len(wavs)} distorted clips -> {dst_dir}")


if __name__ == "__main__":
    main()
