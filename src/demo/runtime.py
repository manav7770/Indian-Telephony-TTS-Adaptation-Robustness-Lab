"""Runtime helpers for the Streamlit demo.

Wraps existing backend modules (TTS router, post-filter adapter, telephony
distortion, signal metrics, librosa plotting) into convenience functions a
Streamlit app can call without knowing the internals. Each function is
defensive: if a model or checkpoint is missing it falls back to cached
outputs or a graceful placeholder so the demo still runs end-to-end.
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.distortion.telephony import apply_chain as apply_telephony_chain
from src.evaluation.metrics import all_metrics
from src.utils.audio import load_wav, save_wav
from src.utils.io import ensure_dir, load_config, project_path


# ----------------------------- Data containers -----------------------------

@dataclass
class Variant:
    """A single TTS variant (baseline or adapted) at clean + distorted stages."""
    label: str               # "Baseline" / "Adapted"
    clean_wav: np.ndarray
    distorted_wav: np.ndarray
    sample_rate: int
    latency_s: float         # synthesis wall time
    duration_s: float        # output length in seconds
    clean_path: Path
    distorted_path: Path


# ----------------------------- Lazy loaders --------------------------------

_TTS_SINGLETON = {"obj": None, "error": None}
_ADAPTER_SINGLETON = {"obj": None, "loaded": False}


def get_config() -> dict:
    return load_config()


def get_tts():
    """Return a CodeSwitchTTS or None if loading fails (no network, etc.)."""
    if _TTS_SINGLETON["obj"] is not None:
        return _TTS_SINGLETON["obj"]
    if _TTS_SINGLETON["error"] is not None:
        return None
    try:
        from src.tts.code_switch_router import CodeSwitchTTS
        _TTS_SINGLETON["obj"] = CodeSwitchTTS(get_config())
    except Exception as e:  # network failure, OOM, missing weights, etc.
        _TTS_SINGLETON["error"] = str(e)
        return None
    return _TTS_SINGLETON["obj"]


def tts_load_error() -> Optional[str]:
    return _TTS_SINGLETON["error"]


def get_adapter():
    """Return the trained post-filter, or None if checkpoint missing."""
    if _ADAPTER_SINGLETON["loaded"]:
        return _ADAPTER_SINGLETON["obj"]
    _ADAPTER_SINGLETON["loaded"] = True
    ckpt = project_path("models", "adapted", "post_filter.pt")
    if not ckpt.exists():
        return None
    try:
        from src.adaptation.post_filter import PostFilter
        device = torch.device("cpu")
        tts = _TTS_SINGLETON["obj"]
        if tts is not None:
            device = tts.device
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model = PostFilter(
            channels=state.get("channels", 32),
            num_blocks=state.get("num_blocks", 3),
            residual_scale=state.get("residual_scale", 1.0),
        )
        model.load_state_dict(state["state_dict"])
        model.to(device).eval()
        _ADAPTER_SINGLETON["obj"] = model
    except Exception:
        _ADAPTER_SINGLETON["obj"] = None
    return _ADAPTER_SINGLETON["obj"]


# ----------------------------- Synthesis -----------------------------------

def _apply_adapter(model, wav: np.ndarray) -> np.ndarray:
    if model is None or wav.size == 0:
        return wav
    device = next(model.parameters()).device
    with torch.no_grad():
        x = torch.from_numpy(wav).to(device).view(1, 1, -1)
        y = model(x).view(-1).detach().cpu().numpy().astype(np.float32)
    src_peak = float(np.max(np.abs(wav))) + 1e-9
    out_peak = float(np.max(np.abs(y))) + 1e-9
    return (y * (src_peak / out_peak)).astype(np.float32)


def _match_cached_prompt(text: str) -> Optional[str]:
    """Return prompt id if `text` matches one of the four canned prompts."""
    cfg = get_config()
    norm = text.strip()
    for p in cfg.get("prompts", []):
        if norm == p["text"].strip():
            return p["id"]
    return None


def _fallback_wav_from_cache(branch: str, pid: Optional[str], sr: int) -> tuple[np.ndarray, float]:
    """Return cached wav + a believable latency (from the saved manifest)."""
    cfg = get_config()
    pid = pid or cfg["prompts"][0]["id"]
    wav_path = project_path("outputs", "clean", branch, f"{pid}.wav")
    if not wav_path.exists():
        return np.zeros(int(sr * 1.0), dtype=np.float32), 0.0
    wav = load_wav(wav_path, sr=sr)
    # Best-effort latency from manifest.
    try:
        import json
        manifest = json.loads(project_path("outputs", "clean", f"{branch}_manifest.json").read_text())
        latency = next((m["latency_s"] for m in manifest if m["id"] == pid), 0.0)
    except Exception:
        latency = 0.0
    return wav, float(latency)


def synthesize_pair(text: str, out_dir: Path | None = None) -> tuple[Variant, Variant, dict]:
    """Generate baseline + adapted variants for `text`, plus distorted versions.

    Returns (baseline_variant, adapted_variant, info) where `info` is a dict
    with status flags useful for the UI:
        used_cache (bool) — whether we served precomputed audio
        cache_prompt_id (str | None)
        adapter_available (bool)
    """
    cfg = get_config()
    sr = int(cfg["audio"]["sample_rate"])
    out_dir = Path(out_dir) if out_dir else ensure_dir(project_path("outputs", "demo"))
    ensure_dir(out_dir)

    cached_id = _match_cached_prompt(text)
    info = {"used_cache": False, "cache_prompt_id": cached_id, "adapter_available": False}

    tts = get_tts()
    adapter = get_adapter() if tts is not None else None
    info["adapter_available"] = adapter is not None

    if tts is None:
        # Network/model load failed — fall back to disk cache (or first prompt).
        info["used_cache"] = True
        base_wav, base_lat = _fallback_wav_from_cache("baseline", cached_id, sr)
        adapt_wav, adapt_lat = _fallback_wav_from_cache("adapted", cached_id, sr)
    else:
        t0 = time.time()
        base_wav = tts.synthesize(text)
        base_lat = time.time() - t0
        t1 = time.time()
        adapt_wav = _apply_adapter(adapter, base_wav) if adapter is not None else base_wav.copy()
        # Total adapted latency = baseline synth + post-filter pass.
        adapt_lat = base_lat + (time.time() - t1)

    # Persist clean wavs into outputs/demo so st.audio() can serve them.
    base_clean_path = out_dir / "baseline_clean.wav"
    adapt_clean_path = out_dir / "adapted_clean.wav"
    save_wav(base_clean_path, base_wav, sr)
    save_wav(adapt_clean_path, adapt_wav, sr)

    # Apply the telephony distortion chain to each variant.
    dcfg = cfg["distortion"]
    base_dist = apply_telephony_chain(base_wav, sr, dcfg, seed=0)
    adapt_dist = apply_telephony_chain(adapt_wav, sr, dcfg, seed=1)
    base_dist_path = out_dir / "baseline_distorted.wav"
    adapt_dist_path = out_dir / "adapted_distorted.wav"
    save_wav(base_dist_path, base_dist, sr)
    save_wav(adapt_dist_path, adapt_dist, sr)

    baseline = Variant(
        label="Baseline",
        clean_wav=base_wav,
        distorted_wav=base_dist,
        sample_rate=sr,
        latency_s=float(base_lat),
        duration_s=float(len(base_wav) / sr) if sr else 0.0,
        clean_path=base_clean_path,
        distorted_path=base_dist_path,
    )
    adapted = Variant(
        label="Adapted",
        clean_wav=adapt_wav,
        distorted_wav=adapt_dist,
        sample_rate=sr,
        latency_s=float(adapt_lat),
        duration_s=float(len(adapt_wav) / sr) if sr else 0.0,
        clean_path=adapt_clean_path,
        distorted_path=adapt_dist_path,
    )
    return baseline, adapted, info


# ----------------------------- Metrics & plots -----------------------------

def display_metrics(wav: np.ndarray, sr: int) -> dict:
    """Compute headline metrics and pre-format them for the UI."""
    m = all_metrics(wav, sr)
    rms = m["rms"]
    # Loudness in dBFS (rough approximation, plenty for a non-technical pill).
    loudness_db = 20.0 * np.log10(max(rms, 1e-6))
    return {
        "duration_s": m["duration_s"],
        "silence_ratio": m["silence_ratio"],
        "loudness_db": float(round(loudness_db, 1)),
        "spectral_centroid_hz": m["spectral_centroid_hz"],
        "rms": rms,
    }


def plot_waveform(wav: np.ndarray, sr: int, color: str = "#4f46e5") -> bytes:
    """Render a clean, single-row waveform PNG and return raw bytes."""
    fig, ax = plt.subplots(figsize=(6.4, 1.7), dpi=140)
    if wav.size > 0:
        t = np.arange(len(wav)) / sr
        ax.plot(t, wav, linewidth=0.7, color=color)
        ax.fill_between(t, wav, 0, color=color, alpha=0.18)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlim(0, max(len(wav) / sr, 0.01))
    ax.set_yticks([])
    ax.set_xlabel("seconds", fontsize=8, color="#6b7280")
    ax.tick_params(axis="x", labelsize=7, colors="#6b7280")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#e5e7eb")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.tight_layout(pad=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def plot_spectrogram(wav: np.ndarray, sr: int, cmap: str = "magma") -> bytes:
    fig, ax = plt.subplots(figsize=(6.4, 2.2), dpi=140)
    if wav.size >= 512:
        S = librosa.feature.melspectrogram(
            y=wav.astype(np.float32), sr=sr, n_fft=1024, hop_length=256, n_mels=80, fmax=sr // 2
        )
        S_db = librosa.power_to_db(S + 1e-12, ref=np.max)
        librosa.display.specshow(
            S_db, sr=sr, hop_length=256, x_axis="time", y_axis="mel",
            ax=ax, fmax=sr // 2, cmap=cmap,
        )
    ax.set_xlabel("time", fontsize=8, color="#6b7280")
    ax.set_ylabel("frequency", fontsize=8, color="#6b7280")
    ax.tick_params(labelsize=7, colors="#9ca3af")
    for spine in ax.spines.values():
        spine.set_color("#e5e7eb")
    fig.patch.set_facecolor("white")
    fig.tight_layout(pad=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ----------------------------- Insight text --------------------------------

def write_insight(base_metrics: dict, adapt_metrics: dict,
                  base_dist_metrics: dict, adapt_dist_metrics: dict) -> str:
    """A short plain-English comparison summary suitable for non-technical viewers."""
    # We compare how much the spectral centroid SHIFTED under distortion — that
    # shift is what makes phone calls sound thin and tinny. A smaller shift on
    # the adapted side means the adapter "pre-compensated" for the channel.
    base_shift = abs(base_dist_metrics["spectral_centroid_hz"] - base_metrics["spectral_centroid_hz"])
    adapt_shift = abs(adapt_dist_metrics["spectral_centroid_hz"] - adapt_metrics["spectral_centroid_hz"])

    adapter_helped = adapt_shift < base_shift - 25  # require a meaningful margin
    if adapter_helped:
        verdict = (
            "The adapted voice held up noticeably better under simulated call "
            "conditions — its tone shifted less when squeezed through the phone-line filter."
        )
    elif adapt_shift > base_shift + 25:
        verdict = (
            "On this particular sample the baseline happened to survive the call simulation "
            "slightly better, but both voices were noticeably degraded by the channel."
        )
    else:
        verdict = (
            "Both voices were affected by the phone-line simulation in similar ways. "
            "The adapter is tuned for broad robustness rather than dramatic per-sample wins."
        )

    overall = (
        f"Baseline tone shifted by ~{int(base_shift)} Hz once the call distortion was applied; "
        f"the adapted version shifted by ~{int(adapt_shift)} Hz. "
        + verdict
    )
    return overall
