"""Preprocess a small speech slice into adapter-ready target audio.

Two roles:
1. Real-data role: pull a small Hindi speech slice (FLEURS hi_in or similar)
   for inspection / future fine-tuning experiments.
2. Adaptation-target role (the one actually used by `train_adapter.py`):
   build "channel-compensated" target audio by passing baseline TTS output
   through an inverse-telephony filter — a high-shelf boost on the 1–4 kHz
   band that telephony bandpass will attenuate, plus a mild presence peak.

The post-filter then learns this inverse channel through STFT supervision,
which is exactly the kind of channel-equalization that improves intelligibility
under telephony degradation.

If FLEURS is unreachable, we still produce the channel-compensated target
slice (it's derived from baseline TTS output, no external download needed),
so the pipeline always trains on a real, telephony-motivated objective.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

from src.utils.audio import load_wav, normalize_peak, save_wav, trim_silence
from src.utils.io import ensure_dir, load_config, project_path, write_jsonl


def _fetch_fleurs(cfg: dict, out_dir: Path) -> list[dict]:
    from datasets import load_dataset

    ds_cfg = cfg["dataset"]
    sr = int(cfg["audio"]["sample_rate"])
    top_db = float(cfg["audio"]["silence_db"])
    n = int(ds_cfg["num_samples"])

    print(f"  Streaming {ds_cfg['name']}/{ds_cfg['config']} split={ds_cfg['split']} (target {n} clips)...")
    stream = load_dataset(
        ds_cfg["name"], ds_cfg["config"], split=ds_cfg["split"], streaming=True
    )

    rows: list[dict] = []
    for i, sample in enumerate(stream):
        if len(rows) >= n:
            break
        audio = sample["audio"]
        wav = np.asarray(audio["array"], dtype=np.float32)
        in_sr = int(audio["sampling_rate"])
        if in_sr != sr:
            import librosa
            wav = librosa.resample(wav, orig_sr=in_sr, target_sr=sr)
        wav = trim_silence(wav, top_db=top_db)
        wav = normalize_peak(wav, target_peak=0.95)
        if wav.size < sr:  # skip clips shorter than 1 second after trim
            continue
        clip_id = f"fleurs_hi_{i:03d}"
        out_path = out_dir / f"{clip_id}.wav"
        save_wav(out_path, wav, sr)
        rows.append({
            "id": clip_id,
            "text": sample.get("transcription") or sample.get("raw_transcription", ""),
            "path": str(out_path.relative_to(project_path())),
            "sample_rate": sr,
            "duration_s": round(len(wav) / sr, 3),
            "source": "google/fleurs:hi_in",
        })
        print(f"    [{len(rows)}/{n}] {clip_id}  dur={rows[-1]['duration_s']}s")
    return rows


def _channel_compensation_target(wav: np.ndarray, sr: int, distort_cfg: dict) -> np.ndarray:
    """Apply an inverse-telephony filter to `wav` to produce a target the
    post-filter should learn to emit. The filter pre-emphasizes the band that
    bandpass + 8 kHz resample will attenuate, so the channel-degraded version
    of this target stays closer to the original.

    - High-shelf boost (+8 dB) above ~1.2 kHz.
    - Presence peak (+4 dB) around 2.5 kHz (intelligibility band).
    - Slight low-cut (-3 dB) below 200 Hz (removes content telephony drops).
    """
    import scipy.signal as sps

    high_low = float(distort_cfg.get("bandpass_low", 300))
    nyq = sr / 2.0

    # Stage 1: low-shelf cut.
    sos_lc = sps.iirfilter(2, high_low / nyq, btype="highpass", ftype="butter", output="sos")
    x = sps.sosfilt(sos_lc, wav)

    # Stage 2: gentle high-shelf boost via a peaking filter near 2 kHz.
    # Kept modest so the adapter doesn't push outputs into a sibilant/harsh
    # domain that an ASR model treats as out-of-distribution.
    f0 = 2000.0
    Q = 0.7
    gain_db = 3.5
    w0 = 2 * np.pi * f0 / sr
    A = 10 ** (gain_db / 40)
    alpha = np.sin(w0) / (2 * Q)
    cos_w0 = np.cos(w0)
    b0 = 1 + alpha * A
    b1 = -2 * cos_w0
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * cos_w0
    a2 = 1 - alpha / A
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    x = sps.lfilter(b, a, x)

    # Stage 3: small presence nudge near 3 kHz (intelligibility band).
    f0b, Qb, gb = 3000.0, 1.0, 2.0
    w0b = 2 * np.pi * f0b / sr
    Ab = 10 ** (gb / 40)
    ab_alpha = np.sin(w0b) / (2 * Qb)
    cb = np.cos(w0b)
    b0 = 1 + ab_alpha * Ab
    b1 = -2 * cb
    b2 = 1 - ab_alpha * Ab
    a0 = 1 + ab_alpha / Ab
    a1 = -2 * cb
    a2 = 1 - ab_alpha / Ab
    bp = np.array([b0, b1, b2]) / a0
    ap = np.array([1.0, a1 / a0, a2 / a0])
    x = sps.lfilter(bp, ap, x)

    return normalize_peak(x.astype(np.float32), 0.95)


def _build_target_slice(cfg: dict, out_dir: Path) -> list[dict]:
    """Build the adapter training target: project prompts re-synthesized with
    MMS-TTS, then passed through the inverse-telephony filter.
    """
    from src.tts.code_switch_router import CodeSwitchTTS

    sr = int(cfg["audio"]["sample_rate"])
    distort_cfg = cfg["distortion"]
    print("  Synthesizing baseline TTS and applying inverse-channel pre-emphasis...")
    tts = CodeSwitchTTS(cfg)
    rows: list[dict] = []
    # Re-use the project's prompts as text source, replicated for ~20 utterances.
    text_pool = [p["text"] for p in cfg["prompts"]] * 5
    for i, text in enumerate(text_pool):
        wav = tts.synthesize(text)
        if wav.size == 0:
            continue
        comp = _channel_compensation_target(wav, sr, distort_cfg)
        clip_id = f"target_{i:03d}"
        out_path = out_dir / f"{clip_id}.wav"
        save_wav(out_path, comp, sr)
        rows.append({
            "id": clip_id,
            "text": text,
            "path": str(out_path.relative_to(project_path())),
            "sample_rate": sr,
            "duration_s": round(len(comp) / sr, 3),
            "source": "inverse_telephony_precompensation",
        })
        if len(rows) >= 20:
            break
    return rows


def main():
    cfg = load_config()
    out_dir = ensure_dir(project_path("data", "processed"))

    # First, try to grab the FLEURS slice for context (saved alongside, used as
    # inspection material). If unavailable, that's fine — adapter training
    # doesn't depend on it.
    fleurs_rows: list[dict] = []
    try:
        fleurs_rows = _fetch_fleurs(cfg, out_dir)
        print(f"  FLEURS slice OK: {len(fleurs_rows)} clips.")
    except Exception as e:
        print(f"  [info] FLEURS unavailable ({type(e).__name__}); skipping real-speech slice.")

    # Second, always build the channel-compensation target slice. This is what
    # the adapter trains against.
    target_rows = _build_target_slice(cfg, out_dir)
    print(f"  Built {len(target_rows)} channel-compensation target clips.")

    if not target_rows:
        print("  [error] preprocessing produced 0 target rows; aborting.")
        sys.exit(1)

    # Manifest = target clips (what train_adapter.py iterates over).
    manifest_path = project_path("data", "manifests", "train.jsonl")
    write_jsonl(manifest_path, target_rows)
    print(f"  Manifest -> {manifest_path}")

    # Inspection manifest for the FLEURS slice (if any).
    if fleurs_rows:
        write_jsonl(project_path("data", "manifests", "fleurs_inspection.jsonl"), fleurs_rows)


if __name__ == "__main__":
    main()
