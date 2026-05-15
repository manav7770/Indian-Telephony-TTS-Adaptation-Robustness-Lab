"""End-of-pipeline evaluation:

For each prompt, produces:
- signal metrics for the 4 variants (baseline-clean, baseline-distorted, adapted-clean, adapted-distorted)
- Whisper-tiny ASR transcription and WER vs reference
- one comparison plot per prompt with all 4 variants stacked (waveform + mel)

Writes:
- outputs/metrics/metrics.csv         (long form: one row per (prompt, variant))
- outputs/plots/melspec_compare_<id>.png  (one per prompt)
- report.json                         (root-level aggregate summary + headline WER delta)
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

import numpy as np

from src.evaluation.metrics import all_metrics, cap_wer, mean_log_spectral_distance
from src.evaluation.plots import compare_grid
from src.evaluation.wer_eval import WhisperWER
from src.utils.audio import load_wav
from src.utils.io import ensure_dir, load_config, project_path, write_json


VARIANTS = [
    ("baseline", "clean"),
    ("baseline", "distorted"),
    ("adapted", "clean"),
    ("adapted", "distorted"),
]


def variant_path(branch: str, channel: str, prompt_id: str) -> Path:
    if channel == "clean":
        return project_path("outputs", "clean", branch, f"{prompt_id}.wav")
    return project_path("outputs", "distorted", branch, f"{prompt_id}.wav")


def main():
    cfg = load_config()
    sr = int(cfg["audio"]["sample_rate"])
    silence_thresh = float(cfg["evaluation"]["silence_thresh_rms"])

    print("[eval] Loading Whisper for ASR scoring...")
    asr = WhisperWER(cfg["evaluation"]["whisper_model"])

    metrics_rows: list[dict] = []
    per_prompt: dict[str, dict] = {}
    plot_dir = ensure_dir(project_path("outputs", "plots"))

    for prompt in cfg["prompts"]:
        pid = prompt["id"]
        ref = prompt["reference_for_wer"]
        clips_for_plot: dict[str, tuple[np.ndarray, int]] = {}
        per_prompt[pid] = {
            "text": prompt["text"],
            "reference": ref,
            "variants": {},
        }
        print(f"[eval] === prompt {pid} ===")

        # Load every variant once so we can compute cross-variant metrics.
        loaded: dict[tuple[str, str], np.ndarray] = {}
        for branch, channel in VARIANTS:
            wpath = variant_path(branch, channel, pid)
            if wpath.exists():
                loaded[(branch, channel)] = load_wav(wpath, sr=sr)

        # Two references for spectral distance:
        # (a) baseline_clean — measures absolute distance from the source TTS
        # (b) same-branch clean — measures how much the channel damaged this variant
        baseline_clean = loaded.get(("baseline", "clean"))

        for branch, channel in VARIANTS:
            if (branch, channel) not in loaded:
                print(f"  MISSING {branch}/{channel}")
                continue
            wav = loaded[(branch, channel)]
            sig = all_metrics(wav, sr, silence_thresh=silence_thresh)
            transcription = asr.transcribe(wav, sr)
            wer_info = asr.score(transcription, ref)
            wer_raw = wer_info["wer"]
            wer_capped = cap_wer(wer_raw, ceiling=1.0)

            lsd_to_baseline_clean = (
                round(mean_log_spectral_distance(wav, baseline_clean, sr), 3)
                if baseline_clean is not None else None
            )
            same_branch_clean = loaded.get((branch, "clean"))
            lsd_channel_damage = (
                round(mean_log_spectral_distance(wav, same_branch_clean, sr), 3)
                if (channel == "distorted" and same_branch_clean is not None) else
                (0.0 if channel == "clean" else None)
            )

            row = {
                "prompt_id": pid,
                "branch": branch,
                "channel": channel,
                "path": str(variant_path(branch, channel, pid).relative_to(project_path())),
                **sig,
                "hypothesis": wer_info["hyp_norm"],
                "wer_raw": wer_raw,
                "wer_capped": wer_capped,
                "lsd_to_baseline_clean_db": lsd_to_baseline_clean,
                "lsd_channel_damage_db": lsd_channel_damage,
            }
            metrics_rows.append(row)
            per_prompt[pid]["variants"][f"{branch}_{channel}"] = {
                "signal": sig,
                "asr_hypothesis": wer_info["hyp_norm"],
                "asr_hypothesis_raw": wer_info["hyp_raw"],
                "wer_raw": wer_raw,
                "wer_capped": wer_capped,
                "lsd_to_baseline_clean_db": lsd_to_baseline_clean,
                "lsd_channel_damage_db": lsd_channel_damage,
            }
            clips_for_plot[f"{branch}\n{channel}"] = (wav, sr)
            print(f"  {branch:<8} {channel:<9}  dur={sig['duration_s']:.2f}s  "
                  f"rms={sig['rms']:.3f}  cent={sig['spectral_centroid_hz']:.0f} Hz  "
                  f"WER={wer_capped:.3f}  LSD_chan={lsd_channel_damage}")

        if clips_for_plot:
            compare_grid(
                title=f"{pid} — baseline vs adapted, clean vs telephony-distorted",
                clips=clips_for_plot,
                out_path=plot_dir / f"melspec_compare_{pid}.png",
            )

    # Write the long-form CSV.
    metrics_csv = ensure_dir(project_path("outputs", "metrics")) / "metrics.csv"
    if metrics_rows:
        keys = list(metrics_rows[0].keys())
        with open(metrics_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for r in metrics_rows:
                writer.writerow(r)
        print(f"[eval] Wrote metrics CSV -> {metrics_csv}")

    def _mean(rows, key):
        vs = [r[key] for r in rows if r.get(key) is not None]
        return round(statistics.mean(vs), 4) if vs else None

    def _safe_sub(a, b):
        if a is None or b is None:
            return None
        return round(a - b, 4)

    # Aggregate per (branch, channel) — capped WER + channel-damage LSD (dB).
    headline: dict = {}
    for branch, channel in VARIANTS:
        rows_bc = [r for r in metrics_rows if r["branch"] == branch and r["channel"] == channel]
        headline[f"wer_{branch}_{channel}"] = _mean(rows_bc, "wer_capped")
        headline[f"lsd_channel_damage_{branch}_{channel}_db"] = _mean(rows_bc, "lsd_channel_damage_db")

    # Headline channel-robustness metric: how much spectral damage the channel
    # inflicted on each branch. Lower = the variant survives telephony better.
    headline["channel_damage_baseline_db"] = headline.get("lsd_channel_damage_baseline_distorted_db")
    headline["channel_damage_adapted_db"] = headline.get("lsd_channel_damage_adapted_distorted_db")
    headline["channel_damage_reduction_db (+ve = adapter helps)"] = _safe_sub(
        headline.get("channel_damage_baseline_db"),
        headline.get("channel_damage_adapted_db"),
    )

    # WER comparison (capped at 1.0). Whisper-tiny is the bottleneck for Hindi,
    # so this number is mostly diagnostic on the English-confident prompt.
    headline["wer_delta_distorted (baseline - adapted, +ve = adapter helps)"] = _safe_sub(
        headline.get("wer_baseline_distorted"),
        headline.get("wer_adapted_distorted"),
    )

    report = {
        "headline": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in headline.items()},
        "per_prompt": per_prompt,
        "config_snapshot": {
            "sample_rate": sr,
            "tts": cfg["tts"],
            "distortion": cfg["distortion"],
            "adaptation": cfg["adaptation"],
            "dataset": cfg["dataset"],
        },
    }
    write_json(project_path("report.json"), report)
    print("[eval] Wrote report.json")

    print("\n=== HEADLINE (mean across prompts) ===")
    for k, v in headline.items():
        v_str = f"{v:.3f}" if isinstance(v, float) else str(v)
        print(f"  {k:<70} {v_str}")


if __name__ == "__main__":
    main()
