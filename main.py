"""End-to-end pipeline driver for the Indian Telephony TTS Adaptation &
Robustness Lab.

Runs every stage in sequence, prints a clear stage header before each, and
ends with a results table sourced from `report.json`. Intermediate stages
each have their own CLI (`python -m src.tts.synthesize`, etc.) and can be
re-run independently.

Usage:
    python main.py                  # full pipeline
    python main.py --skip-train     # skip adapter retraining (uses cached ckpt)
    python main.py --skip-prep      # skip dataset/target prep (uses existing data)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from src.utils.io import load_config, project_path


def banner(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n  {title}\n{bar}")


def run_module(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print(f"  $ {' '.join(cmd)}")
    t0 = time.time()
    rc = subprocess.call(cmd)
    if rc != 0:
        print(f"[main] {module} exited with code {rc}; aborting.")
        sys.exit(rc)
    print(f"  (took {time.time() - t0:.1f}s)")


def print_summary() -> None:
    report_path = project_path("report.json")
    if not report_path.exists():
        print("[main] report.json missing — skipping summary.")
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    headline = report.get("headline", report.get("headline_wer", {}))

    print("\nHEADLINE — channel robustness (mean across 4 prompts)")
    print("-" * 70)
    base_lsd = headline.get("channel_damage_baseline_db")
    adapt_lsd = headline.get("channel_damage_adapted_db")
    reduction = headline.get("channel_damage_reduction_db (+ve = adapter helps)")
    print(f"  Telephony-channel spectral damage (mean log-mel L2, dB):")
    print(f"    baseline-distorted vs baseline-clean : {base_lsd}")
    print(f"    adapted-distorted  vs adapted-clean  : {adapt_lsd}")
    print(f"    reduction (adapter benefit)          : {reduction} dB")

    print("\nSecondary — Whisper-tiny WER (capped at 1.0):")
    for k in (
        "wer_baseline_clean", "wer_adapted_clean",
        "wer_baseline_distorted", "wer_adapted_distorted",
        "wer_delta_distorted (baseline - adapted, +ve = adapter helps)",
    ):
        if k in headline:
            print(f"  {k:<70} {headline[k]}")

    print("\nPer-prompt channel-damage LSD (dB):")
    for pid, info in report.get("per_prompt", {}).items():
        b = info["variants"].get("baseline_distorted", {}).get("lsd_channel_damage_db")
        a = info["variants"].get("adapted_distorted", {}).get("lsd_channel_damage_db")
        delta = (round(b - a, 2) if (b is not None and a is not None) else None)
        print(f"  {pid:<22} baseline={b}  adapted={a}  delta={delta}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-prep", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    print(f"[main] Working dir: {project_path()}")
    print(f"[main] Sample rate: {cfg['audio']['sample_rate']} Hz")
    print(f"[main] {len(cfg['prompts'])} prompts.")

    if not args.skip_prep:
        banner("Stage 1 — Speech preprocessing & adapter target slice")
        run_module("src.preprocessing.preprocess")

    banner("Stage 2 — Baseline TTS synthesis (code-switched MMS-TTS)")
    run_module("src.tts.synthesize")

    if not args.skip_train:
        banner("Stage 3 — Train neural post-filter (inverse-channel adaptation)")
        run_module("src.adaptation.train_adapter")

    banner("Stage 4 — Adapted TTS synthesis (baseline -> post-filter)")
    run_module("src.tts.synthesize", "--use-adapter")

    banner("Stage 5 — Telephony channel distortion")
    run_module("src.distortion.telephony")

    banner("Stage 6 — Evaluation (signal metrics + Whisper WER + plots)")
    run_module("src.evaluation.run_eval")

    banner("DONE")
    print_summary()


if __name__ == "__main__":
    main()
