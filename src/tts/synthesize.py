"""Synthesize prompts with the baseline MMS-TTS router, optionally piped
through the trained neural post-filter (the 'adapted' branch)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from src.tts.code_switch_router import CodeSwitchTTS
from src.utils.audio import save_wav
from src.utils.io import load_config, project_path, ensure_dir, write_json


def _maybe_load_adapter(ckpt_path: Path, device: torch.device):
    if not ckpt_path.exists():
        return None
    from src.adaptation.post_filter import PostFilter

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = PostFilter(
        channels=state.get("channels", 32),
        num_blocks=state.get("num_blocks", 3),
        residual_scale=state.get("residual_scale", 1.0),
    )
    model.load_state_dict(state["state_dict"])
    model.to(device).eval()
    return model


def _apply_adapter(model, wav: np.ndarray, device: torch.device) -> np.ndarray:
    if model is None or wav.size == 0:
        return wav
    with torch.no_grad():
        x = torch.from_numpy(wav).to(device).view(1, 1, -1)
        y = model(x).view(-1).detach().cpu().numpy().astype(np.float32)
    # Match peak of input so the adapted variant isn't just louder/quieter.
    src_peak = float(np.max(np.abs(wav))) + 1e-9
    out_peak = float(np.max(np.abs(y))) + 1e-9
    return (y * (src_peak / out_peak)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-adapter", action="store_true",
                    help="Pipe baseline output through the trained post-filter.")
    args = ap.parse_args()

    cfg = load_config()
    sr = int(cfg["audio"]["sample_rate"])

    branch = "adapted" if args.use_adapter else "baseline"
    out_dir = ensure_dir(project_path("outputs", "clean", branch))

    tts = CodeSwitchTTS(cfg)
    adapter = (
        _maybe_load_adapter(project_path("models", "adapted", "post_filter.pt"), tts.device)
        if args.use_adapter
        else None
    )
    if args.use_adapter and adapter is None:
        print("[warn] --use-adapter requested but checkpoint missing; emitting baseline-equivalent audio.")

    manifest = []
    for prompt in cfg["prompts"]:
        t0 = time.time()
        wav = tts.synthesize(prompt["text"])
        wav = _apply_adapter(adapter, wav, tts.device)
        latency = time.time() - t0
        duration = len(wav) / sr if sr else 0.0

        wav_path = out_dir / f"{prompt['id']}.wav"
        save_wav(wav_path, wav, sr)
        manifest.append({
            "id": prompt["id"],
            "text": prompt["text"],
            "reference_for_wer": prompt["reference_for_wer"],
            "branch": branch,
            "path": str(wav_path.relative_to(project_path())),
            "duration_s": round(duration, 3),
            "latency_s": round(latency, 3),
            "rtf": round(latency / duration, 3) if duration > 0 else None,
        })
        print(f"  [{branch}] {prompt['id']}  dur={duration:.2f}s  latency={latency:.2f}s  rtf={manifest[-1]['rtf']}")

    write_json(project_path("outputs", "clean", f"{branch}_manifest.json"), manifest)
    print(f"Wrote {len(manifest)} {branch} clips -> {out_dir}")


if __name__ == "__main__":
    main()
