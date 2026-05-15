"""Train the neural post-filter on (baseline MMS-TTS output, target-domain audio) pairs.

Source distribution: the baseline TTS outputs we just generated for the project prompts,
plus on-the-fly re-synthesis of the target manifest's text so we have aligned source/target
pairs in audio space.

Target distribution: the WAVs in `data/processed/` (real FLEURS clips if available, else
the warm-transform fallback).

The post-filter ingests fixed-length crops from the source and is supervised against
length-matched crops of the target via multi-resolution STFT loss.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim

from src.adaptation.post_filter import PostFilter, num_parameters
from src.adaptation.stft_loss import MultiResSTFTLoss
from src.tts.code_switch_router import CodeSwitchTTS, _pick_device
from src.utils.audio import load_wav, normalize_peak
from src.utils.io import ensure_dir, load_config, project_path


def _pad_or_crop(wav: np.ndarray, T: int, rng: random.Random) -> np.ndarray:
    if wav.shape[0] >= T:
        start = rng.randint(0, wav.shape[0] - T)
        return wav[start : start + T]
    pad = T - wav.shape[0]
    left = rng.randint(0, pad)
    out = np.zeros(T, dtype=np.float32)
    out[left : left + wav.shape[0]] = wav
    return out


def _build_pairs(cfg: dict, tts: CodeSwitchTTS) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each entry in the target manifest, synthesize its text with baseline
    TTS (the source) and load the saved target audio. Pair them.
    """
    manifest_path = project_path("data", "manifests", "train.jsonl")
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    sr = int(cfg["audio"]["sample_rate"])
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = row.get("text") or ""
            if not text.strip():
                continue
            tgt = load_wav(project_path() / row["path"], sr=sr)
            tgt = normalize_peak(tgt, 0.95)
            src = tts.synthesize(text)
            if src.size == 0 or tgt.size == 0:
                continue
            src = normalize_peak(src, 0.95)
            pairs.append((src.astype(np.float32), tgt.astype(np.float32)))
    return pairs


def main():
    cfg = load_config()
    sr = int(cfg["audio"]["sample_rate"])
    adapt_cfg = cfg["adaptation"]
    seg_samples = int(float(adapt_cfg["segment_seconds"]) * sr)
    bs = int(adapt_cfg["batch_size"])
    steps = int(adapt_cfg["num_steps"])
    lr = float(adapt_cfg["lr"])
    channels = int(adapt_cfg["channels"])
    blocks = int(adapt_cfg["num_blocks"])
    residual_scale = float(adapt_cfg.get("residual_scale", 1.0))

    device = _pick_device(adapt_cfg.get("device", "auto"))
    seed = int(adapt_cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    print(f"[adapter] device={device}  steps={steps}  bs={bs}  segment={adapt_cfg['segment_seconds']}s  seed={seed}")

    print("[adapter] Loading TTS to generate source audio for training pairs...")
    tts = CodeSwitchTTS(cfg)
    print("[adapter] Building (source, target) pairs from train manifest...")
    pairs = _build_pairs(cfg, tts)
    print(f"[adapter] Collected {len(pairs)} pairs")
    if not pairs:
        raise RuntimeError("No training pairs available — preprocessing may have produced an empty manifest.")

    # Free the TTS models for the training step (they're large on MPS).
    del tts
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    model = PostFilter(channels=channels, num_blocks=blocks, residual_scale=residual_scale).to(device)
    print(f"[adapter] PostFilter params: {num_parameters(model):,}")
    loss_fn = MultiResSTFTLoss().to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    rng = random.Random(0)
    history: list[dict] = []
    model.train()
    for step in range(1, steps + 1):
        src_batch = np.zeros((bs, seg_samples), dtype=np.float32)
        tgt_batch = np.zeros((bs, seg_samples), dtype=np.float32)
        for b in range(bs):
            src_w, tgt_w = pairs[rng.randrange(len(pairs))]
            src_batch[b] = _pad_or_crop(src_w, seg_samples, rng)
            tgt_batch[b] = _pad_or_crop(tgt_w, seg_samples, rng)
        x = torch.from_numpy(src_batch).unsqueeze(1).to(device)
        y = torch.from_numpy(tgt_batch).unsqueeze(1).to(device)

        opt.zero_grad()
        y_hat = model(x)
        out = loss_fn(y_hat, y)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 25 == 0 or step == steps:
            entry = {
                "step": step,
                "loss": float(out["loss"].item()),
                "sc": float(out["spectral_convergence"].item()),
                "log_mag_l1": float(out["log_mag_l1"].item()),
                "wav_l1": float(out["wav_l1"].item()),
            }
            history.append(entry)
            print(f"  step {step:4d}/{steps}  loss={entry['loss']:.4f}  "
                  f"sc={entry['sc']:.4f}  logmag={entry['log_mag_l1']:.4f}  wavL1={entry['wav_l1']:.4f}")

    out_dir = ensure_dir(project_path("models", "adapted"))
    ckpt_path = out_dir / "post_filter.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "channels": channels,
            "num_blocks": blocks,
            "residual_scale": residual_scale,
            "sample_rate": sr,
            "history": history,
            "num_train_pairs": len(pairs),
            "num_steps": steps,
        },
        ckpt_path,
    )
    print(f"[adapter] Saved checkpoint -> {ckpt_path}")

    steps_x = [h["step"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps_x, [h["loss"] for h in history], label="total")
    ax.plot(steps_x, [h["sc"] for h in history], label="spectral_convergence", alpha=0.7)
    ax.plot(steps_x, [h["log_mag_l1"] for h in history], label="log_mag_l1", alpha=0.7)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("Post-filter adaptation training loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plot_path = out_dir / "loss_curve.png"
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"[adapter] Saved loss curve -> {plot_path}")


if __name__ == "__main__":
    main()
