"""Code-switch-aware TTS router.

Splits a prompt into contiguous Devanagari vs Latin segments and routes each
segment to the matching MMS-TTS model (facebook/mms-tts-hin for Hindi,
facebook/mms-tts-eng for English). Latin punctuation/digits ride along with
whichever script most recently appeared so the synthesizer never receives
isolated punctuation.

Public entry point:
    router = CodeSwitchTTS(config)
    wav = router.synthesize(text)   # -> float32 ndarray at 16 kHz
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from transformers import AutoTokenizer, VitsModel


_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _script_of(ch: str) -> str | None:
    """Return 'hi' for Devanagari, 'en' for Latin letters, else None (neutral)."""
    if _DEVANAGARI_RE.match(ch):
        return "hi"
    if _LATIN_RE.match(ch):
        return "en"
    return None


def split_by_script(text: str) -> list[tuple[str, str]]:
    """Segment `text` into contiguous (lang, chunk) pairs.

    Neutral characters (spaces, digits, punctuation) attach to the previous
    segment so we don't synthesize fragments like '.' on their own.
    """
    segments: list[tuple[str, str]] = []
    current_lang: str | None = None
    buf: list[str] = []

    for ch in text:
        s = _script_of(ch)
        if s is None:
            # Neutral character — append to current buffer (or start an 'en' one).
            if not buf:
                current_lang = current_lang or "en"
            buf.append(ch)
            continue
        if current_lang is None:
            current_lang = s
            buf.append(ch)
        elif s == current_lang:
            buf.append(ch)
        else:
            segments.append((current_lang, "".join(buf).strip()))
            current_lang = s
            buf = [ch]

    if buf:
        segments.append((current_lang or "en", "".join(buf).strip()))

    return [(lang, chunk) for lang, chunk in segments if chunk]


@dataclass
class _ModelBundle:
    tokenizer: object
    model: VitsModel
    sample_rate: int


class CodeSwitchTTS:
    """Loads both MMS-TTS models once and synthesizes code-switched prompts."""

    def __init__(self, config: dict):
        self.config = config
        sr = int(config["audio"]["sample_rate"])
        self.sample_rate = sr
        self._gap = np.zeros(
            int(sr * config["tts"]["segment_silence_ms"] / 1000.0), dtype=np.float32
        )
        device = _pick_device(config.get("adaptation", {}).get("device", "auto"))
        self.device = device

        self._models: dict[str, _ModelBundle] = {}
        for lang, name in (
            ("en", config["tts"]["model_en"]),
            ("hi", config["tts"]["model_hi"]),
        ):
            tok = AutoTokenizer.from_pretrained(name)
            mdl = VitsModel.from_pretrained(name).to(device)
            mdl.eval()
            self._models[lang] = _ModelBundle(tok, mdl, mdl.config.sampling_rate)
            assert mdl.config.sampling_rate == sr, (
                f"{name} sample rate {mdl.config.sampling_rate} != {sr}"
            )

    @torch.no_grad()
    def _synthesize_segment(self, lang: str, text: str) -> np.ndarray:
        bundle = self._models[lang]
        inputs = bundle.tokenizer(text, return_tensors="pt").to(self.device)
        if inputs["input_ids"].numel() == 0:
            return np.zeros(0, dtype=np.float32)
        out = bundle.model(**inputs).waveform
        return out[0].detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def synthesize(self, text: str) -> np.ndarray:
        segments = split_by_script(text)
        if not segments:
            return np.zeros(0, dtype=np.float32)

        pieces: list[np.ndarray] = []
        for i, (lang, chunk) in enumerate(segments):
            wav = self._synthesize_segment(lang, chunk)
            if i > 0 and pieces:
                pieces.append(self._gap)
            pieces.append(wav)
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)

    def synthesize_many(self, prompts: Iterable[dict]) -> list[tuple[dict, np.ndarray]]:
        results: list[tuple[dict, np.ndarray]] = []
        for p in prompts:
            wav = self.synthesize(p["text"])
            results.append((p, wav))
        return results


def _pick_device(pref: str) -> torch.device:
    pref = (pref or "auto").lower()
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "mps":
        return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    # auto
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
