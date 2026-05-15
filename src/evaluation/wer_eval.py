"""Whisper-based ASR evaluation.

Transcribes each WAV with Whisper-tiny and scores it with `jiwer.wer` against
the reference text. The Whisper transcription is multilingual but our references
are Latin (because that's all jiwer handles consistently across Hindi/English),
so we accept some noise — what matters is the *delta* in WER between baseline
and adapted under matched conditions.
"""
from __future__ import annotations

import re

import numpy as np
import soundfile as sf
from jiwer import wer
from transformers import pipeline


_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = _PUNCT_RE.sub(" ", s)
    return " ".join(s.split())


class WhisperWER:
    def __init__(self, model_name: str = "openai/whisper-tiny"):
        self.pipe = pipeline("automatic-speech-recognition", model=model_name)
        # Cap generation to a sane length for our short clips.
        self.gen_kwargs = {"max_new_tokens": 256}

    def transcribe(self, wav: np.ndarray, sr: int) -> str:
        out = self.pipe({"array": wav.astype(np.float32), "sampling_rate": sr},
                        generate_kwargs=self.gen_kwargs)
        return (out.get("text") or "").strip()

    def transcribe_file(self, path: str) -> str:
        wav, sr = sf.read(path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return self.transcribe(wav, sr)

    def score(self, hyp: str, ref: str) -> dict:
        hyp_n = normalize_text(hyp)
        ref_n = normalize_text(ref)
        if not ref_n:
            return {"hyp_raw": hyp, "hyp_norm": hyp_n, "ref_norm": ref_n, "wer": None}
        try:
            score = float(wer(ref_n, hyp_n))
        except Exception:
            score = None
        return {"hyp_raw": hyp, "hyp_norm": hyp_n, "ref_norm": ref_n, "wer": score}
