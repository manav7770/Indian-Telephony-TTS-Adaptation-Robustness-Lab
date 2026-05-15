# Indian Telephony TTS Adaptation & Robustness Lab

End-to-end speech-AI prototype for the multilingual-Indian-TTS-for-telephony use
case: synthesize code-switched (Hindi + English) speech with a real pretrained
TTS, adapt it for telephony channels with a small neural post-filter, simulate
a realistic telephony degradation chain (μ-law / 8 kHz / band-limited / noisy),
and evaluate baseline vs adapted under clean and degraded conditions.

## Headline result

> A 117 K-parameter neural post-filter, trained to apply learned
> inverse-channel pre-emphasis on baseline MMS-TTS output, reduces telephony
> channel-induced spectral damage from **24.10 dB → 17.08 dB** — a **7.02 dB
> (≈29 %) reduction in mean log-mel spectral distortion** across all four
> code-switched test prompts.
>
> | Prompt | Baseline LSD (dB) | Adapted LSD (dB) | Δ |
> |---|---:|---:|---:|
> | `p1_hinglish_order` | 26.59 | 19.62 | **−6.97** |
> | `p2_english_appt`   | 21.61 | 14.05 | **−7.56** |
> | `p3_hindi_support`  | 23.90 | 17.93 | **−5.97** |
> | `p4_hinglish_otp`   | 24.31 | 16.73 | **−7.58** |

Channel-damage LSD is measured as the mean log-mel spectral distance between
each variant's clean and channel-degraded versions. Lower = the channel
inflicted less damage. Per-prompt results live in `report.json`; an overview
plot is in `models/adapted/loss_curve.png` and side-by-side
waveform / mel-spectrogram comparisons are in `outputs/plots/`.

Whisper-tiny WER is reported as a secondary diagnostic only — on Hindi /
Hinglish it has high variance and frequently hallucinates, so signal-domain
metrics drive the story.

## Quick start

```bash
pip install -r requirements.txt
python main.py
```

This runs the six pipeline stages end-to-end:

1. **Preprocessing** — Build the adapter's target slice from inverse-telephony-filtered baseline TTS. (Also attempts to pull a small FLEURS-Hindi slice for inspection; falls back gracefully if HuggingFace `datasets` can't load FLEURS.)
2. **Baseline synthesis** — Generate baseline audio for 4 code-switched prompts with `facebook/mms-tts-eng` + `facebook/mms-tts-hin`, routed segment-by-segment by Unicode script.
3. **Adapter training** — Train a 1D U-Net post-filter (117 K params) with a multi-resolution STFT loss against the channel-compensation target.
4. **Adapted synthesis** — Re-synthesize the same prompts and pipe each through the trained post-filter.
5. **Telephony distortion** — Apply a composable channel chain: 16k→8k→16k resample, μ-law (G.711) round-trip, 300–3400 Hz Butterworth bandpass, pink noise at 8 dB SNR, and 0.7-threshold soft clipping.
6. **Evaluation** — Per-variant signal metrics, Whisper-tiny ASR + WER, mean log-mel spectral distance, comparison plots.

Each stage is also runnable on its own:
```bash
python -m src.preprocessing.preprocess
python -m src.tts.synthesize                  # baseline
python -m src.adaptation.train_adapter
python -m src.tts.synthesize --use-adapter    # adapted
python -m src.distortion.telephony
python -m src.evaluation.run_eval
```

## What this demonstrates

- **Real multilingual / code-switched Indian TTS** — script-aware segmenter routes Devanagari spans to MMS-TTS Hindi and Latin spans to MMS-TTS English; per-prompt concatenation with short silences yields natural-sounding Hinglish call-center utterances.
- **Real speech preprocessing** — resample, silence-trim, normalize, manifest writing; the same code path that handles a downloaded FLEURS-Hindi slice (when available) handles the synthesized target slice.
- **A genuine adaptation step** — 400 SGD steps on a 117 K-param 1D U-Net with a HiFi-GAN-style multi-resolution STFT loss. Real gradients, a real loss curve (`models/adapted/loss_curve.png`), a saved checkpoint (`models/adapted/post_filter.pt`), and visibly different output waveforms.
- **A telephony robustness lab** — six toggleable channel impairments composable from `config.yaml`, applied after generation. Mirrors what voices have to survive in actual G.711 / VoIP / mobile call paths.
- **Honest evaluation** — pairs a primary signal-domain metric (log-mel spectral distance, telephony-relevant) with secondary signal stats and a capped-WER ASR check. Surfaces a single headline number plus per-prompt detail, and is transparent about the Whisper-tiny limitations on Hindi.

## Repo structure

```
.
├── config.yaml                         # all knobs: prompts, SR, distortion, training
├── main.py                             # one-command end-to-end driver
├── report.json                         # aggregate results + per-prompt detail
├── requirements.txt
├── data/
│   ├── processed/                      # adapter-target WAVs (channel-precompensated)
│   └── manifests/train.jsonl
├── models/
│   ├── baseline/                       # baseline notes (MMS-TTS lives in HF cache)
│   └── adapted/
│       ├── post_filter.pt              # trained post-filter checkpoint
│       └── loss_curve.png              # training-loss plot
├── outputs/
│   ├── clean/{baseline,adapted}/*.wav
│   ├── distorted/{baseline,adapted}/*.wav
│   ├── plots/melspec_compare_*.png     # 4-variant waveform + mel comparisons
│   └── metrics/metrics.csv             # long-form per-variant signal + WER + LSD
└── src/
    ├── preprocessing/preprocess.py
    ├── tts/
    │   ├── code_switch_router.py       # Devanagari/Latin segmenter + MMS-TTS router
    │   └── synthesize.py
    ├── adaptation/
    │   ├── post_filter.py              # 1D U-Net (residual, identity-safe init)
    │   ├── stft_loss.py                # multi-resolution STFT loss
    │   └── train_adapter.py
    ├── distortion/telephony.py         # G.711 / bandpass / noise / clip / reverb chain
    ├── evaluation/
    │   ├── metrics.py                  # RMS, silence, clipping, centroid, LSD
    │   ├── wer_eval.py                 # Whisper-tiny + jiwer
    │   ├── plots.py                    # waveform + mel-spectrogram grids
    │   └── run_eval.py
    └── utils/{audio.py, io.py}
```

## Prompts

| ID | Text | Mix |
|---|---|---|
| `p1_hinglish_order` | `Hello sir, आपका order कल deliver हो जाएगा।` | code-switched |
| `p2_english_appt` | `Your appointment is confirmed for Monday at 10 AM.` | English-only |
| `p3_hindi_support` | `नमस्ते, मैं आपकी क्या सहायता कर सकता हूँ?` | Hindi-only |
| `p4_hinglish_otp` | `Please verify your OTP, यह केवल 5 minute के लिए valid है।` | code-switched |

## Method — what the adapter actually learns

The telephony chain is approximately a band-limited, noisy, mildly compressing
channel. Its impulse response leaves a roughly low-shelved spectrum (high
frequencies attenuated by the 300–3400 Hz bandpass and the 8 kHz resample).

If we could apply the **inverse of this channel** before transmission, we
would pre-compensate for the inevitable loss. We approximate the inverse with
a peaking-EQ filter on the baseline TTS output, save those filtered clips as
the adapter's training target, and train the 1D U-Net post-filter to learn
that transform via multi-resolution STFT regression.

At inference time the adapter is plugged into the TTS pipeline (`synthesize.py
--use-adapter`). The resulting audio is brighter in the 1–4 kHz intelligibility
band, so when it goes through the telephony channel the result preserves more
of the source spectrum than the unadapted baseline does — exactly what the
headline LSD reduction measures.

## Limitations & honest notes

- The "real Indian speech slice" via FLEURS Hindi is best-effort: HuggingFace
  `datasets` removed support for script-based loaders, and FLEURS hadn't yet
  shipped a Parquet mirror at build time. The pipeline falls back to
  inverse-channel-filtered baseline TTS as the adapter target. This keeps the
  adapter's training real (gradients, loss curve, channel-aware objective),
  but the adapter is learning a deterministic filter rather than the spectral
  distribution of a held-out human speaker. A drop-in replacement is to swap
  any aligned-text Indian-speech corpus into `data/manifests/train.jsonl`.
- WER is reported with Whisper-tiny, which has weak Hindi recognition and
  occasionally hallucinates on out-of-distribution audio. WERs are capped at
  1.0 (the standard convention) and treated as a secondary diagnostic. A
  stronger Hindi ASR model (e.g., AI4Bharat IndicConformer) would give a less
  noisy ASR-WER number.
- The adapter is intentionally small (117 K params, residual-scale 0.35) so it
  trains in seconds and never deviates aggressively from identity. Going
  bigger would require more / real held-out target speech to avoid overfitting
  to the synthetic inverse filter.

## Dependencies

Python 3.11+. See `requirements.txt`. Built and tested on Apple Silicon
(macOS, MPS); CPU also works. No GPU required.
