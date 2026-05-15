"""Indian Telephony Voice AI Demo — Streamlit front end.

A polished, non-technical product demo of the TTS adaptation + telephony
robustness pipeline. Lets a viewer type code-switched Indian text, hear the
baseline vs adapted output, optionally apply a telephony channel simulation,
and compare waveforms / spectrograms / signal metrics side by side.
"""
from __future__ import annotations

import streamlit as st

from src.demo.runtime import (
    display_metrics,
    get_config,
    plot_spectrogram,
    plot_waveform,
    synthesize_pair,
    tts_load_error,
    write_insight,
)


# --------------------------- Page configuration ---------------------------

st.set_page_config(
    page_title="Indian Telephony Voice AI Demo",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ------------------------------ Custom CSS --------------------------------

CSS = """
:root {
    --bg: #f6f7fb;
    --card: #ffffff;
    --ink: #0f172a;
    --ink-soft: #475569;
    --ink-mute: #94a3b8;
    --line: #e5e7eb;
    --indigo: #4f46e5;
    --indigo-soft: #eef2ff;
    --teal: #0d9488;
    --teal-soft: #ecfdf5;
    --amber: #d97706;
    --amber-soft: #fffbeb;
    --shadow: 0 8px 28px rgba(15, 23, 42, 0.06);
    --shadow-hover: 0 12px 36px rgba(15, 23, 42, 0.10);
}

html, body, [class*="css"], .stApp {
    background: var(--bg) !important;
    color: var(--ink) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif !important;
}

/* Hide streamlit chrome */
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }
header { background: transparent !important; }
.stApp > header { height: 0 !important; }
.block-container { padding-top: 1.2rem !important; padding-bottom: 4rem !important; max-width: 1440px !important; }

/* ------------------------------ Hero ------------------------------ */
.hero {
    background: linear-gradient(135deg, #eef2ff 0%, #ecfdf5 100%);
    border-radius: 26px;
    padding: 28px 36px;
    margin-bottom: 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    min-height: 96px;
    box-shadow: var(--shadow);
}
.hero h1 {
    margin: 0 0 6px 0;
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
}
.hero p {
    margin: 0;
    color: var(--ink-soft);
    font-size: 15.5px;
}
.hero-pills { display: flex; gap: 10px; }
.pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    letter-spacing: 0.01em;
    background: white;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
}
.pill::before {
    content: "";
    width: 7px; height: 7px; border-radius: 50%;
    display: inline-block;
}
.pill-baseline { color: var(--indigo); }
.pill-baseline::before { background: var(--indigo); }
.pill-adapted { color: var(--teal); }
.pill-adapted::before { background: var(--teal); }
.pill-tel { color: var(--amber); }
.pill-tel::before { background: var(--amber); }

/* ------------------------------ Section labels ------------------------------ */
.section-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.14em;
    color: var(--ink-mute);
    text-transform: uppercase;
    margin: 18px 4px 10px 4px;
}

/* ------------------------------ Bordered containers (cards) ------------------------------ */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card) !important;
    border: none !important;
    border-radius: 22px !important;
    box-shadow: var(--shadow) !important;
    padding: 24px 26px !important;
    transition: box-shadow 0.2s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: var(--shadow-hover) !important;
}

/* Card badges */
.card-badge {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.badge-baseline { background: var(--indigo-soft); color: var(--indigo); }
.badge-adapted  { background: var(--teal-soft);   color: var(--teal); }
.card-title {
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.01em;
    margin: 2px 0 4px 0;
    color: var(--ink);
}
.card-desc {
    font-size: 14px;
    color: var(--ink-soft);
    margin: 0 0 14px 0;
    line-height: 1.5;
}
.audio-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: var(--ink-mute);
    text-transform: uppercase;
    margin: 14px 0 4px 0;
}
.plot-caption {
    font-size: 11.5px;
    color: var(--ink-mute);
    margin: 2px 0 6px 0;
    text-align: center;
}
.card-foot {
    font-size: 12.5px;
    color: var(--ink-mute);
    margin-top: 12px;
    line-height: 1.45;
    font-style: italic;
}

/* Metric pills inside cards */
.metric-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 4px 0; }
.metric-pill {
    background: #f8fafc;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 6px 12px;
    font-size: 12.5px;
    color: var(--ink-soft);
    font-weight: 500;
}
.metric-pill strong { color: var(--ink); font-weight: 700; margin-left: 4px; }

/* Insight panel */
.insight {
    background: linear-gradient(135deg, #ffffff 0%, #f5f7ff 100%);
    border-radius: 22px;
    padding: 26px 30px;
    box-shadow: var(--shadow);
    margin-top: 8px;
}
.insight h3 {
    margin: 0 0 8px 0;
    font-size: 18px;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: -0.01em;
}
.insight p {
    margin: 0;
    color: var(--ink-soft);
    font-size: 15px;
    line-height: 1.55;
}

/* Metrics strip */
.metric-strip-card {
    background: white;
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: var(--shadow);
    height: 100%;
}
.metric-strip-card .label {
    font-size: 11px;
    color: var(--ink-mute);
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-weight: 700;
}
.metric-strip-card .value {
    font-size: 24px;
    color: var(--ink);
    font-weight: 700;
    margin-top: 4px;
    letter-spacing: -0.02em;
}
.metric-strip-card .sub {
    font-size: 12px;
    color: var(--ink-mute);
    margin-top: 2px;
}

/* Buttons */
.stButton > button {
    border-radius: 12px !important;
    font-weight: 600 !important;
    border: 1px solid var(--line) !important;
    background: white !important;
    color: var(--ink) !important;
    padding: 0.55rem 1rem !important;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    border-color: var(--indigo) !important;
    color: var(--indigo) !important;
    background: var(--indigo-soft) !important;
}
.stButton > button[kind="primary"] {
    background: var(--indigo) !important;
    color: white !important;
    border: none !important;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25) !important;
}
.stButton > button[kind="primary"]:hover {
    background: #4338ca !important;
    color: white !important;
    transform: translateY(-1px);
}

/* Text input */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    border-radius: 12px !important;
    border: 1px solid var(--line) !important;
    padding: 14px 16px !important;
    font-size: 15px !important;
    background: white !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--indigo) !important;
    box-shadow: 0 0 0 3px var(--indigo-soft) !important;
}

/* Toggle */
.stToggle { padding: 6px 0; }

/* Audio player */
audio { width: 100%; }

/* Telephony notice */
.tel-notice {
    background: var(--amber-soft);
    color: var(--amber);
    border-radius: 12px;
    padding: 10px 14px;
    font-size: 13px;
    margin: 4px 0 8px 0;
    border: 1px solid #fde68a;
    display: flex; align-items: center; gap: 8px;
}

/* Subtle hint */
.hint {
    color: var(--ink-mute);
    font-size: 12.5px;
    margin: 6px 4px 0 4px;
}
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ------------------------------ Session state -----------------------------

if "text_input" not in st.session_state:
    st.session_state.text_input = "Hello sir, आपका order कल deliver हो जाएगा।"
if "results" not in st.session_state:
    st.session_state.results = None
if "sim_call" not in st.session_state:
    st.session_state.sim_call = False


EXAMPLES = [
    ("Hinglish delivery update", "Hello sir, आपका order कल deliver हो जाएगा।"),
    ("Hindi customer support",   "नमस्ते, मैं आपकी क्या सहायता कर सकता हूँ?"),
    ("Mixed-language announcement",
     "Please verify your OTP, यह केवल 5 minute के लिए valid है।"),
]


# ----------------------------------- Hero ---------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-text">
            <h1>Indian Telephony Voice AI Demo</h1>
            <p>See how voice AI behaves in real call conditions.</p>
        </div>
        <div class="hero-pills">
            <span class="pill pill-baseline">Baseline</span>
            <span class="pill pill-adapted">Adapted</span>
            <span class="pill pill-tel">Telephony Test</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------- Input card ----------------------------------

st.markdown('<div class="section-label">Try it yourself</div>', unsafe_allow_html=True)

with st.container(border=True):
    in_cols = st.columns([4, 1.2], gap="medium")
    with in_cols[0]:
        text = st.text_input(
            "Type code-switched Indian text",
            value=st.session_state.text_input,
            key="text_input",
            label_visibility="collapsed",
            placeholder="Type something in Hindi, English, or both…",
        )
    with in_cols[1]:
        generate = st.button(
            "Generate & Analyze",
            type="primary",
            use_container_width=True,
        )

    chip_cols = st.columns(3, gap="small")
    for i, (label, txt) in enumerate(EXAMPLES):
        with chip_cols[i]:
            if st.button(label, key=f"chip_{i}", use_container_width=True):
                st.session_state.text_input = txt
                st.rerun()


# ----------------------- Telephony toggle (above cards) -------------------

st.markdown('<div class="section-label">Comparison</div>', unsafe_allow_html=True)
toggle_cols = st.columns([3, 1.2])
with toggle_cols[1]:
    st.session_state.sim_call = st.toggle(
        "Simulate Call Quality",
        value=st.session_state.sim_call,
        help="Plays the telephony-distorted version more prominently.",
    )

if st.session_state.sim_call:
    st.markdown(
        '<div class="tel-notice">📞 The featured audio is degraded to mimic real phone-call conditions. '
        'Distortion happens <em>after</em> generation — it simulates the channel, not the model.</div>',
        unsafe_allow_html=True,
    )


# ------------------------- Trigger synthesis ------------------------------

if generate and text.strip():
    err = None
    with st.spinner("Synthesizing baseline and adapted voices…"):
        try:
            base, adapt, info = synthesize_pair(text)
            st.session_state.results = {
                "baseline": base,
                "adapted": adapt,
                "info": info,
                "text": text,
            }
        except Exception as e:
            err = str(e)
    if err:
        st.error(f"Couldn't synthesize: {err}")
    elif tts_load_error():
        st.info(
            "Live TTS models couldn't load in this environment, so the demo is "
            "showing precomputed audio for the closest matching example. "
            "The visualization and telephony simulation are still live."
        )


# ---------------------------- Render results ------------------------------

def _audio_block(label_text: str, path, *, highlight: bool):
    st.markdown(f'<div class="audio-label">{label_text}</div>', unsafe_allow_html=True)
    st.audio(str(path))
    if highlight:
        st.markdown(
            '<div class="hint">↑ This is what the listener actually hears over the phone line.</div>',
            unsafe_allow_html=True,
        )


def _metric_pills(metrics: dict, latency_s: float):
    pills_html = "".join([
        f'<span class="metric-pill">latency<strong>{latency_s:.2f}s</strong></span>',
        f'<span class="metric-pill">duration<strong>{metrics["duration_s"]:.2f}s</strong></span>',
        f'<span class="metric-pill">loudness<strong>{metrics["loudness_db"]:.1f} dB</strong></span>',
        f'<span class="metric-pill">silence<strong>{metrics["silence_ratio"]*100:.0f}%</strong></span>',
    ])
    st.markdown(f'<div class="metric-row">{pills_html}</div>', unsafe_allow_html=True)


def _render_card(variant, *, kind: str, sim_call: bool):
    """kind in {'baseline','adapted'}."""
    badge_class = "badge-baseline" if kind == "baseline" else "badge-adapted"
    accent_hex = "#4f46e5" if kind == "baseline" else "#0d9488"
    cmap = "magma" if kind == "baseline" else "viridis"
    title = "Baseline Voice" if kind == "baseline" else "Adapted Voice"
    description = (
        "The raw TTS model output — what the system produces straight out of the box."
        if kind == "baseline"
        else "Post-filtered output — tuned on Indian speech to survive real telephony channels."
    )
    foot = (
        "You're seeing the waveform (loudness over time) and the spectrogram "
        "(which frequencies are active). Both summarise the audio above."
    )
    badge_label = "BASELINE MODEL" if kind == "baseline" else "ADAPTED MODEL"

    with st.container(border=True):
        st.markdown(
            f'<span class="card-badge {badge_class}">{badge_label}</span>'
            f'<div class="card-title">{title}</div>'
            f'<div class="card-desc">{description}</div>',
            unsafe_allow_html=True,
        )

        primary_wav = variant.distorted_wav if sim_call else variant.clean_wav
        primary_path = variant.distorted_path if sim_call else variant.clean_path
        secondary_label = "Clean studio output" if sim_call else "Phone-line version"
        secondary_path = variant.clean_path if sim_call else variant.distorted_path
        primary_label = "Phone-line version" if sim_call else "Clean studio output"

        _audio_block(primary_label.upper(), primary_path, highlight=sim_call)
        _audio_block(secondary_label.upper(), secondary_path, highlight=False)

        # Plots reflect what is currently featured (matches the primary audio).
        st.markdown('<div class="plot-caption">Waveform — amplitude over time</div>', unsafe_allow_html=True)
        st.image(plot_waveform(primary_wav, variant.sample_rate, color=accent_hex), use_container_width=True)
        st.markdown('<div class="plot-caption">Mel-spectrogram — energy by frequency</div>', unsafe_allow_html=True)
        st.image(plot_spectrogram(primary_wav, variant.sample_rate, cmap=cmap), use_container_width=True)

        metrics = display_metrics(primary_wav, variant.sample_rate)
        _metric_pills(metrics, variant.latency_s)

        st.markdown(f'<div class="card-foot">{foot}</div>', unsafe_allow_html=True)


if st.session_state.results is None:
    st.markdown(
        '<div class="hint" style="text-align:center; padding: 32px 0 8px 0;">'
        '↑ Pick an example or type your own line and click <strong>Generate &amp; Analyze</strong> to see the comparison.'
        '</div>',
        unsafe_allow_html=True,
    )
else:
    r = st.session_state.results
    base = r["baseline"]
    adapt = r["adapted"]
    sim_call = st.session_state.sim_call

    card_cols = st.columns(2, gap="large")
    with card_cols[0]:
        _render_card(base, kind="baseline", sim_call=sim_call)
    with card_cols[1]:
        _render_card(adapt, kind="adapted", sim_call=sim_call)

    # ---------------------------- Insight panel ---------------------------
    bm = display_metrics(base.clean_wav, base.sample_rate)
    am = display_metrics(adapt.clean_wav, adapt.sample_rate)
    bdm = display_metrics(base.distorted_wav, base.sample_rate)
    adm = display_metrics(adapt.distorted_wav, adapt.sample_rate)
    insight_text = write_insight(bm, am, bdm, adm)

    st.markdown('<div class="section-label">What this means</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="insight"><h3>The takeaway</h3><p>{insight_text}</p></div>',
        unsafe_allow_html=True,
    )

    # ---------------------------- Metrics strip ---------------------------
    # Show the metrics for whichever variant the toggle currently features.
    featured_wav = adapt.distorted_wav if sim_call else adapt.clean_wav
    featured_metrics = display_metrics(featured_wav, adapt.sample_rate)
    featured_latency = adapt.latency_s
    strip_title = (
        "Adapted voice over a phone line" if sim_call else "Adapted voice — studio quality"
    )

    st.markdown('<div class="section-label">Key signal metrics — ' + strip_title + '</div>',
                unsafe_allow_html=True)
    strip = st.columns(4, gap="medium")
    pieces = [
        ("Latency", f"{featured_latency:.2f}s", "wall time to synthesize"),
        ("Duration", f"{featured_metrics['duration_s']:.2f}s", "length of the clip"),
        ("Loudness", f"{featured_metrics['loudness_db']:.1f} dB", "average level (dBFS)"),
        ("Silence ratio", f"{featured_metrics['silence_ratio']*100:.0f}%", "share of quiet frames"),
    ]
    for col, (label, val, sub) in zip(strip, pieces):
        with col:
            st.markdown(
                f'<div class="metric-strip-card">'
                f'<div class="label">{label}</div>'
                f'<div class="value">{val}</div>'
                f'<div class="sub">{sub}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
