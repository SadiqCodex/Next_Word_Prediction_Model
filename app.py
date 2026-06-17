"""
AI Next Word & Sentence Predictor
Professional LSTM-Powered Writing Assistant
Built with Streamlit — Production-Grade UI
"""

import streamlit as st
import streamlit.components.v1 as components
import pickle
import numpy as np
import time
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="AI Next Word Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD MODEL RESOURCES (cached — loaded once)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading AI model...")
def load_resources():
    model = load_model("quote_lstm_model.h5")
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)
    return model, tokenizer, max_len

model, tokenizer, max_len = load_resources()
VOCAB_SIZE = len(tokenizer.word_index) + 1

# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def predict_next(text, top_k=5, temperature=1.0):
    """Return top-k next-word predictions with probabilities."""
    text = text.strip().lower()
    if not text:
        return []
    seq = tokenizer.texts_to_sequences([text])[0]
    if not seq:
        return []
    seq = pad_sequences([seq], maxlen=max_len - 1, padding='pre')
    preds = model.predict(seq, verbose=0)[0]
    if temperature != 1.0:
        preds = np.log(np.clip(preds, 1e-10, 1.0)) / max(temperature, 0.01)
        preds = np.exp(preds) / np.sum(np.exp(preds))
    top_idx = np.argsort(preds)[-top_k:][::-1]
    idx_to_word = {v: k for k, v in tokenizer.word_index.items()}
    return [
        {"word": idx_to_word.get(int(i), ""), "prob": float(preds[i])}
        for i in top_idx if int(i) in idx_to_word
    ]


def generate_sentence(text, n_words=10, temperature=0.8):
    """Extend text into a full sentence completion."""
    current = text.strip()
    for _ in range(n_words):
        preds = predict_next(current, top_k=1, temperature=temperature)
        if not preds:
            break
        w = preds[0]["word"]
        if w in ('.', '!', '?'):
            current += w
            break
        current += " " + w
    return current


def generate_suggestions(text, top_k=5, temperature=1.0, ext_len=8):
    """Generate multiple diverse sentence completions."""
    base = text.strip()
    if not base:
        return []
    preds = predict_next(base, top_k=top_k * 2, temperature=temperature)
    results, seen = [], set()
    for p in preds:
        if len(results) >= top_k:
            break
        ext = generate_sentence(base + " " + p["word"], n_words=ext_len, temperature=0.75)
        key = ext.strip().lower()
        if key not in seen:
            seen.add(key)
            results.append(ext)
    return results

# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def fmt_num(n):
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)

# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS — Light Premium Theme
# ═══════════════════════════════════════════════════════════════════════════════

def inject_css():
    st.markdown("""
<style>
/* ── Reset & Base ─────────────────────────────────────────────────────── */
.block-container {
    padding: 1.5rem 2.5rem 2rem 2.5rem !important;
    max-width: 1400px !important;
}
h1, h2, h3, h4, h5, h6 {
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    letter-spacing: -0.01em;
}
p, span, div, label {
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}

/* ── Sidebar ──────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
    border-right: 1px solid #e2e8f0;
}
section[data-testid="stSidebar"] .stMarkdown p {
    color: #475569;
}

/* ── Gradient Title ───────────────────────────────────────────────────── */
.hero-title {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 35%, #2563eb 70%, #06b6d4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.4rem;
    font-weight: 800;
    line-height: 1.15;
    margin-bottom: 0.6rem;
    letter-spacing: -0.025em;
}
.hero-subtitle {
    color: #64748b;
    font-size: 1.02rem;
    font-weight: 400;
    line-height: 1.5;
    max-width: 700px;
}

/* ── Mode Pill Switcher ──────────────────────────────────────────────── */
.mode-pill-wrap {
    display: flex;
    justify-content: center;
    margin: 1.6rem 0 1.2rem 0;
}
.mode-pill-container {
    display: inline-flex;
    background: #f1f5f9;
    border-radius: 14px;
    padding: 5px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 4px rgba(15,23,42,0.06);
}
.mode-pill {
    padding: 10px 28px;
    border-radius: 10px;
    font-size: 0.88rem;
    font-weight: 600;
    cursor: default;
    transition: all 0.22s ease;
    color: #64748b;
    white-space: nowrap;
}
.mode-pill.active {
    background: #ffffff;
    color: #4f46e5;
    box-shadow: 0 2px 10px rgba(79,70,229,0.14), 0 1px 3px rgba(0,0,0,0.06);
}

/* ── Stats Bar ────────────────────────────────────────────────────────── */
.stats-bar {
    display: flex;
    gap: 12px;
    justify-content: center;
    flex-wrap: wrap;
    margin-bottom: 1.4rem;
}
.stat-chip {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 10px 20px;
    text-align: center;
    min-width: 130px;
    box-shadow: 0 1px 4px rgba(15,23,42,0.05);
    transition: box-shadow 0.2s;
}
.stat-chip:hover { box-shadow: 0 4px 14px rgba(15,23,42,0.10); }
.stat-chip-label {
    color: #94a3b8;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 3px;
}
.stat-chip-value {
    color: #1e293b;
    font-size: 1.05rem;
    font-weight: 800;
}
.stat-chip-accent {
    color: #4f46e5;
    font-size: 0.82rem;
    font-weight: 700;
}

/* ── Ghost Text / Autocomplete Overlay ────────────────────────────────── */
.ghost-editor {
    background: #ffffff;
    border: 2px solid #c7d2fe;
    border-radius: 14px;
    padding: 1.15rem 1.4rem;
    font-size: 1rem;
    line-height: 1.85;
    color: #1e293b;
    min-height: 130px;
    box-shadow: 0 0 0 4px rgba(99,102,241,0.07), 0 2px 8px rgba(99,102,241,0.08);
    font-family: 'Inter', 'Segoe UI', sans-serif;
    margin-top: 0.5rem;
    word-wrap: break-word;
    white-space: pre-wrap;
}
.ghost-text {
    color: #a5b4fc;
    font-style: italic;
    pointer-events: none;
    user-select: none;
}
.accept-hint {
    display: inline-block;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 1px 7px;
    font-size: 0.72rem;
    color: #475569;
    margin-left: 8px;
    font-weight: 700;
    font-family: 'SF Mono', 'Cascadia Code', monospace;
    vertical-align: middle;
}

/* ── Suggestion Cards ─────────────────────────────────────────────────── */
.suggest-section-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 0.7rem;
    display: flex;
    align-items: center;
    gap: 8px;
}
.suggest-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 13px 18px;
    margin-bottom: 9px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    cursor: pointer;
    transition: all 0.2s ease;
    display: flex;
    align-items: center;
    gap: 12px;
}
.suggest-card:hover {
    border-color: #818cf8;
    background: #fafafe;
    box-shadow: 0 3px 14px rgba(99,102,241,0.13);
    transform: translateY(-1px);
}

/* ── Empty State ──────────────────────────────────────────────────────── */
.empty-state {
    background: linear-gradient(135deg, #fafaff 0%, #f8fafc 100%);
    border: 2px dashed #c7d2fe;
    border-radius: 18px;
    padding: 3.5rem 2rem;
    text-align: center;
}
.empty-state-icon { font-size: 3.8rem; margin-bottom: 1rem; }
.empty-state-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 0.4rem;
}
.empty-state-sub { color: #64748b; font-size: 0.92rem; }

/* ── Editor Stats Row ─────────────────────────────────────────────────── */
.editor-count {
    font-size: 0.78rem;
    color: #94a3b8;
    font-weight: 500;
}

/* ── Tips Card ────────────────────────────────────────────────────────── */
.tips-card {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-radius: 12px;
    padding: 13px 16px;
    margin-top: 0.5rem;
}
.tips-title {
    font-size: 0.78rem;
    font-weight: 700;
    color: #92400e;
    margin-bottom: 8px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.tip-line {
    color: #78350f;
    font-size: 0.8rem;
    margin-bottom: 5px;
    line-height: 1.45;
}

/* ── Analytics Cards ──────────────────────────────────────────────────── */
.analytics-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 22px 20px;
    text-align: center;
    box-shadow: 0 2px 8px rgba(15,23,42,0.06);
    transition: all 0.22s ease;
}
.analytics-card:hover {
    box-shadow: 0 8px 24px rgba(15,23,42,0.10);
    transform: translateY(-3px);
}
.analytics-icon { font-size: 1.9rem; margin-bottom: 8px; }
.analytics-label {
    font-size: 0.7rem;
    color: #94a3b8;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 4px;
}
.analytics-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #1e293b;
    line-height: 1.2;
}
.analytics-sub { font-size: 0.75rem; color: #64748b; margin-top: 2px; }

/* ── Footer ───────────────────────────────────────────────────────────── */
.app-footer {
    text-align: center;
    padding: 2.2rem 0 0.8rem 0;
    border-top: 1px solid #e2e8f0;
    margin-top: 2.5rem;
}
.footer-author { font-size: 0.92rem; color: #475569; font-weight: 600; }
.footer-tagline { font-size: 0.78rem; color: #94a3b8; margin-top: 4px; }

/* ── Sidebar Cards ────────────────────────────────────────────────────── */
.sidebar-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 13px 15px;
    margin-bottom: 9px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05);
}
.sidebar-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid #f1f5f9;
}
.sidebar-row:last-child { border-bottom: none; }
.sidebar-k { font-size: 0.78rem; color: #64748b; font-weight: 500; }
.sidebar-v { font-size: 0.8rem; font-weight: 700; color: #1e293b; }

/* ── Section Label ────────────────────────────────────────────────────── */
.section-label {
    font-size: 0.72rem;
    font-weight: 700;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    margin-bottom: 0.6rem;
}

/* ── Divider ──────────────────────────────────────────────────────────── */
.hr-thin { border: none; height: 1px; background: #e2e8f0; margin: 1.2rem 0; }

/* ── Hide default Streamlit footer ────────────────────────────────────── */
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# SESSION STATE — Initialisation
# ═══════════════════════════════════════════════════════════════════════════════
#
# Architecture note:
#   _editor_val   → the canonical text value (safe to mutate any time)
#   _editor_key   → an integer used as a dynamic widget key; incrementing it
#                    forces Streamlit to create a fresh text_area widget,
#                    which is the only reliable way to programmatically change
#                    the displayed text.
#   _ghost        → single-word ghost prediction (completion mode)
#   _suggestions  → list of sentence suggestions (suggestion mode)
#   _pending_*    → flags consumed at the TOP of the next script run, before
#                    any widget is instantiated, to safely mutate state.
# ═══════════════════════════════════════════════════════════════════════════════

_DEFAULTS = {
    '_editor_val':   "",
    '_editor_key':   0,
    '_ghost':        "",
    '_suggestions':  [],
    '_predictions':  [],
    'mode':          'completion',
    'top_k':         5,
    'temperature':   1.0,
    'pred_len':      8,
    'auto_predict':  True,
    'show_probs':    False,
    '_pending_accept':  False,
    '_pending_insert':  None,
    '_pending_clear':   False,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ═══════════════════════════════════════════════════════════════════════════════
# PENDING ACTION PROCESSOR  (runs BEFORE any widget is created)
# ═══════════════════════════════════════════════════════════════════════════════
# This is the ONLY place where _editor_val is mutated in response to button
# clicks (accept, insert, clear).  Because it executes at the very top of the
# script run, no widget with key `editor_<n>` exists yet, so there is no
# "cannot be modified after instantiation" conflict.
# ═══════════════════════════════════════════════════════════════════════════════

if st.session_state.get('_pending_accept'):
    ghost = st.session_state.get('_ghost', '')
    if ghost:
        cur = st.session_state['_editor_val'].rstrip()
        st.session_state['_editor_val'] = cur + ' ' + ghost
    st.session_state['_ghost'] = ''
    st.session_state['_predictions'] = []
    st.session_state['_editor_key'] += 1
    st.session_state['_pending_accept'] = False
    # immediately predict after accept
    _ek_tmp = f"editor_{st.session_state['_editor_key'] - 1}"
    text_tmp = st.session_state['_editor_val'].strip()
    if text_tmp and st.session_state.get('auto_predict', True):
        preds_tmp = predict_next(text_tmp, top_k=1, temperature=st.session_state.get('temperature', 1.0))
        st.session_state['_ghost'] = preds_tmp[0]['word'] if preds_tmp else ''

if st.session_state.get('_pending_insert') is not None:
    sug_text = st.session_state['_pending_insert']
    cur = st.session_state['_editor_val'].rstrip()
    sep = ' ' if cur else ''
    st.session_state['_editor_val'] = (cur + sep + sug_text.strip()) if cur else sug_text.strip()
    st.session_state['_ghost'] = ''
    st.session_state['_suggestions'] = []
    st.session_state['_editor_key'] += 1
    st.session_state['_pending_insert'] = None

if st.session_state.get('_pending_clear'):
    st.session_state['_editor_val'] = ''
    st.session_state['_ghost'] = ''
    st.session_state['_suggestions'] = []
    st.session_state['_predictions'] = []
    st.session_state['_editor_key'] += 1
    st.session_state['_pending_clear'] = False

# ═══════════════════════════════════════════════════════════════════════════════
# CALLBACK FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def _on_editor_change():
    """Fired automatically when the text area value changes (on_change).

    At this point Streamlit has already written the new text into
    st.session_state[<current _ek>].  We read it, update _editor_val for
    the rest of THIS script run, and compute predictions.

    We NEVER write to st.session_state[<current _ek>] here — that would
    trigger the "cannot be modified after instantiation" error.
    """
    _ek = f"editor_{st.session_state['_editor_key']}"
    text = st.session_state.get(_ek, '').strip()
    # Sync the canonical value for stats / rendering in this run
    st.session_state['_editor_val'] = st.session_state.get(_ek, '')

    if not text:
        st.session_state['_ghost'] = ''
        st.session_state['_predictions'] = []
        st.session_state['_suggestions'] = []
        return

    if not st.session_state.get('auto_predict', True):
        return

    mode = st.session_state.get('mode', 'completion')
    top_k = st.session_state.get('top_k', 5)
    temp  = st.session_state.get('temperature', 1.0)
    plen  = st.session_state.get('pred_len', 8)

    if mode == 'completion':
        preds = predict_next(text, top_k=1, temperature=temp)
        st.session_state['_ghost'] = preds[0]['word'] if preds else ''
    else:
        st.session_state['_suggestions'] = generate_suggestions(
            text, top_k=top_k, temperature=temp, ext_len=plen
        )


def _accept_prediction():
    """Button callback — sets a flag processed at the top of the next run."""
    st.session_state['_pending_accept'] = True


def _insert_suggestion(text):
    """Button callback — sets a flag processed at the top of the next run."""
    st.session_state['_pending_insert'] = text


def _clear_editor():
    """Button callback — sets a flag processed at the top of the next run."""
    st.session_state['_pending_clear'] = True


# ═══════════════════════════════════════════════════════════════════════════════
# INJECT STYLES
# ═══════════════════════════════════════════════════════════════════════════════

inject_css()

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

total_params = int(model.count_params())

with st.sidebar:
    st.markdown("#### 🧠 Model Information")
    st.markdown(f"""
<div class="sidebar-card">
  <div class="sidebar-row"><span class="sidebar-k">Model Type</span><span class="sidebar-v">LSTM Neural Network</span></div>
  <div class="sidebar-row"><span class="sidebar-k">Vocabulary Size</span><span class="sidebar-v">{VOCAB_SIZE:,}</span></div>
  <div class="sidebar-row"><span class="sidebar-k">Total Parameters</span><span class="sidebar-v">{fmt_num(total_params)}</span></div>
  <div class="sidebar-row"><span class="sidebar-k">Max Sequence</span><span class="sidebar-v">{max_len}</span></div>
  <div class="sidebar-row"><span class="sidebar-k">Embedding Dim</span><span class="sidebar-v">50</span></div>
  <div class="sidebar-row"><span class="sidebar-k">LSTM Units</span><span class="sidebar-v">128</span></div>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### ⚙️ Prediction Settings")

    st.session_state['top_k'] = st.slider(
        "Top K Predictions", 1, 10, st.session_state['top_k'], key='sl_topk'
    )
    st.session_state['temperature'] = st.slider(
        "Temperature", 0.1, 2.0, st.session_state['temperature'], 0.1,
        help="Lower = more focused · Higher = more creative", key='sl_temp'
    )
    st.session_state['pred_len'] = st.slider(
        "Prediction Length (words)", 3, 20, st.session_state['pred_len'], key='sl_plen'
    )

    st.markdown("---")
    st.markdown("#### 🔧 Advanced")
    st.session_state['show_probs'] = st.toggle("Show Probabilities", st.session_state['show_probs'])
    st.session_state['auto_predict'] = st.toggle(
        "Auto Predict", st.session_state['auto_predict'],
        help="Predict automatically as you type"
    )

    with st.expander("ℹ️ About This Model"):
        st.markdown("""
This LSTM model was trained on a curated dataset of inspirational quotes.

**Architecture:**
- `Embedding(8978 → 50)`
- `LSTM(128 units)`
- `Dense(8978, softmax)`

All inference runs **locally** — no external API calls.
        """)

    st.markdown("---")
    st.markdown("#### 💡 Tips")
    tips_mode = (
        "Type your text, then press **Enter** or click outside the box to see ghost-text predictions."
        if st.session_state['mode'] == 'completion'
        else "Type your text, then press **Enter** or click outside to see AI sentence suggestions."
    )
    st.markdown(f"""
<div class="tips-card">
  <div class="tips-title">Quick Tips</div>
  <div class="tip-line">📝 {tips_mode}</div>
  <div class="tip-line">⌨️ Use <b>↑ ↓</b> arrow keys to navigate suggestions.</div>
  <div class="tip-line">🎯 Lower <b>Temperature</b> for focused predictions.</div>
  <div class="tip-line">🔢 Raise <b>Top K</b> to see more diverse options.</div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# HEADER / HERO
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div style="text-align:center; padding: 0.8rem 0 0.2rem 0;">
  <div style="font-size:3rem; margin-bottom:0.2rem;">🧠</div>
  <div class="hero-title">AI Next Word &amp; Sentence Predictor</div>
  <div class="hero-subtitle">
    Predict words, complete sentences, and write faster using a locally trained LSTM language model.
  </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# MODE SWITCHER (pill buttons)
# ═══════════════════════════════════════════════════════════════════════════════

mc1, mc2, mc3 = st.columns([3, 4, 3])
with mc2:
    pill_cls_a = "mode-pill active" if st.session_state['mode'] == 'completion' else "mode-pill"
    pill_cls_b = "mode-pill active" if st.session_state['mode'] == 'suggestion' else "mode-pill"
    st.markdown(f"""
<div class="mode-pill-wrap">
  <div class="mode-pill-container">
    <div class="{pill_cls_a}">⚡ Auto Completion</div>
    <div class="{pill_cls_b}">💬 Auto Suggestion</div>
  </div>
</div>
""", unsafe_allow_html=True)
    bc1, bc2 = st.columns(2)
    with bc1:
        if st.button("⚡ Auto Completion", use_container_width=True,
                      type="primary" if st.session_state['mode'] == 'completion' else "secondary"):
            st.session_state['mode'] = 'completion'
            st.session_state['_ghost'] = ''
            st.session_state['_suggestions'] = []
            st.rerun()
    with bc2:
        if st.button("💬 Auto Suggestion", use_container_width=True,
                      type="primary" if st.session_state['mode'] == 'suggestion' else "secondary"):
            st.session_state['mode'] = 'suggestion'
            st.session_state['_ghost'] = ''
            st.session_state['_predictions'] = []
            st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# LIVE STATS BAR
# ═══════════════════════════════════════════════════════════════════════════════

mode_label = "Auto Completion" if st.session_state['mode'] == 'completion' else "Auto Suggestion"
mode_sub   = "VS Code Style"    if st.session_state['mode'] == 'completion' else "Dropdown Style"

st.markdown(f"""
<div class="stats-bar">
  <div class="stat-chip">
    <div class="stat-chip-label">Vocabulary</div>
    <div class="stat-chip-value">{VOCAB_SIZE:,}</div>
  </div>
  <div class="stat-chip">
    <div class="stat-chip-label">Parameters</div>
    <div class="stat-chip-value">{fmt_num(total_params)}</div>
  </div>
  <div class="stat-chip">
    <div class="stat-chip-label">Pred. Speed</div>
    <div class="stat-chip-value">~50ms</div>
  </div>
  <div class="stat-chip">
    <div class="stat-chip-label">Mode</div>
    <div class="stat-chip-accent">{mode_label}</div>
    <div style="font-size:0.7rem;color:#94a3b8;margin-top:1px;">{mode_sub}</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# TEXT EDITOR
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-label">✍️ WRITING EDITOR</div>', unsafe_allow_html=True)

# Dynamic widget key — incrementing it forces a fresh widget with the new _editor_val
_ek = f"editor_{st.session_state['_editor_key']}"

user_input = st.text_area(
    label="Editor",
    value=st.session_state['_editor_val'],
    height=160,
    placeholder="Start typing here... e.g. 'The future of AI will'",
    key=_ek,
    on_change=_on_editor_change,
    label_visibility="collapsed",
)

# Real-time: rerun on every keystroke so predictions update without clicking outside
_live_val = st.session_state.get(_ek, '')
if _live_val != st.session_state.get('_last_live_val', _live_val):
    st.session_state['_last_live_val'] = _live_val
    st.rerun()
st.session_state['_last_live_val'] = _live_val

# Editor stats row
_cur = st.session_state.get('_editor_val', '').strip()
_wc = len(_cur.split()) if _cur else 0
_cc = len(_cur)

sc1, _spacer, sc3 = st.columns([2, 4, 2])
with sc1:
    st.markdown(
        f'<div class="editor-count">Words: <b>{_wc}</b> &nbsp;|&nbsp; Characters: <b>{_cc}</b></div>',
        unsafe_allow_html=True,
    )
with sc3:
    btn_c1, btn_c2, _ = st.columns([1, 1, 1])
    with btn_c1:
        st.button("🗑️ Clear", key='btn_clear', on_click=_clear_editor, use_container_width=True)
    with btn_c2:
        if st.button("📋 Copy", key='btn_copy', use_container_width=True):
            if _cur:
                st.toast("Text copied!", icon="✅")

# Manual predict button (visible only when auto-predict is off)
if not st.session_state.get('auto_predict', True) and _cur:
    if st.button("🔮 Predict Now", type="primary", use_container_width=True):
        _on_editor_change()
        st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════

if _cur:

    # ── Mode 1: Auto Completion (ghost text) ─────────────────────────────
    if st.session_state['mode'] == 'completion':
        ghost = st.session_state.get('_ghost', '')
        if ghost:
            display_text = _cur.rstrip()
            st.markdown(f"""
<div class="ghost-editor">{display_text} <span class="ghost-text">{ghost}</span><span class="accept-hint">TAB ↹</span></div>
""", unsafe_allow_html=True)

            ac1, ac2, ac3 = st.columns([1.5, 3, 1.5])
            with ac2:
                st.button(
                    "✅ Accept Prediction  (Tab / Enter)",
                    key='btn_accept',
                    on_click=_accept_prediction,
                    use_container_width=True,
                    type="primary",
                )

            # Show probability if enabled
            if st.session_state.get('show_probs', False):
                _p = predict_next(_cur, top_k=1, temperature=st.session_state['temperature'])
                if _p:
                    st.caption(f"Confidence: **{_p[0]['prob']:.2%}**")
        else:
            st.markdown("""
<div class="empty-state" style="padding:1.8rem;">
  <div style="font-size:1.6rem;margin-bottom:0.4rem;">⏳</div>
  <div style="color:#64748b;font-size:0.92rem;">
    Type at least one word to see predictions.
  </div>
</div>
""", unsafe_allow_html=True)

    # ── Mode 2: Auto Suggestion (dropdown cards) ─────────────────────────
    else:
        suggestions = st.session_state.get('_suggestions', [])
        if suggestions:
            st.markdown(f"""
<div class="suggest-section-title">
  <span>💡</span>
  <span>AI Suggestions</span>
  <span style="background:#eef2ff;color:#4f46e5;font-size:0.7rem;padding:2px 9px;
               border-radius:20px;font-weight:700;margin-left:4px;">
    {len(suggestions)} options
  </span>
  <span style="font-size:0.75rem;color:#94a3b8;font-weight:400;margin-left:auto;">
    Click to insert · ↑↓ to navigate · Enter to select
  </span>
</div>
""", unsafe_allow_html=True)
            for idx, sug in enumerate(suggestions, 1):
                st.button(
                    sug,
                    key=f'sug_{idx}',
                    on_click=_insert_suggestion,
                    args=(sug,),
                    use_container_width=True,
                )
        else:
            st.markdown("""
<div class="empty-state" style="padding:1.8rem;">
  <div style="font-size:1.6rem;margin-bottom:0.4rem;">⏳</div>
  <div style="color:#64748b;font-size:0.92rem;">
    Type at least one word to generate suggestions.
  </div>
</div>
""", unsafe_allow_html=True)

else:
    # ── Empty State ──────────────────────────────────────────────────────
    st.markdown("""
<div class="empty-state">
  <div class="empty-state-icon">✨</div>
  <div class="empty-state-title">Start Typing to See AI Predictions</div>
  <div class="empty-state-sub">
    Write a few words and the LSTM model will predict what comes next.<br>
    Switch between <b>Auto Completion</b> and <b>Auto Suggestion</b> modes above.
  </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# ANALYTICS DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="hr-thin"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-label">📊 MODEL ANALYTICS</div>', unsafe_allow_html=True)

ac1, ac2, ac3, ac4 = st.columns(4)

with ac1:
    st.markdown(f"""
<div class="analytics-card">
  <div class="analytics-icon">📚</div>
  <div class="analytics-label">Vocabulary Size</div>
  <div class="analytics-value">{VOCAB_SIZE:,}</div>
  <div class="analytics-sub">unique words</div>
</div>
""", unsafe_allow_html=True)

with ac2:
    st.markdown(f"""
<div class="analytics-card">
  <div class="analytics-icon">🧮</div>
  <div class="analytics-label">Model Parameters</div>
  <div class="analytics-value">{fmt_num(total_params)}</div>
  <div class="analytics-sub">trainable weights</div>
</div>
""", unsafe_allow_html=True)

with ac3:
    st.markdown("""
<div class="analytics-card">
  <div class="analytics-icon">⚡</div>
  <div class="analytics-label">Prediction Speed</div>
  <div class="analytics-value">~50ms</div>
  <div class="analytics-sub">per inference</div>
</div>
""", unsafe_allow_html=True)

with ac4:
    st.markdown(f"""
<div class="analytics-card">
  <div class="analytics-icon">🎯</div>
  <div class="analytics-label">Current Mode</div>
  <div class="analytics-value" style="font-size:1.15rem;color:#4f46e5;">{mode_label}</div>
  <div class="analytics-sub">{mode_sub}</div>
</div>
""", unsafe_allow_html=True)

# ── Model Architecture Info ──────────────────────────────────────────────────
st.markdown('<div style="margin-top:1rem;"></div>', unsafe_allow_html=True)
ic1, ic2, ic3 = st.columns(3)

with ic1:
    st.markdown("""
<div class="analytics-card">
  <div class="analytics-icon">🔗</div>
  <div class="analytics-label">Embedding Layer</div>
  <div class="analytics-value" style="font-size:1.2rem;">8978 → 50</div>
  <div class="analytics-sub">word vectors</div>
</div>
""", unsafe_allow_html=True)

with ic2:
    st.markdown("""
<div class="analytics-card">
  <div class="analytics-icon">🔄</div>
  <div class="analytics-label">LSTM Layer</div>
  <div class="analytics-value" style="font-size:1.2rem;">128 units</div>
  <div class="analytics-sub">recurrent units</div>
</div>
""", unsafe_allow_html=True)

with ic3:
    st.markdown(f"""
<div class="analytics-card">
  <div class="analytics-icon">📤</div>
  <div class="analytics-label">Output Layer</div>
  <div class="analytics-value" style="font-size:1.2rem;">{VOCAB_SIZE:,}</div>
  <div class="analytics-sub">softmax probabilities</div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="app-footer">
  <div class="footer-author">Built with ❤️ by <strong>Sadik Rangrej</strong></div>
  <div class="footer-tagline">LSTM-Powered Next Word Prediction System &nbsp;·&nbsp; 100% Local Inference &nbsp;·&nbsp; No External APIs</div>
</div>
""", unsafe_allow_html=True)
