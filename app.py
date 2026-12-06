"""Streamlit app: emotion prediction and trends for a transcribed Urdu podcast episode.
Run locally:  streamlit run app.py
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from core import W2VEncoder, fmt_time, load_classifier, predict_proba, trend_table, validate_csv

# Model files can live in model/ or right next to app.py - both work.
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model") if os.path.exists(os.path.join(HERE, "model", "classifier.npz")) else HERE

st.set_page_config(page_title="Podcast Emotion Analyzer", page_icon="🎀", layout="wide")

# --------------------------------------------------------------------------- look & feel
ROSE, DEEP, BLUSH, INK, MUTED = "#E75480", "#B8336A", "#FCE4EC", "#4A2C3A", "#9C7A8B"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Poppins:wght@300;400;500;600&display=swap');

html, body, [class*="css"], .stMarkdown, p, li, label, input, textarea, button {
    font-family: 'Poppins', sans-serif !important;
}
h1, h2, h3, .hero-title, .section-title { font-family: 'Playfair Display', serif !important; }

.stApp {
    background: radial-gradient(circle at 10% 0%, #FFE3EE 0%, transparent 40%),
                radial-gradient(circle at 95% 10%, #F8E1FF 0%, transparent 35%),
                #FFF6F9;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1250px; }

/* hero banner */
.hero {
    background: linear-gradient(120deg, #F7A1C4 0%, #E75480 55%, #B8336A 100%);
    border-radius: 26px; padding: 2.2rem 2.6rem; color: white;
    box-shadow: 0 18px 40px -18px rgba(184, 51, 106, .55);
    position: relative; overflow: hidden; margin-bottom: 1.6rem;
}
.hero:after {
    content: "✦  ✧  ✦"; position: absolute; right: 2.2rem; top: 1.4rem;
    font-size: 1.4rem; letter-spacing: .4rem; opacity: .55;
}
.hero-title { font-size: 2.6rem; font-weight: 700; margin: 0; line-height: 1.15; }
.hero-sub { font-weight: 300; font-size: 1.05rem; margin-top: .55rem; opacity: .95; max-width: 760px; }
.pill {
    display: inline-block; background: rgba(255,255,255,.22); border: 1px solid rgba(255,255,255,.45);
    padding: .25rem .8rem; border-radius: 999px; font-size: .78rem; margin: 1rem .4rem 0 0; letter-spacing: .02em;
}

/* cards */
.card {
    background: white; border-radius: 20px; padding: 1.3rem 1.5rem;
    border: 1px solid #F8D3E1; box-shadow: 0 10px 30px -20px rgba(184, 51, 106, .45);
}
.section-title { color: #B8336A; font-size: 1.45rem; font-weight: 700; margin: .2rem 0 .6rem 0; }
.hint { color: #9C7A8B; font-size: .9rem; }

/* metrics */
[data-testid="stMetric"] {
    background: white; border: 1px solid #F8D3E1; border-radius: 18px; padding: 1rem 1.2rem;
    box-shadow: 0 10px 26px -20px rgba(184, 51, 106, .5);
}
[data-testid="stMetricLabel"] p { color: #9C7A8B !important; font-size: .82rem !important; text-transform: uppercase; letter-spacing: .06em; }
[data-testid="stMetricValue"] { color: #B8336A !important; font-family: 'Playfair Display', serif !important; }

/* uploader */
[data-testid="stFileUploaderDropzone"] {
    background: #FFFFFF; border: 2px dashed #F2A7C3; border-radius: 20px;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: #E75480; background: #FFF0F6; }

/* buttons */
.stButton button, .stDownloadButton button {
    background: linear-gradient(120deg, #F28AB2, #E75480); color: white !important; border: none;
    border-radius: 999px; padding: .55rem 1.4rem; font-weight: 500;
    box-shadow: 0 8px 20px -10px rgba(231, 84, 128, .8); transition: transform .15s ease;
}
.stButton button:hover, .stDownloadButton button:hover { transform: translateY(-1px); color: white !important; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: .5rem; }
.stTabs [data-baseweb="tab"] {
    background: white; border: 1px solid #F8D3E1; border-radius: 999px; padding: .45rem 1.2rem; height: auto;
}
.stTabs [aria-selected="true"] { background: #E75480 !important; color: white !important; border-color: #E75480; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #FFE4EF 0%, #FBEAF5 100%); border-right: 1px solid #F8D3E1; }
[data-testid="stSidebar"] h2 { color: #B8336A; }

/* alerts & tables */
[data-testid="stAlert"] { border-radius: 16px; }
[data-testid="stDataFrame"] { border-radius: 16px; overflow: hidden; border: 1px solid #F8D3E1; }
.stProgress > div > div > div > div { background: linear-gradient(90deg, #F7A1C4, #E75480); }

.footer { text-align: center; color: #9C7A8B; font-size: .82rem; margin-top: 2.5rem; }
</style>
""", unsafe_allow_html=True)

# Feminine but distinguishable colours, one per emotion
EMO_COLORS = {
    "neutral": "#CDB4C6", "anger": "#D7263D", "happy": "#FF8FAB", "hopeful": "#FFB5A7",
    "sad": "#8E7DBE", "sarcastic": "#B5838D", "contempt": "#6D597A", "excited": "#FF4D8D",
    "surprise": "#F4A261", "sympathetic": "#E5989B", "disgust": "#84A98C", "fear": "#4D648D",
}
EMO_ICONS = {
    "neutral": "😐", "anger": "😠", "happy": "😊", "hopeful": "🌷", "sad": "😢", "sarcastic": "😏",
    "contempt": "😒", "excited": "🤩", "surprise": "😮", "sympathetic": "🤍", "disgust": "🤢", "fear": "😨",
}
EXTRA = ["#F06292", "#BA68C8", "#FFAB91", "#A1887F", "#90A4AE"]

plt.rcParams.update({
    "font.family": "sans-serif", "axes.edgecolor": "#E8C4D3", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": DEEP, "axes.titleweight": "bold",
    "figure.facecolor": "white", "axes.facecolor": "white", "grid.color": "#F6DCE7",
    "axes.spines.top": False, "axes.spines.right": False,
})


def color_for(c, i=0):
    return EMO_COLORS.get(c, EXTRA[i % len(EXTRA)])


def card_title(text, hint=None):
    st.markdown(f'<div class="section-title">{text}</div>' + (f'<div class="hint">{hint}</div>' if hint else ""),
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- cached model loading (runs once per server)
@st.cache_resource(show_spinner="Loading classifier...")
def get_classifier():
    return load_classifier(os.path.join(MODEL_DIR, "classifier.npz"), os.path.join(MODEL_DIR, "config.json"))


@st.cache_resource(show_spinner="Loading text encoder (first start can take a minute)...")
def get_encoder(cfg_items):
    cfg = dict(cfg_items)
    if cfg["encoder"] == "w2v":
        return W2VEncoder(os.path.join(MODEL_DIR, "w2v_vectors.npz"))
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tok = AutoTokenizer.from_pretrained(cfg["xlmr_name"])
    model = AutoModel.from_pretrained(cfg["xlmr_name"]).eval()
    return (tok, model, int(cfg.get("max_length", 256)))


def embed(encoder, texts, progress):
    if isinstance(encoder, W2VEncoder):
        return encoder.encode(texts, progress)
    import torch
    tok, model, max_len = encoder
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    order = np.argsort([-len(t) for t in texts]); bs = 16
    with torch.inference_mode():
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            out[idx] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).numpy()     # masked mean pooling, as in training
            progress(min(1.0, (i + bs) / len(order)))
    return out


@st.cache_data(show_spinner=False, max_entries=5)
def predict_texts(texts, classes, _encoder, _clf, _progress=None):
    """Embeds and classifies once per uploaded file, so clicking widgets does not re-embed the episode."""
    t0 = time.time()
    X = embed(_encoder, list(texts), _progress or (lambda p: None))
    P = predict_proba(_clf, X)
    return P, time.time() - t0


# --------------------------------------------------------------------------- hero
st.markdown("""
<div class="hero">
  <div class="hero-title">🎀 Podcast Emotion Analyzer</div>
  <div class="hero-sub">Upload a transcribed Urdu podcast episode and see the emotion of every clip,
  and how the mood changes across the episode.</div>
  <span class="pill">💗 12 emotions</span><span class="pill">🕰️ 5-minute trends</span><span class="pill">🌸 XLM-RoBERTa</span>
</div>
""", unsafe_allow_html=True)

if not os.path.exists(os.path.join(MODEL_DIR, "classifier.npz")):
    st.error("Model files not found. Upload `classifier.npz` and `config.json` (from the notebook's `app_model/` "
             "folder) next to `app.py` or into a `model/` folder.")
    st.stop()
clf, cfg = get_classifier()
CLASSES = cfg["classes"]

with st.sidebar:
    st.markdown("## 🌸 About the model")
    st.markdown(f"**Encoder** · {cfg['encoder']} ({cfg.get('xlmr_name', 'Word2Vec SGNS')})")
    st.markdown(f"**Classifier** · {cfg['classifier']}")
    st.markdown(f"**Emotions** · {len(CLASSES)}")
    if "test_macro_f1_mean" in cfg:
        st.markdown("---")
        a, b = st.columns(2)
        a.metric("Macro-F1", f"{cfg['test_macro_f1_mean']:.3f}")
        b.metric("UAR", f"{cfg['test_uar_mean']:.3f}")
        st.caption("Held-out test episodes, scored against human labels.")
    st.markdown("---")
    st.markdown("### 💌 CSV format")
    st.markdown("`start_s` · clip start in seconds  \n`transcript` · the clip's Urdu text")
    st.markdown("---")
    st.markdown("### 🎨 Emotion palette")
    st.markdown(" ".join(
        f'<span style="display:inline-block;margin:2px 4px 2px 0;padding:2px 10px;border-radius:999px;'
        f'background:{color_for(c, i)}22;border:1px solid {color_for(c, i)};font-size:.78rem;color:{INK}">'
        f'{EMO_ICONS.get(c, "✨")} {c}</span>' for i, c in enumerate(CLASSES)), unsafe_allow_html=True)

# --------------------------------------------------------------------------- upload
card_title("Upload your episode", "A CSV file with the columns start_s and transcript.")
up = st.file_uploader("Upload episode CSV", type=["csv"], label_visibility="collapsed")
if up is None:
    st.info("🌷 Waiting for your CSV. Drop it in the box above to begin.")
    st.markdown('<div class="footer">Made with 💗 · Deep Learning Project, Phase 2 · 23F-0576 & 23F-0618</div>',
                unsafe_allow_html=True)
    st.stop()

try:
    raw = pd.read_csv(up, encoding="utf-8")
except UnicodeDecodeError:
    up.seek(0); raw = pd.read_csv(up, encoding="utf-8-sig")
except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
    st.error(f"Could not read the file as CSV: {e}"); st.stop()

df, errors, warns = validate_csv(raw)
for e in errors: st.error(e)
if errors: st.stop()
for w in warns: st.warning(w)

encoder = get_encoder(tuple(sorted((k, v) for k, v in cfg.items() if isinstance(v, (str, int, float)))))
status = st.empty(); bar = st.progress(0.0)
status.markdown("✨ Reading the transcripts and predicting emotions...")
P, elapsed = predict_texts(tuple(df.transcript.tolist()), tuple(CLASSES), encoder, clf,
                          lambda p: bar.progress(float(p)))
df["predicted_emotion"] = np.array(CLASSES, dtype=object)[P.argmax(1)]
df["confidence"] = P.max(1).round(3)
bar.empty(); status.success(f"💖 Done! {len(df)} clips analysed in {elapsed:.1f} s.")

# --------------------------------------------------------------------------- summary metrics
top = df.predicted_emotion.value_counts()
non_neutral = top.drop("neutral", errors="ignore")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Clips", f"{len(df)}")
m2.metric("Episode length", fmt_time(df.start_s.max()))
m3.metric("Top emotion", f"{EMO_ICONS.get(top.index[0], '✨')} {top.index[0]}")
m4.metric("Top non-neutral", f"{EMO_ICONS.get(non_neutral.index[0], '✨')} {non_neutral.index[0]}" if len(non_neutral) else "-")
st.write("")

share = trend_table(df, CLASSES, cfg.get("bin_seconds", 300))
present = [c for c in CLASSES if share[c].fillna(0).sum() > 0]

tab_a, tab_b, tab_c = st.tabs(["🌸  Predictions", "📈  Emotion trends", "🕰️  Timeline"])

# ---- Output A: prediction table
with tab_a:
    card_title("Predictions per clip", "Every clip with its predicted emotion and how confident the model is.")
    show = df.assign(start_time=df.start_s.map(fmt_time))[["clip", "start_time", "start_s", "transcript", "predicted_emotion", "confidence"]]
    view = show.assign(predicted_emotion=show.predicted_emotion.map(lambda c: f"{EMO_ICONS.get(c, '✨')} {c}"))
    st.dataframe(view, use_container_width=True, height=420, hide_index=True,
                 column_config={
                     "clip": st.column_config.NumberColumn("Clip", width="small"),
                     "start_time": st.column_config.TextColumn("Time", width="small"),
                     "start_s": st.column_config.NumberColumn("Start (s)", format="%.1f", width="small"),
                     "transcript": st.column_config.TextColumn("Transcript", width="large"),
                     "predicted_emotion": st.column_config.TextColumn("Emotion"),
                     "confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
                 })
    st.download_button("💾 Download predictions (CSV)", show.to_csv(index=False).encode("utf-8-sig"),
                       file_name="emotion_predictions.csv", mime="text/csv")

# ---- Output B: 5-minute trend + overall distribution
with tab_b:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        card_title("Emotion share per 5-minute bin", "What share of the clips in each 5-minute window has each emotion.")
        exclude_neutral = st.toggle("Hide 'neutral' so the other emotions are easier to see", value=False)
        cols = [c for c in present if not (exclude_neutral and c == "neutral")]
        fig, ax = plt.subplots(figsize=(10, 4.6))
        x = np.arange(len(share))
        for i, c in enumerate(cols):
            ax.plot(x, share[c].values, marker="o", ms=4, lw=2.2, label=c, color=color_for(c, i))
        ax.set_xticks(x); ax.set_xticklabels(share.index, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("share of clips in bin"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.8)
        ax.legend(fontsize=8, ncol=2, loc="upper right", frameon=False)
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        with st.expander("🔎 Show trend table"):
            st.dataframe(share.round(3), use_container_width=True)
    with c2:
        card_title("Overall mix", "How many clips have each emotion.")
        dist = df.predicted_emotion.value_counts().reindex(present).fillna(0).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(6, 4.6))
        bars = ax.barh(dist.index, dist.values, color=[color_for(c, i) for i, c in enumerate(dist.index)], height=0.65)
        ax.bar_label(bars, padding=3, fontsize=8, color=MUTED); ax.invert_yaxis()
        ax.set_xlabel("clips"); ax.grid(axis="x", alpha=0.8); ax.set_axisbelow(True)
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)

# ---- Output C: per-clip timeline
with tab_c:
    card_title("Emotion timeline", "One dot per clip. Bigger dots mean the model is more confident.")
    fig, ax = plt.subplots(figsize=(14, 0.48 * len(present) + 1.6))
    ypos = {c: i for i, c in enumerate(present)}
    for i, c in enumerate(present):
        m = df.predicted_emotion == c
        ax.scatter(df.start_s[m] / 60, [ypos[c]] * m.sum(), s=60 * df.confidence[m] + 12,
                   color=color_for(c, i), alpha=0.85, edgecolors="white", linewidths=0.8)
    ax.set_yticks(range(len(present))); ax.set_yticklabels(present); ax.set_xlabel("minute of episode")
    ax.grid(axis="x", alpha=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)

st.markdown('<div class="footer">Made with 💗 · Deep Learning Project, Phase 2 · 23F-0576 & 23F-0618</div>',
            unsafe_allow_html=True)
