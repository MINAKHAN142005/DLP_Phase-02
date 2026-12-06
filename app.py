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

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
st.set_page_config(page_title="Podcast Emotion Analyzer", page_icon="🎙️", layout="wide")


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
    """Embeds and classifies once per uploaded file. Streamlit re-runs the script on every click
    (e.g. the 'hide neutral' checkbox); this cache stops those re-runs from re-embedding the episode.
    Arguments starting with '_' are not hashed."""
    t0 = time.time()
    X = embed(_encoder, list(texts), _progress or (lambda p: None))
    P = predict_proba(_clf, X)
    return P, time.time() - t0


# --------------------------------------------------------------------------- UI
st.title("🎙️ Podcast Emotion Analyzer")
st.markdown("Upload a transcribed **Urdu podcast episode** as a CSV with the columns `start_s` (clip start in seconds) and "
            "`transcript`. The app predicts an emotion for every clip and shows how emotions change over the episode.")

if not os.path.exists(os.path.join(MODEL_DIR, "classifier.npz")):
    st.error("Model files not found in `model/`. Copy `classifier.npz` and `config.json` from the notebook's `app_model/` folder.")
    st.stop()
clf, cfg = get_classifier()
CLASSES = cfg["classes"]
with st.sidebar:
    st.header("Model")
    st.write(f"**Encoder:** {cfg['encoder']} ({cfg.get('xlmr_name', 'Word2Vec SGNS')})")
    st.write(f"**Classifier:** {cfg['classifier']}  •  {len(CLASSES)} emotions")
    if "test_macro_f1_mean" in cfg:
        st.write(f"**Held-out test:** macro-F1 {cfg['test_macro_f1_mean']:.3f}, UAR {cfg['test_uar_mean']:.3f}")
    st.caption("Evaluated against human labels on episodes never seen in training.")

up = st.file_uploader("Upload episode CSV", type=["csv"])
if up is None:
    st.info("Waiting for a CSV file. Required columns: `start_s`, `transcript`.")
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
st.success(f"File accepted: {len(df)} clips, {fmt_time(df.start_s.max())} long.")

encoder = get_encoder(tuple(sorted((k, v) for k, v in cfg.items() if isinstance(v, (str, int, float)))))
status = st.empty(); bar = st.progress(0.0)
status.write("Generating embeddings and predicting emotions...")
P, elapsed = predict_texts(tuple(df.transcript.tolist()), tuple(CLASSES), encoder, clf,
                          lambda p: bar.progress(float(p)))
df["predicted_emotion"] = np.array(CLASSES, dtype=object)[P.argmax(1)]
df["confidence"] = P.max(1).round(3)
bar.progress(1.0); status.success(f"Done: {len(df)} clips in {elapsed:.1f} s (embedding + prediction).")

# ---- Output A: prediction table
st.subheader("A. Predictions per clip")
show = df.assign(start_time=df.start_s.map(fmt_time))[["clip", "start_time", "start_s", "transcript", "predicted_emotion", "confidence"]]
st.dataframe(show, use_container_width=True, height=380, hide_index=True)
st.download_button("⬇️ Download predictions (CSV)", show.to_csv(index=False).encode("utf-8-sig"),
                   file_name="emotion_predictions.csv", mime="text/csv")

palette = dict(zip(CLASSES, plt.cm.tab20(np.linspace(0, 1, 20))[: len(CLASSES)]))
c1, c2 = st.columns([3, 2])

# ---- Output B: 5-minute trend
with c1:
    st.subheader("B. Emotion share per 5-minute bin")
    share = trend_table(df, CLASSES, cfg.get("bin_seconds", 300))
    present = [c for c in CLASSES if share[c].fillna(0).sum() > 0]
    exclude_neutral = st.checkbox("Hide 'neutral' (makes other emotions easier to see)", value=False)
    cols = [c for c in present if not (exclude_neutral and c == "neutral")]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(share))
    for c in cols:
        ax.plot(x, share[c].values, marker="o", ms=3, lw=1.8, label=c, color=palette[c])
    ax.set_xticks(x); ax.set_xticklabels(share.index, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("share of clips in bin"); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper right"); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with st.expander("Show trend table"):
        st.dataframe(share.round(3), use_container_width=True)

with c2:
    st.subheader("Overall distribution")
    dist = df.predicted_emotion.value_counts().reindex(present).fillna(0)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(dist.index, dist.values, color=[palette[c] for c in dist.index]); ax.invert_yaxis()
    ax.set_xlabel("clips"); fig.tight_layout(); st.pyplot(fig); plt.close(fig)

# ---- Output C: per-clip timeline
st.subheader("C. Emotion timeline (one marker per clip)")
fig, ax = plt.subplots(figsize=(14, 0.45 * len(present) + 1.5))
ypos = {c: i for i, c in enumerate(present)}
for c in present:
    m = df.predicted_emotion == c
    ax.scatter(df.start_s[m] / 60, [ypos[c]] * m.sum(), s=40 * df.confidence[m] + 10, color=palette[c], alpha=0.85)
ax.set_yticks(range(len(present))); ax.set_yticklabels(present); ax.set_xlabel("minute of episode")
ax.grid(axis="x", alpha=0.3); ax.set_title("Marker size = model confidence"); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
