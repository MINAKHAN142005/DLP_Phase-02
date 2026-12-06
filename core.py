"""Model-independent logic for the podcast emotion app (no Streamlit import, so it can be unit-tested)."""
import json
import re
import unicodedata

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["start_s", "transcript"]
DIACRITICS = re.compile(r"[ً-ٰٟۖ-ۭ]")
TOKEN_RE = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]+|[A-Za-z]+|\d+")


# --------------------------------------------------------------------------- text (identical to the notebook)
def clean_text(t) -> str:
    if not isinstance(t, str):
        return ""
    t = unicodedata.normalize("NFKC", t)
    return re.sub(r"\s+", " ", t).strip()


def tokenize(t: str) -> list:
    return [w.lower() for w in TOKEN_RE.findall(DIACRITICS.sub("", t))]


# --------------------------------------------------------------------------- input validation
def validate_csv(df: pd.DataFrame):
    """Returns (clean_df, errors, warnings). If errors is non-empty the file cannot be processed."""
    errors, warns = [], []
    if df is None or df.shape[1] == 0 or len(df) == 0:
        return None, ["The CSV file is empty."], warns
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, [f"Missing required column(s): {', '.join(missing)}. Found: {', '.join(df.columns)}."], warns

    n0 = len(df)
    df = df.dropna(how="all")
    if len(df) < n0:
        warns.append(f"Removed {n0 - len(df)} completely empty row(s).")

    ts = pd.to_numeric(df["start_s"], errors="coerce")
    bad_ts = ts.isna() | ~np.isfinite(ts.fillna(0)) | (ts < 0)
    if bad_ts.all():
        return None, ["Column 'start_s' contains no valid timestamps (expected non-negative numbers of seconds)."], warns
    if bad_ts.any():
        rows = (np.flatnonzero(bad_ts.values) + 2)[:10].tolist()      # +2: header row + 1-based numbering
        warns.append(f"Skipped {int(bad_ts.sum())} row(s) with an invalid 'start_s' (CSV lines {rows}{'...' if bad_ts.sum() > 10 else ''}).")
    df = df.loc[~bad_ts].copy()
    df["start_s"] = ts[~bad_ts].astype(float)

    df["transcript"] = df["transcript"].map(clean_text)
    empty = df["transcript"].str.len() == 0
    if empty.all():
        return None, ["All transcripts are empty - there is no text to classify."], warns
    if empty.any():
        warns.append(f"Skipped {int(empty.sum())} row(s) with an empty transcript.")
    df = df.loc[~empty]

    if not df["start_s"].is_monotonic_increasing:
        warns.append("Rows were not in time order - they have been sorted by 'start_s'.")
    df = df.sort_values("start_s", kind="stable").reset_index(drop=True)
    df.insert(0, "clip", np.arange(1, len(df) + 1))
    return df[["clip", "start_s", "transcript"]], errors, warns


# --------------------------------------------------------------------------- classifier (pure NumPy)
def load_classifier(npz_path: str, config_path: str):
    d = np.load(npz_path)
    layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(int(d["n_layers"]))]
    cfg = json.load(open(config_path, encoding="utf-8"))
    return dict(layers=layers, mu=d["mu"], sd=d["sd"]), cfg


def predict_proba(clf: dict, X: np.ndarray) -> np.ndarray:
    h = (X - clf["mu"]) / clf["sd"]
    for i, (W, b) in enumerate(clf["layers"]):
        h = h @ W.T + b
        if i < len(clf["layers"]) - 1:
            h = np.maximum(h, 0)
    h = h - h.max(1, keepdims=True)
    e = np.exp(h)
    return e / e.sum(1, keepdims=True)


# --------------------------------------------------------------------------- Word2Vec encoder (if selected)
class W2VEncoder:
    def __init__(self, npz_path):
        d = np.load(npz_path, allow_pickle=True)
        self.w2i = {w: i for i, w in enumerate(d["vocab"].tolist())}
        self.W = d["W"]

    def encode(self, texts, progress=None):
        X = np.zeros((len(texts), self.W.shape[1]), dtype=np.float32)
        for r, t in enumerate(texts):
            idx = [self.w2i[w] for w in tokenize(t) if w in self.w2i]
            if idx:
                X[r] = self.W[idx].mean(0)
            if progress:
                progress((r + 1) / len(texts))
        return X


# --------------------------------------------------------------------------- trend analysis
def fmt_time(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def trend_table(pred_df: pd.DataFrame, classes, bin_seconds=300) -> pd.DataFrame:
    """Share of each predicted emotion per 5-minute bin. Empty bins are kept (as NaN)."""
    b = (pred_df["start_s"] // bin_seconds).astype(int)
    ct = pd.crosstab(b, pred_df["predicted_emotion"]).reindex(columns=classes, fill_value=0)
    ct = ct.reindex(range(int(b.max()) + 1))                      # keep empty bins visible
    share = ct.div(ct.sum(1).replace(0, np.nan), axis=0)
    share.index = [f"{i * bin_seconds // 60}-{(i + 1) * bin_seconds // 60} min" for i in share.index]
    share.index.name = "time bin"
    return share
