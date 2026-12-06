# Podcast Emotion Analyzer (Streamlit)

Predicts one of 12 emotions for every clip of a transcribed Urdu podcast episode and shows emotion trends in 5-minute bins.
The model is the best emotion classifier from our Phase 2 notebook, selected by validation Macro-F1 and evaluated on held-out human labels.

## Folder contents
```
app.py               Streamlit UI
core.py              validation, encoder helpers, NumPy classifier, trend logic
requirements.txt     CPU-only dependencies
.streamlit/config.toml
model/config.json    encoder name, class list, bin size   <- copied from the notebook's app_model/
model/classifier.npz trained classifier weights           <- copied from the notebook's app_model/
model/w2v_vectors.npz (only if the best model uses Word2Vec)
```
The XLM-RoBERTa weights (about 1.1 GB) are **not** stored in the repository. They are downloaded once from the Hugging Face Hub when the app first starts.

## Data rule
This repository contains **only code, configuration and trained weights**. No instructor data, transcripts, labels, audio or project CSVs.
`.gitignore` blocks `*.csv`, `*.pkl`, `*.rar` and `data/` so they cannot be committed by accident.

## Input format
CSV, UTF-8, with these columns:

| column | type | meaning |
|---|---|---|
| `start_s` | number ≥ 0 | clip start time in seconds |
| `transcript` | text | the clip's (Urdu) transcript |

Rows with invalid timestamps or empty transcripts are skipped with a warning. Unsorted rows are sorted by time.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
0. **Add the model files first:** copy `classifier.npz` and `config.json` from `MyDrive/DL_Phase2/app_model/` into the `model/` folder.
1. **Create the GitHub repository:** github.com → New repository → name it e.g. `podcast-emotion-app` → Public → Create.
2. **Upload the code and weights:** "Add file → Upload files", then drag in `app.py`, `core.py`, `requirements.txt`, `README.md`,
   `.gitignore`, the `.streamlit/` folder and the `model/` folder. Commit. (`classifier.npz` is a few MB, well under GitHub's 100 MB limit.)
3. **Connect Streamlit Cloud:** go to share.streamlit.io, sign in with GitHub, click **Create app** → "Deploy a public app from GitHub".
4. **Deploy:** choose the repository, branch `main`, main file `app.py`. Under *Advanced settings*, choose **Python 3.11**. Click **Deploy**.
   The first build installs CPU-only PyTorch and takes a few minutes. The first start then downloads XLM-R.
5. **Public URL:** shown at the top of the deployed app, e.g. `https://<name>.streamlit.app`. Put it in the report.
6. **Test:** upload `app_test_input/test_episode.csv` from your Drive. This is an episode from the *test split*, never used in training.
   **Do not commit this file**, because it contains transcripts. Check the table, download, trend graph and timeline, and take the screenshot for the report.

## Performance
- Models are loaded once per server via `st.cache_resource`.
- XLM-R runs on CPU in batches of 16 with sorted lengths. About 150 clips should take well under two minutes on the free tier.
  Measure it on the deployed app and report the real time shown in the success message.
