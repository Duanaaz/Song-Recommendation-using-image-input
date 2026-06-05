# Song Recommendation from Image Input

Upload a landscape photo → classify the scene → get personalized song recommendations powered by Spotify audio features and K-Means clustering.

## Quick start (Streamlit app)

```powershell
# 1. Install dependencies
pip install -r requirements-app.txt

# 2. Download Spotify dataset (~30 MB)
python setup.py

# 3. (Optional) Pre-train image classifier — otherwise trains on first image upload
python scripts/train_model.py --epochs 3

# 4. Run the app
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

## Project structure

```
├── app.py                      # Streamlit web UI
├── src/
│   ├── config.py               # Paths and constants
│   ├── image_classifier.py     # MobileNetV2 landscape classifier
│   ├── recommender.py          # Song recommendation engine
│   └── bootstrap.py            # Auto-setup on first run
├── scripts/
│   ├── train_model.py          # Train image classifier
│   └── build_recommender.py    # Pre-build recommendation pipeline
├── data/
│   ├── spotify/                # Song CSV datasets (from setup.py)
│   ├── landscape/              # Training images (from Kaggle)
│   └── models/                 # Saved model + pipeline
├── setup.py                    # Download Spotify data
└── Song_recommender_InceptionV3.ipynb  # Original research notebook
```

## Deploy to Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect the repo, set **Main file path** to `app.py`
4. Use `requirements-app.txt` as the requirements file
5. Add secrets (optional): `SPOTIPY_CLIENT_ID`, `SPOTIPY_CLIENT_SECRET`

**Note:** For cloud deploy, run `python setup.py` locally and commit `data/spotify/` OR add a deploy hook to download data on startup (the app auto-runs setup if CSVs are missing).

## Manual tasks (one-time)

| Task | Command |
|------|---------|
| Download Spotify CSVs | `python setup.py` |
| Download landscape images | `python setup.py --download-landscape` (needs Kaggle API) |
| Train classifier | `python scripts/train_model.py --epochs 3` |
| Pre-build recommender | `python scripts/build_recommender.py` |

## How it works

1. **Image classification** — MobileNetV2 fine-tuned on 5 landscape classes: Coast, Desert, Forest, Glacier, Mountain
2. **Seed songs** — Each landscape maps to curated seed tracks in the Spotify dataset
3. **Recommendations** — Cosine similarity over audio features (valence, energy, tempo, etc.) within K-Means clusters

## Original notebook

See `Song_recommender_InceptionV3.ipynb` and `SETUP.md` for the Colab-origin research workflow.
