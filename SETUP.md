# Local Setup Guide

This project was originally written for **Google Colab**. These steps run it on your Windows machine.

## Prerequisites

- **Python 3.10+** (you have 3.10.9)
- **~5 GB disk space** (Spotify CSVs + landscape images + model)
- Optional: **NVIDIA GPU** for faster training (CPU works but is slow)

## Quick Start (already done for you)

```powershell
cd "c:\Users\khand\Desktop\projects for resume\Song-Recommendation-using-image-input"
pip install -r requirements.txt
python setup.py
python patch_notebook_local.py   # only needed if notebook is reset from git
```

Spotify CSV files are already in `data/spotify/`.

## Step 1 — Install dependencies

```powershell
pip install -r requirements.txt
```

## Step 2 — Download datasets

### Spotify data (required for recommendations)

Already downloaded by `setup.py` into `data/spotify/`:
- `data.csv`
- `data_by_genres.csv`
- `data_by_year.csv`

### Landscape images (required for image classification)

The notebook trains on landscape photos (Forest, Desert, Glacier, Mountain, Beach/Coast).

**Option A — Kaggle CLI (recommended)**

1. Create a free [Kaggle](https://www.kaggle.com) account.
2. Go to [Account → Create New Token](https://www.kaggle.com/settings) and download `kaggle.json`.
3. Place it at `%USERPROFILE%\.kaggle\kaggle.json`.
4. Run:

```powershell
python setup.py --download-landscape
```

5. After download, ensure folders look like:

```
data/landscape/
  Training Data/
    Forest/
    Desert/
    Glacier/
    Mountain/
    Coast/        (or Beach)
  Validation Data/
    ...
```

You may need to rename/move folders from the Kaggle zip to match this layout.

**Option B — Manual**

Download from [Landscape Recognition 12k Images](https://www.kaggle.com/datasets/utkarshsaxenadn/landscape-recognition-image-dataset-12k-images) and extract under `data/landscape/`.

## Step 3 — Spotify API credentials (optional)

Needed only when `find_song()` looks up tracks not already in `data.csv`.

1. Create an app at [Spotify Developer Dashboard](https://developer.spotify.com/dashboard).
2. Set environment variables:

```powershell
$env:SPOTIPY_CLIENT_ID = "your_client_id"
$env:SPOTIPY_CLIENT_SECRET = "your_client_secret"
```

## Step 4 — Run the notebook

```powershell
jupyter notebook Song_recommender_InceptionV3.ipynb
```

Or open the `.ipynb` file in **VS Code / Cursor** and run cells top to bottom.

### Cell order

| Cells | What they do |
|-------|----------------|
| 0 | Set local paths (`data/` folders) |
| 1 | Unzip landscape dataset (if you have a zip) |
| 2–6 | Load images, train **InceptionV3** (~20 epochs, slow on CPU) |
| 7–9 | Image prediction (see note below) |
| 10–23 | Load Spotify data, clustering, visualizations |
| 24–28 | Song recommendations by image label |

### Test image

Place a landscape photo at `data/samples/test.jpg` before running the prediction cells.

## Important notebook notes

1. **Colab-only code removed** — Cell 0 now sets Windows paths instead of mounting Google Drive.
2. **Cells 7–8 are inconsistent** — They reference a PyTorch ResNet model, but training in cell 6 uses TensorFlow InceptionV3. For prediction, either:
   - Skip cells 7–8 and load the saved Keras model in cell 6, or
   - Retrain using one framework only.
3. **Training takes time** — 20 epochs on ~12k images can take 1–3+ hours on CPU.
4. **Skip training** — If you obtain a pre-trained `model_inceptionv3.h5`, place it in `data/models/` and skip cells 2–7.

## Project structure

```
Song-Recommendation-using-image-input/
├── Song_recommender_InceptionV3.ipynb
├── requirements.txt
├── setup.py
├── patch_notebook_local.py
├── data/
│   ├── spotify/          # CSV datasets
│   ├── landscape/        # Training + validation images
│   ├── models/           # Saved .h5 / .pth models
│   └── samples/          # test.jpg for inference
└── SETUP.md
```

## Troubleshooting

| Error | Fix |
|-------|-----|
| `No module named 'google.colab'` | Run `python patch_notebook_local.py` |
| `FileNotFoundError` for CSVs | Run `python setup.py` |
| `Directory not found` for images | Download landscape dataset (Step 2) |
| `CUDA out of memory` | Lower `batch_size` in cell 6 from 64 to 16 |
| Spotify API errors | Set `SPOTIPY_CLIENT_ID` / `SPOTIPY_CLIENT_SECRET` |
