from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SPOTIFY_DIR = DATA_DIR / "spotify"
LANDSCAPE_DIR = DATA_DIR / "landscape"
MODELS_DIR = DATA_DIR / "models"
SAMPLES_DIR = DATA_DIR / "samples"

MODEL_PATH = MODELS_DIR / "landscape_classifier.h5"
RECOMMENDER_PATH = MODELS_DIR / "song_cluster_pipeline.joblib"
CLASS_LABELS_PATH = MODELS_DIR / "class_labels.json"

IMAGE_SIZE = (224, 224)
NUM_RECOMMENDATIONS = 10

NUMBER_COLS = [
    "valence", "year", "acousticness", "danceability", "duration_ms", "energy",
    "explicit", "instrumentalness", "key", "liveness", "loudness", "mode",
    "popularity", "speechiness", "tempo",
]

KEYWORD_ASSOCIATIONS = {
    "Forest": [
        "If I Were King Of The Forest - Extended Version",
        "Into The Forest Of Wild Beasts",
    ],
    "Glacier": [
        "Glaciers of Ice (feat. Ghostface Killah & Masta Killa)",
        "Past Ice and Ice and Even More",
    ],
    "Desert": [
        "Desert Places",
        "Night On The Desert",
    ],
    "Coast": [
        "Pacific Coast Highway",
        "West Coast",
    ],
    "Mountain": [
        "Mountain Sound",
        "Mountain at My Gates",
    ],
}


def find_landscape_dirs(root: Path = LANDSCAPE_DIR) -> tuple[Path, Path]:
    candidates = [
        root / "Training Data",
        root / "Landscape Classification" / "Landscape Classification" / "Training Data",
        root / "Landscape Classification" / "Training Data",
    ]
    for train in candidates:
        val = train.parent / "Validation Data"
        if train.exists() and val.exists():
            return train, val
    return candidates[1], candidates[1].parent / "Validation Data"
