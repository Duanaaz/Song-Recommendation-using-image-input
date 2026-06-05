"""Patch the Colab notebook for local Windows execution."""

import json
from pathlib import Path

NOTEBOOK = Path(__file__).parent / "Song_recommender_InceptionV3.ipynb"

LOCAL_CONFIG = '''from pathlib import Path

# Local project paths (run this cell first)
PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data").exists() and (PROJECT_ROOT.parent / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

DATA_DIR = PROJECT_ROOT / "data"
SPOTIFY_DIR = DATA_DIR / "spotify"
LANDSCAPE_DIR = DATA_DIR / "landscape"
MODELS_DIR = DATA_DIR / "models"
SAMPLES_DIR = DATA_DIR / "samples"

TRAIN_DIR = LANDSCAPE_DIR / "Training Data"
VAL_DIR = LANDSCAPE_DIR / "Validation Data"

print("Project root:", PROJECT_ROOT)
print("Spotify data:", SPOTIFY_DIR)
print("Landscape data:", LANDSCAPE_DIR)
'''

UNZIP_CELL = '''import zipfile
from pathlib import Path

# Only needed if you have archive_dataset.zip in data/landscape/
zip_path = LANDSCAPE_DIR / "archive_dataset.zip"
if zip_path.exists():
    print("Extracting landscape dataset...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(LANDSCAPE_DIR)
else:
    print("No archive_dataset.zip found. Ensure Training Data/ and Validation Data/ exist under data/landscape/")
    print("Run: python setup.py --download-landscape")
'''

REPLACEMENTS = {
    "/content/dataset/Landscape Classification/Landscape Classification/Training Data": "TRAIN_DIR",
    "/content/dataset/Landscape Classification/Landscape Classification/Validation Data": "VAL_DIR",
    '"/content/drive/MyDrive/data.csv"': "str(SPOTIFY_DIR / 'data.csv')",
    "'/content/drive/MyDrive/data_by_genres.csv'": "str(SPOTIFY_DIR / 'data_by_genres.csv')",
    "'/content/drive/MyDrive/data_by_year.csv'": "str(SPOTIFY_DIR / 'data_by_year.csv')",
    '"/content/drive/MyDrive/model_inceptionv3.h5"': "str(MODELS_DIR / 'model_inceptionv3.h5')",
    '"/content/drive/MyDrive/resnet50_model.pth"': "str(MODELS_DIR / 'resnet50_model.pth')",
    '"/content/drive/MyDrive/aman.jpg"': "str(SAMPLES_DIR / 'test.jpg')",
    "!unzip \"/content/drive/MyDrive/archive_dataset.zip\" -d \"/content/dataset\"": "# see unzip cell above",
    "os.listdir('/content/dataset/Landscape Classification/Landscape Classification/Training Data')": "os.listdir(TRAIN_DIR) if TRAIN_DIR.exists() else []",
    "train_dir = '/content/dataset/Landscape Classification/Landscape Classification/Training Data'": "train_dir = str(TRAIN_DIR)",
    "validation_dir = '/content/dataset/Landscape Classification/Landscape Classification/Validation Data'": "validation_dir = str(VAL_DIR)",
    'dataset_path = "/content/dataset/Landscape Classification/Landscape Classification/Training Data"': "dataset_path = str(TRAIN_DIR)",
    'dataset_val_path = "/content/dataset/Landscape Classification/Landscape Classification/Validation Data"': "dataset_val_path = str(VAL_DIR)",
}


def patch_source(source: str) -> str:
    for old, new in REPLACEMENTS.items():
        source = source.replace(old, new)
    source = source.replace("!pip install spotipy\n", "")
    source = source.replace("!pip install spotipy", "")
    return source


def main() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = nb["cells"]

    # Replace Colab drive mount cells with local config
    cells[0]["source"] = [LOCAL_CONFIG]
    cells[0]["outputs"] = []
    cells[0]["execution_count"] = None

    cells[1]["source"] = [UNZIP_CELL]
    cells[1]["outputs"] = []
    cells[1]["execution_count"] = None

    # Remove duplicate Colab mount in cell 10
    if "google.colab" in "".join(cells[10].get("source", [])):
        cells[10]["source"] = ["# (Colab drive mount removed for local execution — paths set in cell 0)\n"]
        cells[10]["outputs"] = []
        cells[10]["execution_count"] = None

    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        cell["source"] = [patch_source(src)]

    # Add device definition before prediction cell if missing
    for i, cell in enumerate(cells):
        src = "".join(cell.get("source", []))
        if "input_tensor = input_tensor.to(device)" in src and "device =" not in src:
            cell["source"] = [
                "import torch\n"
                "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
                "print('Using device:', device)\n\n"
            ] + cell["source"]

    # Use env vars for Spotify credentials instead of hardcoded keys
    for cell in cells:
        src = "".join(cell.get("source", []))
        if "client_id = '8cd4598f" in src:
            cell["source"] = ["""import os
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
from collections import defaultdict

client_id = os.environ.get("SPOTIPY_CLIENT_ID", "")
client_secret = os.environ.get("SPOTIPY_CLIENT_SECRET", "")

if not client_id or not client_secret:
    print("WARNING: Set SPOTIPY_CLIENT_ID and SPOTIPY_CLIENT_SECRET environment variables.")
    print("Create an app at https://developer.spotify.com/dashboard")
else:
    sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials(
        client_id=client_id, client_secret=client_secret))

def find_song(name, year):
    song_data = defaultdict()
    results = sp.search(q='track: {} year: {}'.format(name, year), limit=1)
    if results['tracks']['items'] == []:
        return None

    results = results['tracks']['items'][0]
    track_id = results['id']

    try:
        audio_features = sp.audio_features(track_id)[0]
    except spotipy.exceptions.SpotifyException as e:
        print(f"Error fetching audio features for track {track_id}: {e}")
        return None

    song_data['name'] = [name]
    song_data['year'] = [year]
    song_data['explicit'] = [int(results['explicit'])]
    song_data['duration_ms'] = [results['duration_ms']]
    song_data['popularity'] = [results['popularity']]

    for key, value in audio_features.items():
        song_data[key] = value

    return pd.DataFrame(song_data)
"""]

    NOTEBOOK.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Patched: {NOTEBOOK}")


if __name__ == "__main__":
    main()
