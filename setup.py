"""Download datasets and prepare local folders for the song recommender notebook."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
SPOTIFY_DIR = DATA_DIR / "spotify"
LANDSCAPE_DIR = DATA_DIR / "landscape"
MODELS_DIR = DATA_DIR / "models"
SAMPLES_DIR = DATA_DIR / "samples"

SPOTIFY_FILES = {
    "data_by_genres.csv": "https://raw.githubusercontent.com/AmolMavuduru/SpotifyRecommenderSystem/master/data/data_by_genres.csv",
    "data_by_year.csv": "https://raw.githubusercontent.com/AmolMavuduru/SpotifyRecommenderSystem/master/data/data_by_year.csv",
    "data.csv.zip": "https://raw.githubusercontent.com/AmolMavuduru/SpotifyRecommenderSystem/master/data/data.csv.zip",
}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  skip (exists): {dest.name}")
        return
    print(f"  downloading: {dest.name}")
    urllib.request.urlretrieve(url, dest)


def setup_spotify_data() -> None:
    print("\n[1/3] Spotify CSV datasets")
    SPOTIFY_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in SPOTIFY_FILES.items():
        download_file(url, SPOTIFY_DIR / name)

    zip_path = SPOTIFY_DIR / "data.csv.zip"
    csv_path = SPOTIFY_DIR / "data.csv"
    if not csv_path.exists() and zip_path.exists():
        print("  extracting: data.csv")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(SPOTIFY_DIR)


def setup_landscape_placeholder() -> None:
    print("\n[2/3] Landscape image dataset")
    LANDSCAPE_DIR.mkdir(parents=True, exist_ok=True)
    readme = LANDSCAPE_DIR / "README.txt"
    if not readme.exists():
        readme.write_text(
            "Place the landscape dataset here.\n\n"
            "Option A (recommended): Kaggle CLI\n"
            "  1. Create API token: https://www.kaggle.com/settings -> Create New Token\n"
            "  2. Save kaggle.json to %USERPROFILE%\\.kaggle\\kaggle.json\n"
            "  3. Run: python setup.py --download-landscape\n\n"
            "Option B: Manual download\n"
            "  Download from:\n"
            "  https://www.kaggle.com/datasets/utkarshsaxenadn/landscape-recognition-image-dataset-12k-images\n"
            "  Extract so training images live under:\n"
            "  data/landscape/Training Data/<class_name>/*.jpg\n"
            "  and validation images under:\n"
            "  data/landscape/Validation Data/<class_name>/*.jpg\n",
            encoding="utf-8",
        )
    print(f"  folder ready: {LANDSCAPE_DIR}")
    print("  action needed: download landscape images (see data/landscape/README.txt)")


def download_landscape_from_kaggle() -> None:
    print("\n[2/3] Downloading landscape dataset from Kaggle...")
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise SystemExit("Install kaggle first: pip install kaggle") from exc

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(
        "utkarshsaxenadn/landscape-recognition-image-dataset-12k-images",
        path=str(LANDSCAPE_DIR),
        unzip=True,
    )
    print("  download complete. You may need to rename folders to match the notebook paths.")


def setup_models_and_samples() -> None:
    print("\n[3/3] Models and sample images")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  models:  {MODELS_DIR}")
    print(f"  samples: {SAMPLES_DIR} (put a test landscape image here, e.g. test.jpg)")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Prepare local data for the song recommender project")
    parser.add_argument(
        "--download-landscape",
        action="store_true",
        help="Download landscape images from Kaggle (requires kaggle.json credentials)",
    )
    args = parser.parse_args()

    print(f"Project root: {PROJECT_ROOT}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    setup_spotify_data()
    if args.download_landscape:
        download_landscape_from_kaggle()
    else:
        setup_landscape_placeholder()
    setup_models_and_samples()

    print("\nDone.")
    print("Next steps:")
    print("  1. pip install -r requirements.txt")
    print("  2. python setup.py --download-landscape   (after configuring Kaggle API)")
    print("  3. Open Song_recommender_InceptionV3.ipynb and run all cells")


if __name__ == "__main__":
    main()
