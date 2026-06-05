"""Ensure Spotify data and recommender artifacts exist."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.config import MODELS_DIR, RECOMMENDER_PATH, SPOTIFY_DIR


def ensure_spotify_data() -> None:
    csv_path = SPOTIFY_DIR / "data.csv"
    if csv_path.exists():
        return

    project_root = Path(__file__).resolve().parent.parent
    setup_script = project_root / "setup.py"
    if setup_script.exists():
        subprocess.run([sys.executable, str(setup_script)], check=True, cwd=project_root)


def ensure_recommender() -> None:
    if RECOMMENDER_PATH.exists():
        return
    from src.recommender import build_song_cluster_pipeline, load_spotify_data, save_recommender_artifacts

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_spotify_data()
    pipeline = build_song_cluster_pipeline(data)
    save_recommender_artifacts(data, pipeline)


def ensure_project_ready() -> None:
    ensure_spotify_data()
    ensure_recommender()
