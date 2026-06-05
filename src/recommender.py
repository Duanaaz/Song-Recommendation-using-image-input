from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLASS_LABELS_PATH,
    KEYWORD_ASSOCIATIONS,
    MODELS_DIR,
    NUMBER_COLS,
    RECOMMENDER_PATH,
    SPOTIFY_DIR,
)


def load_spotify_data() -> pd.DataFrame:
    csv_path = SPOTIFY_DIR / "data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Spotify data not found at {csv_path}. Run: python setup.py"
        )
    return pd.read_csv(csv_path)


def build_song_cluster_pipeline(data: pd.DataFrame) -> Pipeline:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=20, n_init=10, random_state=42)),
    ])
    pipeline.fit(data[NUMBER_COLS])
    return pipeline


def save_recommender_artifacts(
    data: pd.DataFrame,
    pipeline: Pipeline,
    class_labels: list[str] | None = None,
) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, RECOMMENDER_PATH)
    if class_labels:
        CLASS_LABELS_PATH.write_text(json.dumps(class_labels), encoding="utf-8")


def load_recommender_pipeline() -> Pipeline:
    if not RECOMMENDER_PATH.exists():
        data = load_spotify_data()
        pipeline = build_song_cluster_pipeline(data)
        save_recommender_artifacts(data, pipeline)
    return joblib.load(RECOMMENDER_PATH)


def _flatten_dict_list(dict_list: list[dict]) -> dict:
    flattened: dict = defaultdict(list)
    for key in dict_list[0].keys():
        flattened[key] = []
    for item in dict_list:
        for key, value in item.items():
            flattened[key].append(value)
    return flattened


def get_seed_songs(keyword: str, data: pd.DataFrame) -> list[dict]:
    if keyword not in KEYWORD_ASSOCIATIONS:
        return []

    seeds = []
    for song_name in KEYWORD_ASSOCIATIONS[keyword]:
        matches = data[data["name"] == song_name]
        if matches.empty:
            continue
        seeds.append({"name": song_name, "year": int(matches.iloc[0]["year"])})
    return seeds


def recommend_songs(
    song_list: list[dict],
    data: pd.DataFrame,
    pipeline: Pipeline,
    n_songs: int = 10,
) -> list[dict]:
    if not song_list:
        return []

    song_dict = _flatten_dict_list(song_list)
    vectors = []
    for song in song_list:
        match = data[
            (data["name"] == song["name"]) & (data["year"] == song["year"])
        ]
        if match.empty:
            continue
        vectors.append(match.iloc[0][NUMBER_COLS].values)

    if not vectors:
        return []

    song_center = np.mean(np.array(vectors), axis=0)
    scaler = pipeline.named_steps["scaler"]
    feature_frame = data[NUMBER_COLS]
    scaled_data = scaler.transform(feature_frame)
    center_frame = pd.DataFrame([song_center], columns=NUMBER_COLS)
    scaled_center = scaler.transform(center_frame)
    distances = cdist(scaled_center, scaled_data, "cosine")
    indices = list(np.argsort(distances)[:, :n_songs][0])

    rec_songs = data.iloc[indices]
    rec_songs = rec_songs[~rec_songs["name"].isin(song_dict["name"])]
    return rec_songs[["name", "year", "artists"]].head(n_songs).to_dict(orient="records")


def recommend_by_landscape(
    landscape_label: str,
    data: pd.DataFrame,
    pipeline: Pipeline,
    n_songs: int = 10,
) -> list[dict]:
    seeds = get_seed_songs(landscape_label, data)
    if not seeds:
        return []
    return recommend_songs(seeds, data, pipeline, n_songs=n_songs)
