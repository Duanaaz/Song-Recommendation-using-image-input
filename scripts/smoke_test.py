"""Smoke test for the Streamlit app backend."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bootstrap import ensure_project_ready
from src.recommender import load_spotify_data, load_recommender_pipeline, recommend_by_landscape


def main() -> None:
    ensure_project_ready()
    data = load_spotify_data()
    pipeline = load_recommender_pipeline()

    for label in ["Forest", "Coast", "Mountain", "Desert", "Glacier"]:
        recs = recommend_by_landscape(label, data, pipeline, n_songs=3)
        assert recs, f"No recommendations for {label}"
        print(f"{label}: OK ({len(recs)} songs)")

    print("All smoke tests passed.")


if __name__ == "__main__":
    main()
