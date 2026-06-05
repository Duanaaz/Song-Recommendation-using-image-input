"""Pre-build the song recommendation pipeline and save to disk."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.recommender import (
    build_song_cluster_pipeline,
    load_spotify_data,
    save_recommender_artifacts,
)


def main() -> None:
    print("Loading Spotify data...")
    data = load_spotify_data()
    print(f"  {len(data)} tracks loaded")

    print("Building cluster pipeline...")
    pipeline = build_song_cluster_pipeline(data)
    save_recommender_artifacts(data, pipeline)
    print("Saved recommender artifacts to data/models/")


if __name__ == "__main__":
    main()
