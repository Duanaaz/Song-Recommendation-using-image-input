"""Streamlit app: upload a landscape photo, get song recommendations."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bootstrap import ensure_project_ready
from src.config import KEYWORD_ASSOCIATIONS, MODEL_PATH, NUM_RECOMMENDATIONS
from src.image_classifier import load_model, predict_landscape
from src.recommender import (
    load_recommender_pipeline,
    load_spotify_data,
    recommend_by_landscape,
)

st.set_page_config(
    page_title="Landscape Song Recommender",
    page_icon="🎵",
    layout="wide",
)

MOOD_HINTS = {
    "Coast": "Relaxed, breezy, ocean-side vibes",
    "Desert": "Warm, sparse, expansive soundscapes",
    "Forest": "Organic, calm, nature-inspired tracks",
    "Glacier": "Cool, atmospheric, ethereal moods",
    "Mountain": "Epic, uplifting, adventurous energy",
}


@st.cache_resource(show_spinner="Loading recommendation engine...")
def get_recommender():
    data = load_spotify_data()
    pipeline = load_recommender_pipeline()
    return data, pipeline


@st.cache_resource(show_spinner="Loading image classifier...")
def get_classifier():
    return load_model()


def main() -> None:
    st.title("Landscape Song Recommender")
    st.markdown(
        "Upload a landscape photo and get Spotify-style song recommendations "
        "matched to the scene's mood."
    )

    try:
        ensure_project_ready()
    except Exception as exc:
        st.error(f"Setup failed: {exc}")
        st.code("python setup.py", language="bash")
        return

    col_upload, col_info = st.columns([2, 1])

    with col_info:
        st.subheader("How it works")
        st.markdown(
            "1. **Classify** your image (Coast, Desert, Forest, Glacier, Mountain)\n"
            "2. **Match** seed songs for that landscape\n"
            "3. **Recommend** similar tracks using audio features + clustering"
        )
        st.divider()
        st.caption("Supported landscapes")
        for label, hint in MOOD_HINTS.items():
            st.markdown(f"**{label}** — {hint}")

    with col_upload:
        uploaded = st.file_uploader(
            "Upload a landscape image",
            type=["jpg", "jpeg", "png", "webp"],
        )
        manual_label = st.selectbox(
            "Or pick a landscape manually (skip classification)",
            ["Auto-detect from image"] + list(KEYWORD_ASSOCIATIONS.keys()),
        )
        n_recs = st.slider("Number of recommendations", 5, 20, NUM_RECOMMENDATIONS)

    if uploaded is None and manual_label == "Auto-detect from image":
        st.info("Upload an image or select a landscape manually to get started.")
        _show_status_sidebar()
        return

    try:
        data, pipeline = get_recommender()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.code("python setup.py", language="bash")
        return

    image = None
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")

    result_col, rec_col = st.columns([1, 1])

    with result_col:
        if image is not None:
            st.image(image, caption="Your image", use_container_width=True)

        if manual_label != "Auto-detect from image":
            landscape = manual_label
            confidence = {landscape: 1.0}
            st.success(f"Selected landscape: **{landscape}**")
        else:
            if image is None:
                st.warning("Upload an image for auto-detection.")
                return
            with st.spinner("Classifying landscape..."):
                model = get_classifier()
                landscape, confidence = predict_landscape(model, image)
            st.success(f"Detected landscape: **{landscape}**")
            st.caption(MOOD_HINTS.get(landscape, ""))

            conf_df = pd.DataFrame(
                {"Landscape": list(confidence.keys()), "Confidence": list(confidence.values())}
            ).sort_values("Confidence", ascending=False)
            conf_df["Confidence"] = conf_df["Confidence"].apply(lambda x: f"{x:.1%}")
            st.dataframe(conf_df, hide_index=True, use_container_width=True)

    with rec_col:
        st.subheader("Recommended songs")
        with st.spinner("Finding songs..."):
            recommendations = recommend_by_landscape(
                landscape, data, pipeline, n_songs=n_recs
            )

        if not recommendations:
            st.warning(f"No recommendations found for **{landscape}**.")
            return

        for i, song in enumerate(recommendations, 1):
            artists = song.get("artists", "Unknown")
            st.markdown(
                f"**{i}. {song['name']}** ({song['year']})  \n"
                f"<span style='color:gray'>{artists}</span>",
                unsafe_allow_html=True,
            )

    _show_status_sidebar()


def _show_status_sidebar() -> None:
    with st.sidebar:
        st.header("Project status")
        spotify_ok = (ROOT / "data" / "spotify" / "data.csv").exists()
        model_ok = MODEL_PATH.exists()
        st.markdown(f"- Spotify data: {'✅' if spotify_ok else '❌ run `python setup.py`'}")
        st.markdown(f"- Image model: {'✅' if model_ok else '⏳ trains on first use'}")
        st.divider()
        st.caption("Train model manually:")
        st.code("python scripts/train_model.py --epochs 3", language="bash")
        st.caption("Deploy locally:")
        st.code("streamlit run app.py", language="bash")


if __name__ == "__main__":
    main()
