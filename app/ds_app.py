from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.api import fetch_movie_metadata
from src.recommender import MovieRecommender, build_recommender


FAVORITES_FILE = ROOT_DIR / "data" / "favorites.json"


def _load_favorites_from_disk() -> list[str]:
    if not FAVORITES_FILE.exists():
        return []

    try:
        payload = json.loads(FAVORITES_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []

    if not isinstance(payload, list):
        return []

    return [str(item) for item in payload if str(item).strip()]


def _save_favorites_to_disk(favorites: list[str]) -> None:
    FAVORITES_FILE.parent.mkdir(parents=True, exist_ok=True)
    FAVORITES_FILE.write_text(json.dumps(favorites, indent=2), encoding="utf-8")


@st.cache_resource(show_spinner=False)
def load_recommender(vectorizer_method: str, force_retrain: bool) -> MovieRecommender:
    return build_recommender(force_retrain=force_retrain, vectorizer_method=vectorizer_method)


def _render_recommendation_cards(results: list[dict[str, object]], api_key: str) -> None:
    cols_per_row = 5
    columns = st.columns(cols_per_row)

    for idx, movie in enumerate(results):
        column = columns[idx % cols_per_row]
        if idx > 0 and idx % cols_per_row == 0:
            columns = st.columns(cols_per_row)
            column = columns[0]

        title = str(movie["title"])
        metadata = fetch_movie_metadata(title, api_key)
        poster_url = str(metadata.get("poster_url", ""))

        with column:
            st.image(poster_url, use_container_width=True)
            st.markdown(f"**{title}**")
            st.caption(
                f"Similarity Score: {movie['score']:.3f} | Local Rating: {movie['vote_average']:.1f} | Year: {movie['release_year']}"
            )

            overview = metadata.get("overview") or movie.get("overview") or "Overview unavailable."
            overview = str(overview)
            if len(overview) > 140:
                overview = f"{overview[:137]}..."
            st.write(overview)

            key = f"fav_button_{movie['movie_id']}"
            if st.button("Add to Favorites", key=key):
                favorites = st.session_state.setdefault("favorites", [])
                if title not in favorites:
                    favorites.append(title)
                    st.session_state["favorites"] = favorites
                    st.success(f"Added {title} to favorites.")


def render_ds_mode() -> None:
    st.title("Data Science Mode: Movie Recommendation Engine")
    st.write(
        "Content-based filtering with TF-IDF/CountVectorizer + cosine similarity. "
        "Optional hybrid ranking blends relevance, popularity, and rating."
    )

    st.sidebar.subheader("DS Mode Settings")
    vectorizer_method = st.sidebar.selectbox("Vectorizer", ["tfidf", "count"], index=0)
    use_hybrid = st.sidebar.toggle("Enable Hybrid Ranking", value=True)
    top_n = int(st.sidebar.slider("How Many Recommendations", min_value=10, max_value=40, value=10, step=5))
    page_size = int(st.sidebar.selectbox("Results Per Page", [5, 10], index=0))
    total_pages = max(1, math.ceil(top_n / page_size))
    page = int(st.sidebar.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1))
    tmdb_api_key = st.sidebar.text_input("TMDB API Key (Optional)", type="password")

    if "favorites" not in st.session_state:
        st.session_state["favorites"] = _load_favorites_from_disk()

    with st.sidebar.expander("Favorites"):
        favorites = st.session_state.get("favorites", [])
        if favorites:
            for fav in favorites:
                st.write(f"- {fav}")
        else:
            st.write("No favorites yet.")

        if st.button("Save Favorites"):
            _save_favorites_to_disk(favorites)
            st.success("Favorites saved to data/favorites.json")

        if st.button("Clear Favorites"):
            st.session_state["favorites"] = []
            st.success("Favorites cleared.")

    if st.sidebar.button("Rebuild Model Artifacts"):
        load_recommender.clear()
        _ = load_recommender(vectorizer_method=vectorizer_method, force_retrain=True)
        st.sidebar.success("Model artifacts rebuilt.")

    try:
        recommender = load_recommender(vectorizer_method=vectorizer_method, force_retrain=False)
    except Exception as exc:
        st.error(f"Unable to initialize recommender: {exc}")
        return

    st.write(f"dataset contains {len(recommender.movies)} movies.")
    all_movies = recommender.movies.sort_values("popularity", ascending=False)["title"].astype(str).tolist()
    selected_movie = st.selectbox("Select or Search Movie Title", options=all_movies)

    trigger = st.button("Recommend Top Similar Movies", type="primary")
    if trigger:
        st.session_state["recommendation_request"] = {
            "selected_movie": selected_movie,
            "top_n": top_n,
            "page": page,
            "page_size": page_size,
            "hybrid": use_hybrid,
            "api_key": tmdb_api_key,
        }

    request = st.session_state.get("recommendation_request")
    if not request:
        st.info("Choose a movie and click the recommend button.")
        return

    result = recommender.recommend(
        request["selected_movie"],
        top_n=request["top_n"],
        page=request["page"],
        page_size=request["page_size"],
        hybrid=request["hybrid"],
    )

    if "error" in result:
        st.error(str(result["error"]))
        suggestions = result.get("suggestions")
        if suggestions:
            st.write("Try one of these:")
            st.write(", ".join(str(item) for item in suggestions))
        return

    st.subheader(f"Recommendations for {result['resolved_title']}")
    st.caption(
        f"Page {result['page']} of {result['total_pages']} | Hybrid ranking: {result['hybrid_enabled']}"
    )

    results = result.get("results", [])
    if not results:
        st.warning("No recommendations available for this movie.")
        return

    _render_recommendation_cards(results, request["api_key"])


if __name__ == "__main__":
    st.set_page_config(page_title="DS Movie Recommender", layout="wide")
    render_ds_mode()
