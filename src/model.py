from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import prepare_dataset


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MOVIES_PATH = ROOT_DIR / "data" / "movies.csv"
DEFAULT_CREDITS_PATH = ROOT_DIR / "data" / "credits.csv"
DEFAULT_MODEL_DIR = ROOT_DIR / "model"


def train_similarity_model(
    movies_path: str | Path = DEFAULT_MOVIES_PATH,
    credits_path: str | Path = DEFAULT_CREDITS_PATH,
    vectorizer_method: str = "tfidf",
    max_features: int = 5000,
) -> tuple[pd.DataFrame, np.ndarray]:
    df = prepare_dataset(movies_path, credits_path)

    vectorizer_method = vectorizer_method.lower().strip()
    if vectorizer_method not in {"tfidf", "count"}:
        raise ValueError("vectorizer_method must be 'tfidf' or 'count'.")

    if vectorizer_method == "count":
        vectorizer = CountVectorizer(max_features=max_features, stop_words="english")
    else:
        vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english", ngram_range=(1, 2))

    vectors = vectorizer.fit_transform(df["tags"].fillna(""))
    similarity = cosine_similarity(vectors)
    return df, similarity


def save_artifacts(movies_df: pd.DataFrame, similarity: np.ndarray, model_dir: str | Path = DEFAULT_MODEL_DIR) -> None:
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)

    with (model_path / "movies.pkl").open("wb") as f_movies:
        pickle.dump(movies_df, f_movies)

    with (model_path / "similarity.pkl").open("wb") as f_similarity:
        pickle.dump(similarity, f_similarity)


def load_artifacts(model_dir: str | Path = DEFAULT_MODEL_DIR) -> tuple[pd.DataFrame, np.ndarray]:
    model_path = Path(model_dir)
    movies_file = model_path / "movies.pkl"
    similarity_file = model_path / "similarity.pkl"

    if not movies_file.exists() or not similarity_file.exists():
        raise FileNotFoundError("Model artifacts were not found. Run training first.")

    with movies_file.open("rb") as f_movies:
        movies_df = pickle.load(f_movies)

    with similarity_file.open("rb") as f_similarity:
        similarity = pickle.load(f_similarity)

    if not isinstance(movies_df, pd.DataFrame):
        raise TypeError("movies.pkl does not contain a valid pandas DataFrame.")

    if not isinstance(similarity, np.ndarray):
        raise TypeError("similarity.pkl does not contain a valid numpy array.")

    if len(movies_df) != similarity.shape[0]:
        raise ValueError("Mismatch between movies metadata and similarity matrix size.")

    return movies_df, similarity


def ensure_model_artifacts(
    movies_path: str | Path = DEFAULT_MOVIES_PATH,
    credits_path: str | Path = DEFAULT_CREDITS_PATH,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    vectorizer_method: str = "tfidf",
    force_retrain: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    model_path = Path(model_dir)
    movies_file = model_path / "movies.pkl"
    similarity_file = model_path / "similarity.pkl"

    if not force_retrain and movies_file.exists() and similarity_file.exists():
        return load_artifacts(model_path)

    movies_df, similarity = train_similarity_model(
        movies_path=movies_path,
        credits_path=credits_path,
        vectorizer_method=vectorizer_method,
    )
    save_artifacts(movies_df, similarity, model_path)
    return movies_df, similarity


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and save movie recommendation artifacts.")
    parser.add_argument("--movies-path", type=str, default=str(DEFAULT_MOVIES_PATH))
    parser.add_argument("--credits-path", type=str, default=str(DEFAULT_CREDITS_PATH))
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--vectorizer", choices=["tfidf", "count"], default="tfidf")
    parser.add_argument("--force", action="store_true", help="Force retraining even if artifacts exist.")

    args = parser.parse_args()

    movies_df, _ = ensure_model_artifacts(
        movies_path=args.movies_path,
        credits_path=args.credits_path,
        model_dir=args.model_dir,
        vectorizer_method=args.vectorizer,
        force_retrain=args.force,
    )
    print(f"Artifacts ready for {len(movies_df)} movies in {args.model_dir}")


if __name__ == "__main__":
    main()
