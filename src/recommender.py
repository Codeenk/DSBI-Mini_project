from __future__ import annotations

import math
from difflib import get_close_matches

import numpy as np
import pandas as pd

from src.model import ensure_model_artifacts


class MovieRecommender:
    def __init__(self, movies_df: pd.DataFrame, similarity: np.ndarray) -> None:
        if len(movies_df) != similarity.shape[0]:
            raise ValueError("movies_df and similarity matrix dimensions must match.")

        self.movies = movies_df.reset_index(drop=True).copy()
        self.similarity = similarity

        self.movies["title_key"] = self.movies["title"].astype(str).str.lower().str.strip()
        self.title_to_index = {title: idx for idx, title in enumerate(self.movies["title_key"]) }

        self.movies["popularity_norm"] = self._min_max_scale(self.movies["popularity"])
        self.movies["vote_average_norm"] = self._min_max_scale(self.movies["vote_average"])

    @staticmethod
    def _min_max_scale(series: pd.Series) -> pd.Series:
        values = series.astype(float)
        min_v = values.min()
        max_v = values.max()
        if max_v == min_v:
            return pd.Series(np.zeros(len(values)), index=values.index)
        return (values - min_v) / (max_v - min_v)

    def search_movies(self, query: str, limit: int = 25) -> list[str]:
        if not query.strip():
            return (
                self.movies.sort_values("popularity", ascending=False)
                .head(limit)["title"]
                .astype(str)
                .tolist()
            )

        query_l = query.lower().strip()
        contains = self.movies[self.movies["title_key"].str.contains(query_l, regex=False)]
        return contains.sort_values("popularity", ascending=False).head(limit)["title"].astype(str).tolist()

    def _resolve_title(self, movie_name: str) -> str | None:
        key = movie_name.lower().strip()

        if key in self.title_to_index:
            return key

        matches = get_close_matches(key, self.title_to_index.keys(), n=1, cutoff=0.55)
        return matches[0] if matches else None

    def recommend(
        self,
        movie_name: str,
        top_n: int = 10,
        page: int = 1,
        page_size: int = 10,
        hybrid: bool = False,
        popularity_weight: float = 0.15,
        rating_weight: float = 0.10,
    ) -> dict[str, object]:
        if top_n <= 0:
            return {"error": "top_n must be greater than zero."}

        if page_size <= 0:
            return {"error": "page_size must be greater than zero."}

        resolved = self._resolve_title(movie_name)
        if not resolved:
            return {
                "error": f"Movie '{movie_name}' was not found.",
                "suggestions": self.search_movies(movie_name, limit=5),
            }

        idx = self.title_to_index[resolved]

        scores = pd.DataFrame(
            {
                "index": np.arange(len(self.movies), dtype=int),
                "content_score": self.similarity[idx],
            }
        )
        scores = scores[scores["index"] != idx].copy()

        if hybrid:
            blend_left = max(0.0, 1.0 - popularity_weight - rating_weight)
            scores["final_score"] = (
                blend_left * scores["content_score"]
                + popularity_weight * self.movies.loc[scores["index"], "popularity_norm"].to_numpy()
                + rating_weight * self.movies.loc[scores["index"], "vote_average_norm"].to_numpy()
            )
        else:
            scores["final_score"] = scores["content_score"]

        ranked = scores.sort_values("final_score", ascending=False).head(top_n)

        total = len(ranked)
        total_pages = max(1, math.ceil(total / page_size))
        bounded_page = max(1, min(page, total_pages))

        start = (bounded_page - 1) * page_size
        end = start + page_size
        page_rows = ranked.iloc[start:end]

        results: list[dict[str, object]] = []
        for _, row in page_rows.iterrows():
            movie = self.movies.iloc[int(row["index"])]
            results.append(
                {
                    "movie_id": int(movie["movie_id"]),
                    "title": str(movie["title"]),
                    "overview": str(movie.get("overview", "")),
                    "popularity": float(movie.get("popularity", 0)),
                    "vote_average": float(movie.get("vote_average", 0)),
                    "release_year": int(movie.get("release_year", 0)),
                    "score": float(row["final_score"]),
                }
            )

        return {
            "query_title": movie_name,
            "resolved_title": str(self.movies.iloc[idx]["title"]),
            "hybrid_enabled": hybrid,
            "top_n": top_n,
            "page": bounded_page,
            "page_size": page_size,
            "total_pages": total_pages,
            "results": results,
        }


def build_recommender(force_retrain: bool = False, vectorizer_method: str = "tfidf") -> MovieRecommender:
    movies_df, similarity = ensure_model_artifacts(force_retrain=force_retrain, vectorizer_method=vectorizer_method)
    return MovieRecommender(movies_df, similarity)
