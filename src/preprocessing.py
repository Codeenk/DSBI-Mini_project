from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import pandas as pd


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _safe_literal_eval(text: str) -> Any:
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return None


def _normalize_token(value: str) -> str:
    return "".join(TOKEN_PATTERN.findall(value.lower()))


def _parse_name_like_list(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []

    if isinstance(value, list):
        items = value
    elif isinstance(value, dict):
        items = [value]
    else:
        text = str(value).strip()
        if not text:
            return []

        parsed = None
        if text[0] in "[{":
            parsed = _safe_literal_eval(text)

        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            items = [parsed]
        elif "|" in text:
            items = [part.strip() for part in text.split("|") if part.strip()]
        elif "," in text:
            items = [part.strip() for part in text.split(",") if part.strip()]
        else:
            items = [text]

    names: list[str] = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("name")
            if name:
                names.append(str(name))
        elif item:
            names.append(str(item))

    return names


def _parse_crew_by_jobs(value: Any, allowed_jobs: set[str]) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []

    text = str(value).strip()
    if not text:
        return []

    parsed = None
    if text[0] in "[{":
        parsed = _safe_literal_eval(text)

    names: list[str] = []

    if isinstance(parsed, list):
        for member in parsed:
            if not isinstance(member, dict):
                continue
            job = str(member.get("job", "")).strip().lower()
            if job in allowed_jobs and member.get("name"):
                names.append(str(member["name"]))
        return names

    if "|" in text:
        parts = [part.strip() for part in text.split("|") if part.strip()]
    else:
        parts = [text]

    for part in parts:
        if ":" in part:
            role, name = part.split(":", 1)
            if role.strip().lower() in allowed_jobs and name.strip():
                names.append(name.strip())

    return names


def _tokenize_text(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).lower()
    return [token for token in TOKEN_PATTERN.findall(text) if len(token) > 2]


def _normalize_list(values: list[str], limit: int | None = None) -> list[str]:
    trimmed = values if limit is None else values[:limit]
    normalized = [_normalize_token(item) for item in trimmed]
    return [item for item in normalized if item]


def read_raw_data(movies_path: str | Path, credits_path: str | Path) -> pd.DataFrame:
    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    movies["movie_id"] = pd.to_numeric(movies["movie_id"], errors="coerce")
    credits["movie_id"] = pd.to_numeric(credits["movie_id"], errors="coerce")

    merged = movies.merge(
        credits[["movie_id", "cast", "crew"]],
        on="movie_id",
        how="left",
        validate="one_to_one",
    )

    merged = merged.dropna(subset=["movie_id", "title"]).copy()
    merged["movie_id"] = merged["movie_id"].astype(int)
    return merged


def prepare_dataset(movies_path: str | Path, credits_path: str | Path) -> pd.DataFrame:
    df = read_raw_data(movies_path, credits_path)

    df["overview_tokens"] = df["overview"].apply(_tokenize_text)
    df["genres_list"] = df["genres"].apply(_parse_name_like_list)
    df["keywords_list"] = df["keywords"].apply(_parse_name_like_list)
    df["cast_list"] = df["cast"].apply(_parse_name_like_list).apply(lambda values: values[:5])
    df["director_list"] = df["crew"].apply(lambda value: _parse_crew_by_jobs(value, {"director"})).apply(
        lambda values: values[:2]
    )

    genres_tokens = df["genres_list"].apply(_normalize_list)
    keywords_tokens = df["keywords_list"].apply(_normalize_list)
    cast_tokens = df["cast_list"].apply(_normalize_list)
    director_tokens = df["director_list"].apply(_normalize_list)

    df["tags"] = (
        df["overview_tokens"]
        + genres_tokens
        + keywords_tokens
        + cast_tokens
        + director_tokens
    ).apply(" ".join)

    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_year"] = df["release_date"].dt.year.fillna(0).astype(int)

    numeric_columns = ["popularity", "vote_average", "vote_count", "budget", "revenue", "runtime"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)
    return df


def explode_genres(df: pd.DataFrame) -> pd.DataFrame:
    exploded = df[["movie_id", "title", "release_year", "vote_average", "genres_list"]].copy()
    exploded = exploded.explode("genres_list")
    exploded = exploded.rename(columns={"genres_list": "genre"})
    return exploded.dropna(subset=["genre"])
