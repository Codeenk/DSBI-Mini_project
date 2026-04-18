from __future__ import annotations

import os
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests


TMDB_SEARCH_URL = "https://api.themoviedb.org/3/search/movie"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"
PLACEHOLDER_POSTER = "https://placehold.co/300x450?text=Poster+Unavailable"
ROOT_DIR = Path(__file__).resolve().parents[1]
STREAMLIT_SECRETS_FILE = ROOT_DIR / ".streamlit" / "secrets.toml"


@lru_cache(maxsize=1)
def _load_local_secrets_key() -> str | None:
    if not STREAMLIT_SECRETS_FILE.exists():
        return None

    try:
        with STREAMLIT_SECRETS_FILE.open("rb") as secrets_file:
            payload = tomllib.load(secrets_file)
    except (OSError, tomllib.TOMLDecodeError):
        return None

    for candidate in ("TMDB_API_KEY", "tmdb_api_key"):
        value = payload.get(candidate)
        if value and str(value).strip():
            return str(value).strip()

    return None


def resolve_tmdb_api_key(explicit_key: str | None = None) -> str | None:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()

    env_key = os.getenv("TMDB_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()

    local_secrets_key = _load_local_secrets_key()
    if local_secrets_key:
        return local_secrets_key

    return None


@lru_cache(maxsize=1024)
def _search_movie_cached(title: str, api_key: str) -> dict[str, Any] | None:
    try:
        response = requests.get(
            TMDB_SEARCH_URL,
            params={"api_key": api_key, "query": title, "include_adult": False},
            timeout=8,
        )
        response.raise_for_status()
    except requests.RequestException:
        return None

    payload = response.json()
    results = payload.get("results") or []
    if not results:
        return None

    return results[0]


def fetch_movie_metadata(title: str, api_key: str | None = None) -> dict[str, Any]:
    resolved_key = resolve_tmdb_api_key(api_key)
    fallback = {
        "title": title,
        "poster_url": PLACEHOLDER_POSTER,
        "tmdb_rating": None,
        "release_date": None,
        "overview": None,
        "source": "fallback",
    }

    if not resolved_key:
        return fallback

    data = _search_movie_cached(title, resolved_key)
    if not data:
        return fallback

    poster_path = data.get("poster_path")
    poster_url = f"{TMDB_IMAGE_BASE_URL}{poster_path}" if poster_path else PLACEHOLDER_POSTER

    return {
        "title": data.get("title") or title,
        "poster_url": poster_url,
        "tmdb_rating": data.get("vote_average"),
        "release_date": data.get("release_date"),
        "overview": data.get("overview"),
        "source": "tmdb",
    }


def fetch_poster_url(title: str, api_key: str | None = None) -> str:
    return str(fetch_movie_metadata(title, api_key).get("poster_url", PLACEHOLDER_POSTER))
