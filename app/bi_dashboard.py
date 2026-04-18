from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.model import ensure_model_artifacts
from src.preprocessing import explode_genres


@st.cache_data(show_spinner=False)
def load_bi_dataset(vectorizer_method: str) -> pd.DataFrame:
    movies_df, _ = ensure_model_artifacts(vectorizer_method=vectorizer_method, force_retrain=False)
    df = movies_df.copy()

    df["profit"] = df["revenue"] - df["budget"]
    df["roi"] = df.apply(lambda row: (row["profit"] / row["budget"]) if row["budget"] > 0 else 0.0, axis=1)
    df["primary_genre"] = df["genres_list"].apply(
        lambda values: values[0] if isinstance(values, list) and len(values) > 0 else "Unknown"
    )

    return df


def _apply_filters(
    df: pd.DataFrame,
    selected_genres: list[str],
    year_range: tuple[int, int],
    rating_range: tuple[float, float],
) -> pd.DataFrame:
    filtered = df.copy()

    if selected_genres:
        selected = set(selected_genres)
        filtered = filtered[
            filtered["genres_list"].apply(
                lambda genres: bool(set(genres).intersection(selected)) if isinstance(genres, list) else False
            )
        ]

    filtered = filtered[
        (filtered["release_year"] >= year_range[0])
        & (filtered["release_year"] <= year_range[1])
        & (filtered["vote_average"] >= rating_range[0])
        & (filtered["vote_average"] <= rating_range[1])
    ]

    return filtered.reset_index(drop=True)


def render_bi_mode() -> None:
    st.title("Business Intelligence Mode: Movie Analytics Dashboard")
    st.write("Interactive BI dashboard built on the same data engineering and model pipeline as DS mode.")

    st.sidebar.subheader("BI Mode Filters")
    vectorizer_method = st.sidebar.selectbox("Pipeline Vectorizer", ["tfidf", "count"], index=0)

    try:
        df = load_bi_dataset(vectorizer_method)
    except Exception as exc:
        st.error(f"Unable to initialize BI dataset: {exc}")
        return

    all_genres = sorted({genre for genres in df["genres_list"] for genre in genres})

    year_min = int(df["release_year"].replace(0, pd.NA).dropna().min())
    year_max = int(df["release_year"].replace(0, pd.NA).dropna().max())

    selected_genres = st.sidebar.multiselect("Genre", options=all_genres, default=all_genres)
    year_range = st.sidebar.slider("Release Year", min_value=year_min, max_value=year_max, value=(year_min, year_max))
    rating_range = st.sidebar.slider("Vote Average", min_value=0.0, max_value=10.0, value=(0.0, 10.0), step=0.1)

    filtered = _apply_filters(df, selected_genres, year_range, rating_range)

    if filtered.empty:
        st.warning("No records match the current filters. Broaden the filter range.")
        return

    metric_cols = st.columns(4)
    metric_cols[0].metric("Movies", int(filtered["movie_id"].nunique()))
    metric_cols[1].metric("Avg Rating", f"{filtered['vote_average'].mean():.2f}")
    metric_cols[2].metric("Avg Popularity", f"{filtered['popularity'].mean():.2f}")
    metric_cols[3].metric("Total Revenue", f"${filtered['revenue'].sum():,.0f}")

    st.subheader("1) Genre Analysis")
    genre_df = explode_genres(filtered)
    genre_counts = genre_df["genre"].value_counts().reset_index()
    genre_counts.columns = ["genre", "count"]

    col_g1, col_g2 = st.columns(2)
    fig_genre_bar = px.bar(
        genre_counts,
        x="genre",
        y="count",
        title="Movie Count by Genre",
        template="plotly_white",
        color="count",
        color_continuous_scale="tealgrn",
    )
    col_g1.plotly_chart(fig_genre_bar, use_container_width=True)

    fig_genre_pie = px.pie(
        genre_counts,
        names="genre",
        values="count",
        title="Genre Distribution",
        hole=0.4,
    )
    col_g2.plotly_chart(fig_genre_pie, use_container_width=True)

    st.subheader("2) Popularity Analysis")
    top_popular = filtered.nlargest(10, "popularity")[["title", "popularity", "vote_average"]]
    fig_popular = px.bar(
        top_popular.sort_values("popularity"),
        x="popularity",
        y="title",
        orientation="h",
        title="Top 10 Most Popular Movies",
        template="plotly_white",
        color="popularity",
        color_continuous_scale="viridis",
    )
    st.plotly_chart(fig_popular, use_container_width=True)

    popularity_trend = (
        filtered[filtered["release_year"] > 0]
        .groupby("release_year", as_index=False)["popularity"]
        .mean()
        .sort_values("release_year")
    )
    fig_trend = px.line(
        popularity_trend,
        x="release_year",
        y="popularity",
        markers=True,
        title="Average Popularity Trend by Year",
        template="plotly_white",
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    st.subheader("3) Revenue Analysis")
    col_r1, col_r2 = st.columns(2)

    fig_revenue = px.scatter(
        filtered,
        x="budget",
        y="revenue",
        color="primary_genre",
        size="vote_count",
        hover_name="title",
        title="Revenue vs Budget",
        template="plotly_white",
    )
    col_r1.plotly_chart(fig_revenue, use_container_width=True)

    top_profit = filtered.nlargest(10, "profit")[["title", "profit"]]
    fig_profit = px.bar(
        top_profit.sort_values("profit"),
        x="profit",
        y="title",
        orientation="h",
        title="Top 10 Most Profitable Movies",
        template="plotly_white",
        color="profit",
        color_continuous_scale="sunset",
    )
    col_r2.plotly_chart(fig_profit, use_container_width=True)

    st.info(
        "Profitability insight: "
        f"Average ROI is {filtered['roi'].mean():.2f}x and median ROI is {filtered['roi'].median():.2f}x."
    )

    st.subheader("4) Rating Analysis")
    col_rt1, col_rt2 = st.columns(2)

    fig_rating_hist = px.histogram(
        filtered,
        x="vote_average",
        nbins=12,
        title="Rating Distribution",
        template="plotly_white",
        color_discrete_sequence=["#0f766e"],
    )
    col_rt1.plotly_chart(fig_rating_hist, use_container_width=True)

    avg_rating_by_genre = genre_df.groupby("genre", as_index=False)["vote_average"].mean().sort_values("vote_average")
    fig_avg_rating = px.bar(
        avg_rating_by_genre,
        x="vote_average",
        y="genre",
        orientation="h",
        title="Average Rating per Genre",
        template="plotly_white",
        color="vote_average",
        color_continuous_scale="blues",
    )
    col_rt2.plotly_chart(fig_avg_rating, use_container_width=True)

    st.subheader("5) Correlation Heatmap")
    corr_cols = ["popularity", "vote_average", "revenue", "runtime", "budget", "profit"]
    corr = filtered[corr_cols].corr(numeric_only=True)
    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        title="Correlation Matrix",
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("6) Filtered Detail Table")
    st.dataframe(
        filtered[
            [
                "title",
                "release_year",
                "primary_genre",
                "popularity",
                "vote_average",
                "budget",
                "revenue",
                "profit",
            ]
        ].sort_values("popularity", ascending=False),
        use_container_width=True,
        hide_index=True,
    )


if __name__ == "__main__":
    st.set_page_config(page_title="BI Movie Dashboard", layout="wide")
    render_bi_mode()
