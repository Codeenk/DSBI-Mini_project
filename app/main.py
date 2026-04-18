from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.bi_dashboard import render_bi_mode
from app.ds_app import render_ds_mode


MODE_OPTIONS = ["Landing", "Data Science Mode", "BI Dashboard Mode"]


def apply_global_theme() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=DM+Serif+Display&display=swap');

            html, body, [class*="css"] {
                font-family: 'Plus Jakarta Sans', sans-serif;
            }

            .stApp {
                background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
            }

            .hero-title {
                font-family: 'DM Serif Display', serif;
                font-size: 2.8rem;
                margin-bottom: 0.5rem;
                color: #0f172a;
            }

            .hero-subtitle {
                font-size: 1.1rem;
                color: #475569;
                margin-bottom: 1.5rem;
            }

            .mode-card {
                border-radius: 12px;
                padding: 1.5rem;
                background: #ffffff;
                border: 1px solid #e2e8f0;
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
                min-height: 150px;
                transition: transform 0.2s ease, box-shadow 0.2s ease;
            }

            .mode-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -4px rgba(0, 0, 0, 0.1);
            }

            .mode-card h3 {
                margin-top: 0;
                color: #ef4444;
                font-size: 1.25rem;
                font-weight: 600;
                margin-bottom: 0.5rem;
            }

            .mode-card p {
                margin-bottom: 0;
                color: #334155;
                font-size: 0.95rem;
                line-height: 1.5;
            }
            
            /* Custom button styling for recommendation cards */
            .stButton > button {
                border-radius: 8px;
                font-weight: 500;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_landing_mode() -> None:
    st.markdown('<div class="hero-title">Unified Movie Intelligence Platform</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-subtitle">One backend pipeline, two focused interfaces: a recommendation engine and a BI dashboard.</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "This platform integrates Data Science and Business Intelligence in one ecosystem with shared data, "
        "shared preprocessing, and reusable model artifacts."
    )

    col_1, col_2 = st.columns(2)
    with col_1:
        st.markdown(
            """
            <div class="mode-card">
                <h3>Data Science Mode</h3>
                <p>Search a movie title, generate top recommendations, switch hybrid ranking, and browse poster-rich result cards.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Data Science Mode", type="primary"):
            st.session_state["selected_mode"] = "Data Science Mode"
            st.rerun()

    with col_2:
        st.markdown(
            """
            <div class="mode-card">
                <h3>BI Dashboard Mode</h3>
                <p>Explore genre distribution, popularity trends, profitability, ratings, and correlations with interactive filters.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open BI Dashboard Mode", type="primary"):
            st.session_state["selected_mode"] = "BI Dashboard Mode"
            st.rerun()

    st.markdown("### Shared Architecture")
    st.write("1. Data Layer: TMDB-style movies and credits datasets")
    st.write("2. ML Layer: feature engineering, vectorization, cosine similarity")
    st.write("3. App Layer: DS recommender mode + BI analytics mode")


def main() -> None:
    st.set_page_config(page_title="Unified DS + BI Movie System", layout="wide")
    apply_global_theme()

    if "selected_mode" not in st.session_state:
        st.session_state["selected_mode"] = "Landing"

    st.sidebar.title("Navigation")
    selected = st.sidebar.radio(
        "Choose UI Mode",
        MODE_OPTIONS,
        index=MODE_OPTIONS.index(st.session_state["selected_mode"]),
    )
    st.session_state["selected_mode"] = selected

    if selected == "Landing":
        render_landing_mode()
    elif selected == "Data Science Mode":
        render_ds_mode()
    else:
        render_bi_mode()


if __name__ == "__main__":
    main()
