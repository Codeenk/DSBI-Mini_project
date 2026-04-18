# Unified DS + BI Mini Project System

A complete 2-in-1 portfolio mini project that combines:

1. Data Science Movie Recommendation App (content-based recommender)
2. Business Intelligence Analytics Dashboard (interactive insights)

Both modes run inside one integrated ecosystem with shared data, shared preprocessing, and shared backend artifacts.

## Project Architecture

### 1) Data Layer
- Input data: `data/movies.csv` and `data/credits.csv`
- ETL: cleaning, merge, null handling, type conversion
- Feature engineering fields:
  - genres
  - keywords
  - cast
  - crew (director)
  - overview

### 2) ML Layer (DS Core)
- Unified `tags` column from text features
- Vectorization with TF-IDF (default) or CountVectorizer
- Cosine similarity matrix for recommendations
- Precomputed model artifacts:
  - `model/movies.pkl`
  - `model/similarity.pkl`

### 3) Application Layer
- Streamlit frontend with mode switcher:
  - Data Science Mode
  - BI Dashboard Mode

## Project Structure

```text
project/
│
├── data/
│   ├── movies.csv
│   ├── credits.csv
│
├── model/
│   ├── similarity.pkl
│   ├── movies.pkl
│
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── recommender.py
│   ├── api.py
│
├── app/
│   ├── main.py
│   ├── ds_app.py
│   ├── bi_dashboard.py
│
├── docs/
│   ├── ds_report.md
│   └── bi_report.md
│
├── requirements.txt
└── README.md
```

## Features Implemented

### Data Science Mode
- Search-first movie selection (not just dropdown)
- Top-N similar movie recommendations
- Precomputed cosine similarity for fast retrieval
- Optional hybrid ranking (`content + popularity + rating`)
- Pagination support for recommendation results
- TMDB poster and metadata fetch (with fallback handling)
- Save/Clear favorites

Core API:
- `recommend(movie_name) -> top similar movies`

### BI Dashboard Mode
- Genre distribution analysis (bar + pie)
- Top 10 popularity analysis
- Popularity trend over time
- Revenue vs budget scatter
- Top profitability insights
- Rating distribution
- Average rating by genre
- Correlation heatmap (`popularity`, `vote_average`, `revenue`, `runtime`, etc.)
- Interactive filters:
  - genre
  - year range
  - rating range

## Setup Instructions

### 1) Create and activate a Python environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) (Optional) Set TMDB API key for posters and metadata

```bash
export TMDB_API_KEY="your_tmdb_api_key"
```

If no key is set, the app still works with placeholder posters.

### 4) Generate model artifacts

```bash
python -m src.model --vectorizer tfidf --force
```

This creates `model/movies.pkl` and `model/similarity.pkl`.

### 5) Run the unified app

```bash
streamlit run app/main.py
```

Use sidebar navigation to switch between:
- Landing
- Data Science Mode
- BI Dashboard Mode

## Step-by-Step Execution Guide

1. Open landing page.
2. Choose **Data Science Mode** for recommendations or **BI Dashboard Mode** for analytics.
3. In DS mode:
   - search movie title,
   - select one result,
   - configure top-N, page, hybrid mode,
   - click recommend.
4. In BI mode:
   - apply filters (genre/year/rating),
   - inspect all six analysis sections.

## Sample Outputs (Expected)

### DS Mode Output
- Input movie: `Nebula Frontier 1`
- Sample recommendations:
  - `Nebula Frontier 2`
  - `Nebula Frontier 4`
  - `Crown Of Embers 4`
  - `Night Code 2`

### BI Mode Output
- Genre chart shows multi-genre distribution.
- Popularity chart highlights top 10 movies.
- Revenue scatter shows budget-revenue relationship and outliers.
- Correlation heatmap highlights associations among core metrics.

## Deployment Notes

This project can be deployed on:
- Streamlit Community Cloud
- Render
- Railway
- Any Linux VM with Python 3.10+

Recommended production upgrades:
- external cache layer for metadata requests
- scheduled ETL for fresh movie data
- user authentication for favorites/profile
- model versioning and experiment tracking

## Reports

See:
- `docs/ds_report.md`
- `docs/bi_report.md`

These provide separate academic narratives for DS and BI subjects while remaining technically integrated in one system.

Ran terminal command: cat /home/grim/Documents/DSBI-Mini_project/app/ds_app.py | tail -n 20

Ran terminal command: cat /home/grim/Documents/DSBI-Mini_project/app/bi_dashboard.py | tail -n 20



Yes, we can absolutely do that! In fact, the code is already modularized to support running them completely independently. 

Because I built `ds_app.py` and bi_dashboard.py as separate Streamlit pages with their own `if __name__ == "__main__":` blocks, you can bypass the unified `main.py` platform completely.

To **only launch the Data Science Recommender** alone without any trace of BI, run this in your terminal:
```bash
streamlit run app/ds_app.py
```
*(This will open purely the DS search platform with no sidebars leading to BI.)*

To **only launch the Business Intelligence Dashboard** alone without any trace of DS, run this:
```bash
streamlit run app/bi_dashboard.py
```
*(This will open purely the BI Analytics graphs with no sidebars leading to DS.)*

If you ever want to show them off together as a combined 2-in-1 platform again, you still have the option to use:
```bash
streamlit run app/main.py
```

They are entirely decoupled and robustly function on their own from the terminal! Would you like me to delete main.py entirely to enforce strict separation for the final project?