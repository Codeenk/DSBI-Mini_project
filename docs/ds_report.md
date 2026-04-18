# Data Science Report: Movie Recommendation System

## 1. Problem Statement
The objective is to build a scalable content-based recommendation system that suggests similar movies based on metadata and text semantics.

## 2. Dataset
The system uses two TMDB-style input files:
- `movies.csv`
- `credits.csv`

Merged key: `movie_id`.

## 3. Data Preparation
Pipeline tasks:
1. Merge movies and credits datasets.
2. Handle missing values.
3. Parse structured text fields (genres, keywords, cast, crew).
4. Convert dates and numeric columns.

## 4. Feature Engineering
The recommendation features are derived from:
- overview tokens
- genres
- keywords
- cast (top entries)
- director

A unified `tags` text representation is created for each movie.

## 5. Modeling Approach
### 5.1 Vectorization
Two options are supported:
- TF-IDF (default)
- CountVectorizer

### 5.2 Similarity Metric
Cosine similarity is applied to vectorized tags.

For movies $i$ and $j$ with vectors $x_i$ and $x_j$:

$$
\text{cosine\_sim}(i, j) = \frac{x_i \cdot x_j}{\|x_i\|\|x_j\|}
$$

### 5.3 Performance Strategy
Similarity matrix is precomputed and stored as pickle artifact for low-latency inference.

## 6. Recommendation Logic
Function behavior:
- Input: movie name
- Resolve: exact or fuzzy title matching
- Output: top-$N$ most similar movies

Additional capabilities:
- pagination
- hybrid scoring option combining content score with normalized popularity and rating

## 7. Evaluation Strategy
Qualitative checks include:
- cluster consistency (franchise-like titles group together)
- semantic relevance by genre/keywords
- stability across repeated queries

Future quantitative extension:
- offline ranking metrics (precision@$k$, recall@$k$, MAP)

## 8. Engineering and MLOps Notes
- Modular pipeline in `src/`
- Artifact persistence in `model/`
- Optional retraining flag in CLI
- Caching in app for low overhead

## 9. Conclusion
The system demonstrates a production-oriented recommendation architecture that is explainable, modular, and deployable. It satisfies end-to-end DS requirements from feature engineering through model serving.
