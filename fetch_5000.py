import requests
import pandas as pd
import json
import time
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

API_KEY = "ebfbe90956f025e02f1966e46ac042be"
BASE_URL = "https://api.themoviedb.org/3"
PAGES_TO_FETCH = 250   # 20 per page = 5000 movies
MAX_WORKERS = 30       # concurrent workers to respect API limits but keep it fast

print("Stage 1/3: Fetching top popular movie IDs...", flush=True)
movie_stubs = []
for page in range(1, PAGES_TO_FETCH + 1):
    url = f"{BASE_URL}/discover/movie?api_key={API_KEY}&sort_by=popularity.desc&page={page}"
    try:
        res = requests.get(url, timeout=10)
        if res.status_code == 200:
            movie_stubs.extend(res.json().get('results', []))
    except Exception as e:
        print(f"Error on page {page}", file=sys.stderr)

print(f"Discovered {len(movie_stubs)} movies. Stage 2/3: Fetching exact details...", flush=True)

movies_data = []
credits_data = []

def fetch_details(movie):
    movie_id = movie['id']
    url = f"{BASE_URL}/movie/{movie_id}?api_key={API_KEY}&append_to_response=keywords,credits"
    try:
        res = requests.get(url, timeout=10)
        if res.status_code != 200:
            return None
    except:
        return None
        
    det_data = res.json()
    
    genres = json.dumps(det_data.get('genres', []))
    kws = det_data.get('keywords', {}).get('keywords', [])
    keywords = json.dumps(kws)
    
    m_row = {
        "movie_id": movie_id,
        "title": movie.get("title", ""),
        "overview": movie.get("overview", ""),
        "genres": genres,
        "keywords": keywords,
        "popularity": movie.get("popularity", 0),
        "vote_average": movie.get("vote_average", 0),
        "vote_count": movie.get("vote_count", 0),
        "budget": det_data.get("budget", 0),
        "revenue": det_data.get("revenue", 0),
        "runtime": det_data.get("runtime", 0),
        "release_date": movie.get("release_date", "")
    }
    
    cast = json.dumps(det_data.get('credits', {}).get('cast', [])[:5])
    crew = json.dumps([c for c in det_data.get('credits', {}).get('crew', []) if c.get('job') in ['Director', 'Writer']])
    c_row = {
        "movie_id": movie_id,
        "title": movie.get("title", ""),
        "cast": cast,
        "crew": crew
    }
    return m_row, c_row

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = {executor.submit(fetch_details, m): m for m in movie_stubs}
    count = 0
    for future in as_completed(futures):
        res = future.result()
        if res:
            m_row, c_row = res
            movies_data.append(m_row)
            credits_data.append(c_row)
        count += 1
        if count % 250 == 0:
            print(f"Processed {count}/{len(movie_stubs)}...", flush=True)

print("Saving CSV files...", flush=True)
pd.DataFrame(movies_data).to_csv("data/movies.csv", index=False)
pd.DataFrame(credits_data).to_csv("data/credits.csv", index=False)

print(f"Successfully saved {len(movies_data)} popular movies!", flush=True)
print("Stage 3/3: Retraining recommendation similarities...", flush=True)

# Train the model with the 5000 dataset
exit_code = os.system(".venv/bin/python -m src.model --vectorizer tfidf --force")
if exit_code == 0:
    print("Done! Ready to use.", flush=True)
else:
    print("Training failed.", file=sys.stderr)
