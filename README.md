# Movie Recommendation System — Item-Based Collaborative Filtering

Third-year Computing Science project using MovieLens Latest Small, scikit-learn item-based KNN (cosine distance), and a Streamlit interface.

## Features
- Similar-movie recommendations from a selected MovieLens movie
- Personalised recommendations for MovieLens user IDs, excluding previously rated movies
- Genre filtering, TMDB posters and movie details (when API is configured)
- Session-based favourite movies (not permanent)
- Offline comparison against a popularity baseline using Precision@10 and Recall@10

## Project files required
Place the app and evaluation script in `notebooks/`. Keep the previously trained model at `notebooks/models/movie_knn_model_final.joblib`. Extract MovieLens Latest Small so `raw_data/ml-latest-small/movies.csv`, `ratings.csv`, `links.csv`, and `tags.csv` exist.

The provided cleanup package does **not** include the model or MovieLens data. Keep your existing files.

## Setup on Windows (PowerShell)
From the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `.venv` already exists, skip creating it. You do not need to activate it.

## TMDB API (optional)
Create `.streamlit/secrets.toml` in the project root:

```toml
TMDB_API_KEY = "YOUR_OWN_TMDB_API_KEY"
```

Never commit or share your real API key. If posters or details are unavailable, recommendations still work without TMDB.

## Run the website
```powershell
.\.venv\Scripts\python.exe -m streamlit run notebooks/app.py
```

Open the Local URL printed in the terminal.

## Run offline evaluation
```powershell
.\.venv\Scripts\python.exe notebooks/evaluate_model.py
```

Evaluation results are written to `outputs/evaluation/`. This script trains its own evaluation-only model using training ratings, separate from the saved full-data website model.

## Known limitations
- Favourites are held in Streamlit session state; they are not saved permanently.
- The website uses CSV files and a saved model, not live MySQL queries.
- New users and movies absent from the trained matrix have cold-start limitations.
- The movie-title lookup is not a guaranteed unique identifier for duplicate titles.
- The saved model must be generated and supplied separately.

## Final submission checklist
- Verify the website and genre filtering manually.
- Test invalid selections and previously rated exclusion.
- Save evaluation CSV and chart as evidence.
- Keep API credentials private.
- Include dataset attribution and your university-required report, references, and diagrams.
