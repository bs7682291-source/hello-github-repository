
# ============================================================
# MOVIE RECOMMENDATION SYSTEM
# Third-Year Individual Computing Science Project
# Item-Based Collaborative Filtering using KNN
# Streamlit Website with Real TMDB Movie Posters
# ============================================================

# STEP 1: IMPORT REQUIRED LIBRARIES

import streamlit as st
import pandas as pd
import joblib
import requests

from pathlib import Path


# ============================================================
# STEP 2: CONFIGURE STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)


# ============================================================
# STEP 3: DEFINE PROJECT FILE PATHS
# ============================================================

# app.py is inside the notebooks folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Location of the saved KNN model
MODEL_PATH = (
    PROJECT_DIR
    / "notebooks"
    / "models"
    / "movie_knn_model_final.joblib"
)

# Location of MovieLens movie information
MOVIES_PATH = (
    PROJECT_DIR
    / "raw_data"
    / "ml-latest-small"
    / "movies.csv"
)

# Location of MovieLens TMDB links
LINKS_PATH = (
    PROJECT_DIR
    / "raw_data"
    / "ml-latest-small"
    / "links.csv"
)


# ============================================================
# STEP 4: LOAD SAVED KNN MODEL
# ============================================================

@st.cache_resource
def load_model():

    # Load the trained KNN model
    saved = joblib.load(MODEL_PATH)

    # The saved file should contain the model,
    # movie-user matrix and sparse matrix
    return (
        saved["model"],
        saved["matrix"],
        saved["sparse_matrix"]
    )


# ============================================================
# STEP 5: LOAD MOVIELENS DATASET
# ============================================================

@st.cache_data
def load_movies():

    # Read the original MovieLens movies.csv file
    movies = pd.read_csv(MOVIES_PATH)

    # Read TMDB IDs from links.csv
    links = pd.read_csv(LINKS_PATH)

    # Ensure movie IDs have matching data types
    movies["movieId"] = pd.to_numeric(
        movies["movieId"]
    )

    links["movieId"] = pd.to_numeric(
        links["movieId"]
    )

    # Add TMDB IDs to the movies DataFrame
    movies = movies.merge(
        links[["movieId", "tmdbId"]],
        on="movieId",
        how="left"
    )

    return movies


# ============================================================
# STEP 5B: LOAD MOVIELENS USER RATINGS
# ============================================================

@st.cache_data
def load_ratings():
    ratings_path = PROJECT_DIR / "raw_data" / "ml-latest-small" / "ratings.csv"
    data = pd.read_csv(ratings_path)
    required = {"userId", "movieId", "rating"}
    if not required.issubset(data.columns):
        raise ValueError("ratings.csv must contain userId, movieId and rating")
    return data


# ============================================================
# STEP 6: LOAD THE MODEL AND DATA
# ============================================================

try:

    knn_model, movie_user_matrix, sparse_matrix = (
        load_model()
    )

    movies = load_movies()
    ratings = load_ratings()

except Exception as error:

    st.error(
        "Unable to load the movie recommendation system."
    )

    st.exception(error)
    st.stop()


# ============================================================
# STEP 7: LOAD TMDB API KEY
# ============================================================

# Read API key from .streamlit/secrets.toml
try:
    TMDB_API_KEY = st.secrets["TMDB_API_KEY"]

except (KeyError, FileNotFoundError):
    TMDB_API_KEY = None


# ============================================================
# STEP 8: FETCH REAL MOVIE POSTERS FROM TMDB
# ============================================================

@st.cache_data(ttl=86400)
def fetch_poster(tmdb_id):

    # Return no poster if the movie has no TMDB ID
    if pd.isna(tmdb_id):
        return None

    # Check whether API key is available
    if not TMDB_API_KEY:
        return None

    # TMDB movie details API
    url = (
        "https://api.themoviedb.org/3/movie/"
        + str(int(tmdb_id))
    )

    try:

        # Request movie details from TMDB
        response = requests.get(
            url,
            params={
                "api_key": TMDB_API_KEY
            },
            timeout=10
        )

        # Raise an error for unsuccessful requests
        response.raise_for_status()

        # Convert API response to JSON
        movie_data = response.json()

        # Get the poster path
        poster_path = movie_data.get("poster_path")

        if poster_path:

            # Build the full movie poster URL
            return (
                "https://image.tmdb.org/t/p/w500"
                + poster_path
            )

    except (requests.RequestException, ValueError):
        return None

    return None



# ============================================================
# STEP 8B: FETCH MOVIE DETAILS FROM TMDB
# ============================================================

@st.cache_data(ttl=86400)
def fetch_movie_details(tmdb_id):

    # Check if TMDB ID and API key are available
    if pd.isna(tmdb_id) or not TMDB_API_KEY:
        return None

    try:
        # Create the TMDB API URL
        url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"

        # Request movie details
        response = requests.get(
            url,
            params={"api_key": TMDB_API_KEY},
            timeout=10
        )

        response.raise_for_status()

        # Return movie details as JSON
        return response.json()

    except (requests.RequestException, ValueError):
        return None


# ============================================================
# STEP 9: CREATE THE MOVIE RECOMMENDATION FUNCTION
# ============================================================

def recommend_movies(movie_title, top_n=10, genre="All Genres"):

    # Search movie titles without case sensitivity
    matches = movies[
        movies["title"].str.contains(
            movie_title,
            case=False,
            regex=False,
            na=False
        )
    ]

    # Only use movies included in the trained model
    matches = matches[
        matches["movieId"].isin(
            movie_user_matrix.index
        )
    ]

    # Return empty results if no movie is found
    if matches.empty:
        return None, pd.DataFrame()

    # Select the first matching movie
    selected_movie = matches.iloc[0]

    selected_id = selected_movie["movieId"]

    # Find the selected movie's row in the matrix
    movie_position = movie_user_matrix.index.get_loc(
        selected_id
    )

    # Retrieve enough neighbours to exclude the input movie
    # When filtering, search the full model to find enough matching genres.
    neighbour_count = len(movie_user_matrix) if genre != "All Genres" else min(
        top_n + 1, len(movie_user_matrix)
    )

    # Find the nearest movies using the trained KNN model
    distances, indices = knn_model.kneighbors(
        sparse_matrix[movie_position],
        n_neighbors=neighbour_count
    )

    # Create a lookup table for movie information
    movie_lookup = movies.set_index("movieId")

    recommendations = []

    # Process the nearest neighbours
    for distance, index in zip(
        distances[0],
        indices[0]
    ):

        # Convert matrix position to MovieLens movie ID
        movie_id = movie_user_matrix.index[index]

        # Exclude the movie that was searched
        if movie_id == selected_id:
            continue

        # Skip movies missing from the metadata
        if movie_id not in movie_lookup.index:
            continue

        movie_info = movie_lookup.loc[movie_id]
        if genre != "All Genres" and genre not in str(movie_info["genres"]).split("|"):
            continue

        # Convert cosine distance into similarity
        similarity = 1 - float(distance)

        # Save the recommendation information
        recommendations.append({

            "Movie": movie_info["title"],

            "Genres": movie_info["genres"],

            "Similarity": round(similarity, 4),

            "tmdbId": movie_info["tmdbId"]

        })

        # Stop after collecting the requested number
        if len(recommendations) >= top_n:
            break

    return (
        selected_movie["title"],
        pd.DataFrame(recommendations)
    )


# ============================================================
# STEP 10: WEBSITE HEADER
# ============================================================

st.title("🎬 Movie Recommendation System")

st.markdown(
    """
    Discover movies using **Item-Based Collaborative
    Filtering**, **K-Nearest Neighbours (KNN)** and
    **Cosine Similarity**.
    """
)

st.divider()


# ============================================================
# STEP 11: DISPLAY PROJECT STATISTICS
# ============================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Movies in Dataset",
        f"{len(movies):,}"
    )

with col2:
    st.metric(
        "Movies in KNN Model",
        f"{len(movie_user_matrix):,}"
    )

with col3:
    st.metric(
        "Recommendation Algorithm",
        "KNN"
    )



# ============================================================
# STEP 12: SEARCHABLE MOVIE DROPDOWN
# ============================================================

# One genre filter shared by similar and personalised recommendations.
all_genres = sorted({g for value in movies["genres"].dropna() for g in str(value).split("|")
                     if g and g != "(no genres listed)"})
selected_genre = st.selectbox("🎭 Filter recommendations by genre", ["All Genres"] + all_genres,
                              key="recommendation_genre")
st.caption("Choose a genre, then click the recommendation button to refresh the results.")

st.subheader("🔎 Find Movies You May Like")

# Show only movies supported by the trained KNN model
available_movies = movies[
    movies["movieId"].isin(movie_user_matrix.index)
].copy()

# Sort movies alphabetically
movie_options = sorted(
    available_movies["title"].dropna().unique()
)

# Searchable dropdown
selected_movie = st.selectbox(
    "Search or select a movie:",
    options=movie_options,
    index=None,
    placeholder="Type a movie name, e.g. Toy Story"
)

# Keep the existing recommendation button working
movie_name = selected_movie if selected_movie else ""



# ============================================================
# STEP 12B: DISPLAY SELECTED MOVIE DETAILS
# ============================================================

if selected_movie:

    # Find the selected movie in the dataset
    selected_row = available_movies[
        available_movies["title"] == selected_movie
    ].iloc[0]

    # Get details from TMDB
    details = fetch_movie_details(
        selected_row["tmdbId"]
    )

    if details:

        st.subheader("🎥 Selected Movie Details")

        poster_col, info_col = st.columns([1, 3])

        with poster_col:
            poster = fetch_poster(
                selected_row["tmdbId"]
            )

            if poster:
                st.image(
                    poster,
                    use_container_width=True
                )

        with info_col:
            st.markdown(
                f"### {details.get('title', selected_movie)}"
            )

            st.write(
                "**Release Date:**",
                details.get("release_date") or "Unknown"
            )

            rating = details.get("vote_average") or 0
            st.write(
                "**TMDB Rating:**",
                f"{rating:.1f}/10"
            )

            genres = ", ".join(
                genre["name"]
                for genre in details.get("genres", [])
            )

            st.write(
                "**Genres:**",
                genres or "Unknown"
            )

            st.write("**Overview:**")
            st.write(
                details.get("overview")
                or "No description available."
            )

    else:
        st.info(
            "Movie details are currently unavailable."
        )


# ============================================================
# FAVOURITES: SESSION-BASED SAVING (NO DATABASE REQUIRED)
# ============================================================
# Favourites persist across Streamlit reruns in this browser session.
# They are not permanently stored after the session ends.
if "favourite_movies" not in st.session_state:
    st.session_state.favourite_movies = {}

# Keep recommendation results visible when a favourite button is clicked.
if "similar_results" not in st.session_state:
    st.session_state.similar_results = None
if "personal_results" not in st.session_state:
    st.session_state.personal_results = None

movie_metadata = movies.drop_duplicates("movieId").set_index("movieId")

def toggle_favourite(movie_title):
    """Add or remove a movie using its MovieLens movie ID."""
    found = movies[movies["title"] == movie_title]
    if found.empty:
        return
    item = found.iloc[0]
    movie_id = int(item["movieId"])
    if movie_id in st.session_state.favourite_movies:
        del st.session_state.favourite_movies[movie_id]
    else:
        st.session_state.favourite_movies[movie_id] = {
            "Movie": str(item["title"]),
            "Genres": str(item["genres"]),
            "tmdbId": item["tmdbId"],
        }

def favourite_button(movie_title, key):
    found = movies[movies["title"] == movie_title]
    if found.empty:
        return
    movie_id = int(found.iloc[0]["movieId"])
    is_saved = movie_id in st.session_state.favourite_movies
    st.button(
        "♥ Remove Favourite" if is_saved else "♡ Add to Favourites",
        key=key,
        on_click=toggle_favourite,
        args=(movie_title,),
        use_container_width=True,
    )


# ============================================================
# STEP 13: RECOMMENDATION BUTTON
# ============================================================

if st.button(
    "Get 10 Recommendations",
    type="primary"
):

    # Check whether a movie name was entered
    if not movie_name.strip():

        st.warning(
            "Please enter a movie name."
        )

    else:

        # Generate movie recommendations
        selected_title, recommendations = (
            recommend_movies(
                movie_name.strip(),
                top_n=10,
                genre=selected_genre
            )
        )

        # Display a message if no matches are found
        st.session_state.similar_results = (selected_title, recommendations, selected_genre)

if st.session_state.similar_results is not None:
    selected_title, recommendations, results_genre = st.session_state.similar_results
    if recommendations.empty:

        st.warning(
            "Movie not found in the trained model. "
            "Please try another movie or choose All Genres."
        )

    else:

        st.success(
            f"Movies similar to: {selected_title} | Genre: {results_genre}"
        )

        st.subheader(
            "🎥 Top 10 Recommended Movies"
        )

        # =================================================
        # STEP 14: DISPLAY REAL MOVIE POSTER CARDS
        # =================================================

        # Display 5 movie cards per row
        for start in range(
            0,
            len(recommendations),
            5
        ):

            columns = st.columns(5)

            movie_group = recommendations.iloc[
                start:start + 5
            ]

            for col, (_, movie) in zip(
                columns,
                movie_group.iterrows()
            ):

                with col:

                    # Fetch the real movie poster
                    poster_url = fetch_poster(
                        movie["tmdbId"]
                    )

                    # Display poster if available
                    if poster_url:

                        st.image(
                            poster_url,
                            use_container_width=True
                        )

                    else:

                        st.info(
                            "🎬 Poster unavailable"
                        )

                    # Display movie title
                    st.markdown(
                        f"**{movie['Movie']}**"
                    )

                    # Display similarity percentage
                    st.caption(
                        "Similarity: "
                        f"{movie['Similarity']:.2%}"
                    )

                    # Display movie genres
                    st.caption(
                        movie["Genres"].replace(
                            "|",
                            " • "
                        )
                    )

                    favourite_button(movie["Movie"], key=f"similar_fav_{movie['Movie']}")

        # =================================================
        # STEP 15: OPTIONAL RESULTS TABLE
        # =================================================

        with st.expander(
            "View Recommendation Results Table"
        ):

            st.dataframe(
                recommendations[
                    ["Movie", "Genres", "Similarity"]
                ],
                use_container_width=True,
                hide_index=True
            )

        st.info(
            "Similarity scores are calculated using "
            "cosine similarity between movie rating patterns."
        )


    # ============================================================
# STEP 15B: PERSONALISED RECOMMENDATIONS USING ITEM-BASED KNN
# ============================================================

def recommend_for_user(user_id, top_n=10, genre="All Genres"):
    """Aggregate similar movies from a user's highly rated movies.

    This is ITEM-based collaborative filtering, not user-based KNN.
    Movies already rated by the user are excluded.
    """
    user_history = ratings[ratings["userId"] == user_id].copy()
    if user_history.empty:
        return pd.DataFrame()

    seen = set(user_history["movieId"].astype(int))
    # Prefer strongly liked movies, and optionally the most recent ones.
    liked = user_history[user_history["rating"] >= 4.0].copy()
    liked = liked[liked["movieId"].isin(movie_user_matrix.index)]
    if liked.empty:
        return pd.DataFrame()
    sort_columns = ["rating"] + (["timestamp"] if "timestamp" in liked.columns else [])
    liked = liked.sort_values(sort_columns, ascending=False).head(30)

    # Add similarity-weighted evidence from each liked movie.
    candidate_scores = {}
    candidate_support = {}
    n_neighbours = min(41, len(movie_user_matrix))
    for seed in liked.itertuples(index=False):
        seed_id = int(seed.movieId)
        row_number = movie_user_matrix.index.get_loc(seed_id)
        distances, neighbour_rows = knn_model.kneighbors(
            sparse_matrix[row_number], n_neighbors=n_neighbours
        )
        for distance, neighbour_row in zip(distances[0], neighbour_rows[0]):
            candidate_id = int(movie_user_matrix.index[neighbour_row])
            if candidate_id in seen:
                continue
            similarity = max(0.0, 1.0 - float(distance))
            if similarity <= 0:
                continue
            weight = (float(seed.rating) - 3.0) * similarity
            candidate_scores[candidate_id] = candidate_scores.get(candidate_id, 0.0) + weight
            candidate_support[candidate_id] = candidate_support.get(candidate_id, 0) + 1

    if not candidate_scores:
        return pd.DataFrame()

    # Normalise scores by the number of liked seed movies, then rank.
    # These are relative ranking scores, NOT probabilities or cosine similarity.
    seed_count = len(liked)
    ordered = sorted(candidate_scores, key=lambda mid: candidate_scores[mid], reverse=True)
    movie_lookup = movies.drop_duplicates("movieId").set_index("movieId")
    output = []
    for movie_id in ordered:
        if movie_id not in movie_lookup.index:
            continue
        info = movie_lookup.loc[movie_id]
        if genre != "All Genres" and genre not in str(info["genres"]).split("|"):
            continue
        output.append({
            "Movie": info["title"],
            "Genres": info["genres"],
            "Score": round(candidate_scores[movie_id] / seed_count, 4),
            "tmdbId": info["tmdbId"],
        })
        if len(output) == top_n:
            break
    return pd.DataFrame(output)


st.divider()
st.subheader("👤 Personalised Recommendations")
st.write(
    "Choose a MovieLens user ID. Recommendations are based on movies "
    "this user rated 4 stars or higher. Already-rated movies are excluded."
)
user_options = sorted(ratings["userId"].dropna().unique().tolist())
chosen_user = st.selectbox("Select MovieLens User ID", user_options, index=None,
                           placeholder="Choose a user ID, e.g. 42")
if st.button("Get Personalised Recommendations", type="primary"):
    if chosen_user is None:
        st.warning("Please select a user ID first.")
   

    else:
        with st.spinner("Finding movies based on this user's ratings..."):
            personal = recommend_for_user(chosen_user, top_n=10, genre=selected_genre)

        # TEST 9: Previously rated movie exclusion
        rated_ids = set(
            ratings.loc[ratings["userId"] == chosen_user, "movieId"].astype(int)
        )

        rated_titles = set(
            movies.loc[movies["movieId"].isin(rated_ids), "title"]
        )

        recommended_titles = set(personal["Movie"]) if not personal.empty else set()

        duplicates = recommended_titles.intersection(rated_titles)

        if personal.empty:
            st.warning("TEST INCONCLUSIVE: No recommendations generated.")
        elif duplicates:
            st.error(f"TEST FAILED: Already rated movies: {duplicates}")
        else:
            st.success("TEST PASSED: No previously rated movies recommended.")

        st.session_state.personal_results = (chosen_user, personal, selected_genre)

if st.session_state.personal_results is not None:
    shown_user, personal, results_genre = st.session_state.personal_results
    if personal.empty:
        st.info("No recommendations for this user and genre. Try All Genres or a different user.")
    else:
        st.success(f"Top {len(personal)} personalised recommendations for User {shown_user} | Genre: {results_genre}")
        for start in range(0, len(personal), 5):
            cols = st.columns(5)
            for col, (_, item) in zip(cols, personal.iloc[start:start + 5].iterrows()):
                with col:
                    poster = fetch_poster(item["tmdbId"])
                    if poster:
                        st.image(poster, use_container_width=True)
                    else:
                        st.info("🎬 Poster unavailable")
                    st.markdown(f"**{item['Movie']}**")
                    st.caption(f"Ranking score: {item['Score']:.3f}")
                    st.caption(str(item["Genres"]).replace("|", " • "))
                    favourite_button(item["Movie"], key=f"personal_fav_{item['Movie']}")
        with st.expander("View Personalised Recommendation Table"):
            st.dataframe(personal[["Movie", "Genres", "Score"]],
                         use_container_width=True, hide_index=True)
        st.caption("Ranking scores combine cosine similarities from the user's liked movies; "
                   "they are not predicted star ratings or probabilities.")

# ============================================================
# MY FAVOURITES SECTION
# ============================================================
st.divider()
st.subheader("♥ My Favourite Movies")
st.caption("Saved for this Streamlit browser session. For permanent favourites, database storage can be added later.")
if not st.session_state.favourite_movies:
    st.info("No favourites yet. Click 'Add to Favourites' on a recommended movie.")
else:
    saved_items = list(st.session_state.favourite_movies.items())
    st.write(f"You have saved **{len(saved_items)}** movie(s).")
    for start in range(0, len(saved_items), 5):
        cols = st.columns(5)
        for col, (movie_id, item) in zip(cols, saved_items[start:start + 5]):
            with col:
                poster = fetch_poster(item["tmdbId"])
                if poster:
                    st.image(poster, use_container_width=True)
                else:
                    st.info("🎬 Poster unavailable")
                st.markdown(f"**{item['Movie']}**")
                st.caption(item["Genres"].replace("|", " • "))
                st.button("Remove", key=f"remove_saved_{movie_id}",
                          on_click=toggle_favourite, args=(item["Movie"],),
                          use_container_width=True)


# ============================================================
# STEP 16: FOOTER AND TMDB ATTRIBUTION
# ============================================================

st.divider()

st.caption(
    "Third-Year Computing Science Project | "
    "MovieLens Dataset | Item-Based KNN"
)

st.caption(
    "This product uses the TMDB API but is not "
    "endorsed or certified by TMDB."
)
