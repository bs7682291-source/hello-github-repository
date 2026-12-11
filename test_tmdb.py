
# ============================================================
# TMDB API CONNECTION TEST
# Movie Recommendation System
# ============================================================

# Import required libraries
import requests
import tomllib
from pathlib import Path

# ------------------------------------------------------------
# STEP 1: Locate the main project folder
# ------------------------------------------------------------

# test_tmdb.py should be in the main project folder
project_dir = Path(__file__).resolve().parent

# Find the Streamlit secrets file
secrets_path = project_dir / ".streamlit" / "secrets.toml"

# ------------------------------------------------------------
# STEP 2: Load the API key
# ------------------------------------------------------------

if not secrets_path.exists():
    print("ERROR: secrets.toml file not found!")
    print("Expected location:", secrets_path)
    raise SystemExit(1)

# Read the API key without displaying it
with open(secrets_path, "rb") as file:
    secrets = tomllib.load(file)

api_key = secrets.get("TMDB_API_KEY")

if not api_key or api_key.startswith("YOUR_"):
    print("ERROR: Please add your actual TMDB API key.")
    raise SystemExit(1)

print("TMDB API key loaded successfully!")

# ------------------------------------------------------------
# STEP 3: Request movie information from TMDB
# ------------------------------------------------------------

# TMDB ID 862 represents Toy Story (1995)
movie_id = 862

url = f"https://api.themoviedb.org/3/movie/{movie_id}"

try:
    response = requests.get(
        url,
        params={"api_key": api_key},
        timeout=15
    )

    # Check whether TMDB accepted the request
    response.raise_for_status()

    movie = response.json()

    # --------------------------------------------------------
    # STEP 4: Display the test results
    # --------------------------------------------------------

    print("\nTMDB CONNECTION SUCCESSFUL!")
    print("Movie:", movie.get("title"))
    print("Release date:", movie.get("release_date"))

    poster_path = movie.get("poster_path")

    if poster_path:
        poster_url = (
            "https://image.tmdb.org/t/p/w500"
            + poster_path
        )

        print("Poster available: Yes")
        print("Poster URL:", poster_url)

    else:
        print("Poster available: No")

except requests.RequestException as error:
    print("TMDB API connection failed!")
    print("Error:", error)
