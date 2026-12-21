"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

IMDB_CSV = DATA / "IMDB-Movie-Data.csv"
REGRESSION_CSV = DATA / "Movie_regression.csv"
CLASSIFICATION_CSV = DATA / "Movie_classification.csv"

RANDOM_STATE = 42
