"""Loading and cleaning of the two movie datasets.

* IMDB Top 1000 (2006-2016)  -> analysis + recommendation
* Box-office dataset (506)   -> predictive modelling (regression / classification)
"""
import pandas as pd

from .config import CLASSIFICATION_CSV, IMDB_CSV, REGRESSION_CSV


def load_imdb() -> pd.DataFrame:
    """Return the cleaned IMDB table.

    Cleaning steps
    - friendlier column names
    - duplicate titles dropped (keeps the best-ranked copy)
    - list-valued helper columns for genres / actors
    - `Gap` = audience rating (x10) minus Metascore; positive => audience likes it more than critics
    Missing Revenue / Metascore are left as NaN on purpose (never imputed with fake values).
    """
    df = pd.read_csv(IMDB_CSV)
    df = df.rename(columns={"Runtime (Minutes)": "Runtime", "Revenue (Millions)": "Revenue"})
    df = df.drop_duplicates("Title").reset_index(drop=True)
    df["Genres"] = df["Genre"].str.split(",")
    df["ActorList"] = df["Actors"].str.split(", ")
    df["PrimaryGenre"] = df["Genres"].str[0]
    df["Gap"] = df["Rating"] * 10 - df["Metascore"]
    return df


def _clean_boxoffice(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().replace("_ ", "_").replace(" ", "_") for c in df.columns]
    df["Time_taken"] = df["Time_taken"].fillna(df["Time_taken"].median())
    df["Is3D"] = (df["3D_available"].str.upper() == "YES").astype(int)
    return df.drop(columns="3D_available")


def load_boxoffice() -> pd.DataFrame:
    """506 films with budget / marketing / ratings and the `Collection` target."""
    return _clean_boxoffice(pd.read_csv(REGRESSION_CSV))


def load_boxoffice_classification() -> pd.DataFrame:
    """Same films plus the binary target `Start_Tech_Oscar`."""
    return _clean_boxoffice(pd.read_csv(CLASSIFICATION_CSV))

