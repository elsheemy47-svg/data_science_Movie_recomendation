import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src.data_loader import load_boxoffice, load_imdb
from src.recommender import DEFAULT_CONFIGS, MovieRecommender, evaluate_configs


@pytest.fixture(scope="module")
def rec():
    return MovieRecommender(load_imdb())


def test_data_clean():
    df = load_imdb()
    assert df["Title"].is_unique and len(df) >= 990
    assert not load_boxoffice().isna().any().any()


def test_similarity_properties(rec):
    s = rec.sim
    assert np.allclose(s, s.T, atol=1e-9)
    assert (s >= -1e-9).all() and (s <= 1 + 1e-9).all()
    assert np.allclose(np.diag(s), 1.0)


def test_recommend_excludes_query_and_respects_filters(rec):
    out = rec.recommend("Inception", n=10, min_rating=7.5, year_range=(2010, 2016))
    assert "Inception" not in out["Title"].tolist()
    assert len(out) == 10 and (out["Rating"] >= 7.5).all() and out["Year"].between(2010, 2016).all()
    assert out["Score"].is_monotonic_decreasing


def test_fuzzy_title(rec):
    assert rec.resolve_title("the dark knigth") == "The Dark Knight"
    with pytest.raises(KeyError):
        rec.resolve_title("zzzzzzzzzzzzzz qqqq")


def test_profile_excludes_liked(rec):
    liked = ["The Dark Knight", "Whiplash"]
    out = rec.recommend_for_profile(liked, n=10)
    assert not set(liked) & set(out["Title"])


def test_hidden_gems_min_votes(rec):
    assert (rec.hidden_gems(20)["Votes"] >= 5000).all()


def test_real_configs_beat_random(rec):
    t = evaluate_configs(rec, {k: DEFAULT_CONFIGS[k] for k in ("plot+genre", "full content")}, k=5)
    assert t.loc["full content", "genre_jaccard@5"] > t.loc["random", "genre_jaccard@5"] * 2


def test_default_vote_floor(rec):
    assert (rec.recommend("Whiplash", n=20)["Title"].map(rec.df.set_index("Title")["Votes"]) >= 1000).all()
