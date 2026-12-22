"""Hybrid content-based movie recommender.

Similarity between two films is a weighted average of four cosine similarities:

    description  (TF-IDF on plot text, 1-2 grams)
    genre        (binary bag of genres)
    director     (binary one-hot)
    actors       (binary bag of the 4 billed actors)

The final ranking score blends that similarity with a *quality prior*
(an IMDB-style Bayesian weighted rating) so that, between two equally similar
films, the better-rated one wins:

    score = (1 - alpha) * similarity + alpha * quality

The catalogue has no user-interaction data, so this is a pure content-based
system; `evaluate_configs` therefore uses proxy metrics (see its docstring).
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

DEFAULT_WEIGHTS = {"description": 1.0, "genre": 1.0, "director": 0.5, "actors": 0.5}


def _block_matrices(df: pd.DataFrame) -> dict:
    desc = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True
    ).fit_transform(df["Description"])
    genre = CountVectorizer(
        analyzer=lambda s: [g.strip() for g in s.split(",")], binary=True
    ).fit_transform(df["Genre"])
    director = CountVectorizer(analyzer=lambda s: [s.strip()], binary=True).fit_transform(df["Director"])
    actors = CountVectorizer(
        analyzer=lambda s: [a.strip() for a in s.split(",")], binary=True
    ).fit_transform(df["Actors"])
    return {
        name: normalize(m)
        for name, m in [("description", desc), ("genre", genre), ("director", director), ("actors", actors)]
    }


def weighted_rating(df: pd.DataFrame, quantile: float = 0.5) -> pd.Series:
    """IMDB Bayesian average: shrinks ratings of films with few votes toward the global mean."""
    c = df["Rating"].mean()
    m = df["Votes"].quantile(quantile)
    v, r = df["Votes"], df["Rating"]
    return (v / (v + m)) * r + (m / (v + m)) * c


@dataclass
class MovieRecommender:
    df: pd.DataFrame
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    alpha: float = 0.15

    def __post_init__(self):
        self.df = self.df.reset_index(drop=True)
        blocks = _block_matrices(self.df)
        self.blocks = blocks
        self.block_sims = {k: (m @ m.T).toarray() for k, m in blocks.items()}
        wr = weighted_rating(self.df)
        self.quality = ((wr - wr.min()) / (wr.max() - wr.min())).to_numpy()
        self.sim = self.similarity_matrix(self.weights)
        self._titles = self.df["Title"].tolist()
        self._idx = {t: i for i, t in enumerate(self._titles)}

    # ------------------------------------------------------------------ helpers
    def similarity_matrix(self, weights: dict) -> np.ndarray:
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("weights must sum to a positive number")
        return sum(w * self.block_sims[k] for k, w in weights.items()) / total

    def resolve_title(self, title: str) -> str:
        """Exact match, else case-insensitive, else closest fuzzy match."""
        if title in self._idx:
            return title
        lower = {t.lower(): t for t in self._titles}
        if title.lower() in lower:
            return lower[title.lower()]
        close = difflib.get_close_matches(title.lower(), list(lower), n=1, cutoff=0.6)
        if not close:
            raise KeyError(f"No movie similar to '{title}' in the catalogue")
        return lower[close[0]]

    def _why(self, i: int, j: int) -> str:
        a, b = self.df.iloc[i], self.df.iloc[j]
        parts = []
        g = [x for x in a["Genres"] if x in b["Genres"]]
        if g:
            parts.append("genres: " + "/".join(g))
        if a["Director"] == b["Director"]:
            parts.append(f"same director ({a['Director']})")
        shared = [x for x in a["ActorList"] if x in b["ActorList"]]
        if shared:
            parts.append("shared cast: " + ", ".join(shared))
        if self.block_sims["description"][i, j] > 0.08:
            parts.append("similar plot")
        return "; ".join(parts) or "overall similarity"

    def _filter_mask(self, min_rating=None, year_range=None, genres=None, max_runtime=None, min_votes=1000):
        d = self.df
        mask = np.ones(len(d), dtype=bool)
        if min_rating is not None:
            mask &= (d["Rating"] >= min_rating).to_numpy()
        if year_range is not None:
            mask &= d["Year"].between(*year_range).to_numpy()
        if genres:
            mask &= d["Genres"].apply(lambda g: any(x in g for x in genres)).to_numpy()
        if max_runtime is not None:
            mask &= (d["Runtime"] <= max_runtime).to_numpy()
        if min_votes is not None:
            mask &= (d["Votes"] >= min_votes).to_numpy()
        return mask

    def _format(self, idx, sim_vec, score_vec, why_from=None):
        out = self.df.iloc[idx][["Title", "Year", "Genre", "Director", "Rating", "Metascore"]].copy()
        out["Similarity"] = sim_vec[idx].round(3)
        out["Score"] = score_vec[idx].round(3)
        if why_from is not None:
            out["Why"] = [self._why(why_from, j) for j in idx]
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------ public API
    def recommend(self, title: str, n: int = 10, alpha: float | None = None, **filters) -> pd.DataFrame:
        """Films most similar to `title` (fuzzy-matched).

        Filters: min_rating, year_range, genres, max_runtime, min_votes (default 1000 so that films with
        a handful of votes are not recommended on the strength of a meaningless rating; pass None to disable).
        """
        alpha = self.alpha if alpha is None else alpha
        i = self._idx[self.resolve_title(title)]
        sim = self.sim[i]
        score = (1 - alpha) * sim + alpha * self.quality
        mask = self._filter_mask(**filters)
        mask[i] = False
        cand = np.where(mask)[0]
        top = cand[np.argsort(-score[cand])[:n]]
        return self._format(top, sim, score, why_from=i)

    def recommend_for_profile(self, liked: list[str], disliked: list[str] | None = None, n: int = 10,
                              alpha: float | None = None, **filters) -> pd.DataFrame:
        """Taste-profile recommendations: mean similarity to liked films minus a penalty for disliked ones."""
        alpha = self.alpha if alpha is None else alpha
        liked_i = [self._idx[self.resolve_title(t)] for t in liked]
        disliked_i = [self._idx[self.resolve_title(t)] for t in (disliked or [])]
        sim = self.sim[liked_i].mean(axis=0)
        if disliked_i:
            sim = sim - 0.5 * self.sim[disliked_i].mean(axis=0)
        score = (1 - alpha) * sim + alpha * self.quality
        mask = self._filter_mask(**filters)
        mask[liked_i + disliked_i] = False
        cand = np.where(mask)[0]
        top = cand[np.argsort(-score[cand])[:n]]
        out = self._format(top, sim, score)
        out["Closest liked film"] = [self._titles[liked_i[int(np.argmax(self.sim[liked_i][:, j]))]] for j in top]
        return out

    def hidden_gems(self, n: int = 10, min_rating: float = 7.5, max_vote_quantile: float = 0.5,
                    min_votes: int = 5_000) -> pd.DataFrame:
        """Highly rated films that comparatively few people voted on.

        `min_votes` guards against meaningless ratings (a film with 61 votes proves nothing).
        """
        d = self.df
        cutoff = d["Votes"].quantile(max_vote_quantile)
        g = d[(d["Rating"] >= min_rating) & (d["Votes"] <= cutoff) & (d["Votes"] >= min_votes)]
        return g.sort_values(["Rating", "Metascore"], ascending=False).head(n)[
            ["Title", "Year", "Genre", "Director", "Rating", "Votes", "Metascore"]
        ].reset_index(drop=True)

    def top_by_genre(self, genre: str, n: int = 10, min_votes: int = 50_000) -> pd.DataFrame:
        d = self.df
        sub = d[d["Genres"].apply(lambda g: genre in g) & (d["Votes"] >= min_votes)]
        sub = sub.assign(WR=weighted_rating(d)[sub.index])
        return sub.sort_values("WR", ascending=False).head(n)[
            ["Title", "Year", "Director", "Rating", "Votes", "WR"]
        ].round(2).reset_index(drop=True)


# ---------------------------------------------------------------------- evaluation
def evaluate_configs(rec: MovieRecommender, configs: dict, k: int = 10, seed: int = 0) -> pd.DataFrame:
    """Compare recommender configurations with *proxy* metrics (no click data exists).

    Metrics (all averaged over every film used as a query)
    - genre_jaccard@k : overlap of recommended genres with the query's genres
    - director_recall@k: for queries whose director has other films in the catalogue,
                         share of those films retrieved in the top-k (creative-team affinity)
    - avg_rating      : mean IMDB rating of the recommended films
    - diversity       : 1 - mean pairwise plot similarity inside a list (higher = less repetitive)
    - coverage        : share of the catalogue that is recommended to at least one query
    A random baseline is always included. `configs` maps name -> {weights: {...}, alpha: float}.
    """
    d = rec.df
    n = len(d)
    rng = np.random.default_rng(seed)
    genre_sets = [set(g) for g in d["Genres"]]
    same_dir = {i: np.where((d["Director"] == d.loc[i, "Director"]).to_numpy())[0] for i in range(n)}
    plot_sim = rec.block_sims["description"]

    def lists_for(name):
        if name == "random":
            return [rng.choice(np.delete(np.arange(n), i), k, replace=False) for i in range(n)]
        cfg = configs[name]
        sim = rec.similarity_matrix(cfg["weights"])
        score = (1 - cfg.get("alpha", 0.0)) * sim + cfg.get("alpha", 0.0) * rec.quality
        np.fill_diagonal(score, -np.inf)
        return list(np.argsort(-score, axis=1)[:, :k])

    rows = []
    for name in ["random"] + list(configs):
        lists = lists_for(name)
        jac, rec_dir, rating, div = [], [], [], []
        for i, top in enumerate(lists):
            q = genre_sets[i]
            jac.append(np.mean([len(q & genre_sets[j]) / len(q | genre_sets[j]) for j in top]))
            rating.append(d["Rating"].to_numpy()[top].mean())
            sub = plot_sim[np.ix_(top, top)]
            div.append(1 - (sub.sum() - np.trace(sub)) / (k * (k - 1)))
            others = set(same_dir[i]) - {i}
            if others:
                rec_dir.append(len(others & set(top)) / min(len(others), k))
        rows.append({
            "config": name,
            f"genre_jaccard@{k}": np.mean(jac),
            f"director_recall@{k}": np.mean(rec_dir),
            "avg_rating": np.mean(rating),
            "diversity": np.mean(div),
            "coverage": len(set(np.concatenate(lists))) / n,
        })
    return pd.DataFrame(rows).set_index("config").round(3)


DEFAULT_CONFIGS = {
    "genre only": {"weights": {"genre": 1.0}, "alpha": 0.0},
    "plot only": {"weights": {"description": 1.0}, "alpha": 0.0},
    "plot+genre": {"weights": {"description": 1.0, "genre": 1.0}, "alpha": 0.0},
    "full content": {"weights": dict(DEFAULT_WEIGHTS), "alpha": 0.0},
    "hybrid (a=0.15)": {"weights": dict(DEFAULT_WEIGHTS), "alpha": 0.15},
    "hybrid (a=0.35)": {"weights": dict(DEFAULT_WEIGHTS), "alpha": 0.35},
}
