"""All figures used in the notebooks and the report. Each function returns a Figure and saves a PNG."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import TruncatedSVD

from .config import FIGURES

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
ACCENT = "#c0392b"


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=140, bbox_inches="tight")
    return fig


def explode_genres(df):
    return df.explode("Genres").rename(columns={"Genres": "G"})


def overview(df):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    sns.histplot(df["Rating"], bins=30, kde=True, ax=ax[0, 0], color="#2c7fb8")
    ax[0, 0].axvline(df["Rating"].mean(), color=ACCENT, ls="--", label=f"mean {df['Rating'].mean():.2f}")
    ax[0, 0].set(title="Rating distribution"); ax[0, 0].legend()
    df["Year"].value_counts().sort_index().plot.bar(ax=ax[0, 1], color="#41ab5d")
    ax[0, 1].set(title="Films per year in the Top 1000", xlabel="Year", ylabel="Films")
    sns.histplot(df["Runtime"], bins=30, ax=ax[1, 0], color="#fd8d3c")
    ax[1, 0].set(title="Runtime (minutes)")
    sns.histplot(np.log10(df["Votes"]), bins=30, ax=ax[1, 1], color="#756bb1")
    ax[1, 1].set(title="Votes (log10 scale)", xlabel="log10(votes)")
    fig.tight_layout()
    return _save(fig, "01_overview")


def genres(df):
    g = explode_genres(df).groupby("G").agg(n=("Title", "count"), rating=("Rating", "mean"),
                                           revenue=("Revenue", "mean"))
    g = g[g["n"] >= 15]
    fig, ax = plt.subplots(1, 3, figsize=(16, 6))
    for a, col, title, color in zip(ax, ["n", "rating", "revenue"],
                                    ["Number of films", "Mean IMDB rating", "Mean revenue ($M)"],
                                    ["#2c7fb8", "#41ab5d", "#fd8d3c"]):
        s = g[col].sort_values()
        s.plot.barh(ax=a, color=color); a.set_title(title); a.set_ylabel("")
    fig.suptitle("Genre profile (genres with >= 15 films; a film counts in every genre it lists)", y=1.02)
    fig.tight_layout()
    return _save(fig, "02_genres")


def correlation(df):
    cols = ["Rating", "Metascore", "Votes", "Revenue", "Runtime", "Year"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation matrix (pairwise complete)")
    return _save(fig, "03_correlation")


def runtime_rating(df):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    sns.regplot(data=df, x="Runtime", y="Rating", scatter_kws={"alpha": .3, "s": 18}, line_kws={"color": ACCENT}, ax=ax[0])
    ax[0].set_title("Longer films tend to rate higher")
    bins = pd.cut(df["Runtime"], [0, 90, 110, 130, 150, 250], labels=["<=90", "91-110", "111-130", "131-150", ">150"])
    stats = df.groupby(bins, observed=True)["Rating"].agg(["mean", "count"])
    stats["mean"].plot.bar(ax=ax[1], color="#2c7fb8", rot=0)
    for i, (m, c) in enumerate(zip(stats["mean"], stats["count"])):
        ax[1].text(i, m + .05, f"n={c}", ha="center", fontsize=9)
    ax[1].set(title="Mean rating by runtime band (min)", ylim=(5, 8.2), xlabel="", ylabel="Mean rating")
    fig.tight_layout()
    return _save(fig, "04_runtime_rating")


def critic_vs_audience(df):
    d = df.dropna(subset=["Metascore"])
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.scatter(d["Metascore"], d["Rating"] * 10, s=14, alpha=.35)
    ax.plot([10, 100], [10, 100], "k--", lw=1, label="critics = audience")
    for _, r in d.nlargest(4, "Gap").iterrows():
        ax.annotate(r["Title"], (r["Metascore"], r["Rating"] * 10), fontsize=8, color="#1b7837", xytext=(5, 5), textcoords="offset points")
    big = d[d["Votes"] > 20_000]
    darlings = big.nsmallest(4, "Gap").sort_values("Rating")
    for k, (_, r) in enumerate(darlings.iterrows()):
        ax.annotate(r["Title"], (r["Metascore"], r["Rating"] * 10), fontsize=8.5, color=ACCENT,
                    xytext=(66, 14 + 9 * k), textcoords="data", ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=ACCENT, lw=.6, alpha=.7))
    ax.text(66, 14 + 9 * 4, "Critic darlings (>=20k votes)", fontsize=8.5, color=ACCENT, weight="bold", va="center")
    ax.text(14, 90, "Audience favourites", fontsize=8.5, color="#1b7837", weight="bold")
    ax.set(xlabel="Metascore (critics)", ylabel="IMDB rating x10 (audience)", xlim=(5, 105),
           title=f"Critics vs audience (r = {d['Rating'].corr(d['Metascore']):.2f})")
    ax.legend()
    return _save(fig, "05_critics_vs_audience")


def people(df):
    dirs = df.groupby("Director").agg(n=("Title", "count"), rating=("Rating", "mean")).query("n >= 4").nlargest(10, "rating")
    act = df.explode("ActorList").groupby("ActorList").agg(n=("Title", "count"), rating=("Rating", "mean")).query("n >= 8").nlargest(10, "rating")
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for a, t, title, c in [(ax[0], dirs, "Directors (>= 4 films)", "#2c7fb8"), (ax[1], act, "Actors (>= 8 films)", "#41ab5d")]:
        t["rating"].sort_values().plot.barh(ax=a, color=c)
        for i, (idx, r) in enumerate(t["rating"].sort_values().items()):
            a.text(r + .02, i, f"{r:.2f} (n={int(t.loc[idx, 'n'])})", va="center", fontsize=8)
        a.set(title=f"Highest average rating: {title}", ylabel="", xlim=(5, 9.6))
    fig.tight_layout()
    return _save(fig, "06_people")


def revenue_votes(df):
    d = df.dropna(subset=["Revenue"])
    d = d[d["Revenue"] > 0]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    sc = ax[0].scatter(d["Votes"], d["Revenue"], c=d["Rating"], cmap="viridis", s=18, alpha=.7)
    ax[0].set(xscale="log", yscale="log", xlabel="Votes (log)", ylabel="Revenue $M (log)", title="Revenue follows popularity (votes)")
    plt.colorbar(sc, ax=ax[0], label="Rating")
    top = d.nlargest(10, "Revenue").sort_values("Revenue")
    ax[1].barh(top["Title"].str.slice(0, 32), top["Revenue"], color="#fd8d3c")
    ax[1].set(title="Top 10 revenue ($M)")
    fig.tight_layout()
    return _save(fig, "07_revenue_votes")


def year_trend(df):
    y = df.groupby("Year").agg(rating=("Rating", "mean"), n=("Title", "count"), revenue=("Revenue", "mean"))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(y.index, y["rating"], marker="o", color="#2c7fb8", label="Mean rating")
    ax.set(ylabel="Mean rating", xlabel="Year", title="Mean rating of Top-1000 films by release year")
    ax2 = ax.twinx(); ax2.bar(y.index, y["n"], alpha=.2, color="grey"); ax2.set_ylabel("Films in list"); ax2.grid(False)
    return _save(fig, "08_year_trend")


def movie_map(rec, top_n=6):
    """2-D SVD projection of the recommender's feature space, coloured by primary genre."""
    from scipy.sparse import hstack
    X = hstack([rec.blocks["description"], rec.blocks["genre"] * 1.5]).tocsr()
    xy = TruncatedSVD(2, random_state=0).fit_transform(X)
    g = rec.df["PrimaryGenre"]
    keep = g.value_counts().index[:top_n]
    lab = g.where(g.isin(keep), "Other")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(x=xy[:, 0], y=xy[:, 1], hue=lab, s=22, alpha=.7, ax=ax, palette="tab10")
    ax.set(title="Movie map: 2-D projection of plot + genre features", xlabel="component 1", ylabel="component 2")
    ax.legend(title="Primary genre", loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    return _save(fig, "09_movie_map")


def rec_evaluation(table):
    t = table.drop(columns=[c for c in table.columns if c in ("avg_rating", "diversity")])
    fig, ax = plt.subplots(1, len(t.columns), figsize=(4.2 * len(t.columns), 4.5), sharey=True)
    for a, col in zip(np.atleast_1d(ax), t.columns):
        t[col].plot.barh(ax=a, color=["#bbb"] + ["#2c7fb8"] * (len(t) - 1)); a.set_title(col); a.set_ylabel("")
    fig.tight_layout()
    return _save(fig, "10_recommender_evaluation")


def regression_models_fig(res):
    t = res["table"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    t["cv_r2"].sort_values().plot.barh(ax=ax[0], xerr=t.loc[t["cv_r2"].sort_values().index, "cv_r2_std"], color="#2c7fb8")
    ax[0].set(title="Cross-validated R2 (train split)")
    ax[1].scatter(res["y_test"], res["pred"], alpha=.6, s=22)
    lim = [res["y_test"].min(), res["y_test"].max()]
    ax[1].plot(lim, lim, "k--"); ax[1].set(title=f"{res['best']}: actual vs predicted (test)", xlabel="Actual collection", ylabel="Predicted")
    imp = res["importance"].head(8).iloc[::-1]
    imp.plot.barh(ax=ax[2], color="#fd8d3c"); ax[2].set(title="Permutation importance (drop in test R2)")
    fig.tight_layout()
    return _save(fig, "11_boxoffice_regression")


def boxoffice_drivers(df):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    sns.scatterplot(data=df, x="Budget", y="Collection", hue="Genre", alpha=.6, ax=ax[0]); ax[0].set_title("Budget vs collection")
    sns.scatterplot(data=df, x="Trailer_views", y="Collection", hue="Genre", alpha=.6, ax=ax[1], legend=False); ax[1].set_title("Trailer views vs collection")
    sns.boxplot(data=df, x="Is3D", y="Collection", ax=ax[2]); ax[2].set_xticks([0, 1], ["2D", "3D"]); ax[2].set(title="3D release vs collection", xlabel="")
    fig.tight_layout()
    return _save(fig, "12_boxoffice_drivers")
