"""Generates the three notebooks (run once, then execute with nbclient)."""
import nbformat as nbf
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SETUP = "import sys; sys.path.insert(0, '..')\nimport warnings; warnings.filterwarnings('ignore')\nimport pandas as pd, numpy as np\nfrom IPython.display import display\npd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)"


def save(cells, name):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB / name)


# ------------------------------------------------------------------ 01 EDA
save([
 md("# 01 · Exploratory analysis of the IMDB Top 1000 (2006-2016)\n\n**Questions**\n1. What does the catalogue look like, and how complete is it?\n2. Which genres, runtimes, directors and actors go with high ratings - and which with high revenue?\n3. Where do critics and audiences disagree?\n\nData: `data/IMDB-Movie-Data.csv` (1,000 rows; one duplicate title removed)."),
 code(SETUP + "\nfrom src.data_loader import load_imdb\nfrom src import viz\ndf = load_imdb()\nprint(df.shape)\ndf[['Title','Year','Genre','Director','Runtime','Rating','Votes','Revenue','Metascore']].head()"),
 md("## Data quality\nRevenue and Metascore have gaps. They are **not imputed**: any average involving them silently uses only the films that have the value, and we say so."),
 code("print((df.isna().mean()*100).round(1)[lambda s: s>0].rename('% missing'))\ndf[['Runtime','Rating','Votes','Revenue','Metascore']].describe().round(2)"),
 md("## Overview"),
 code("_ = viz.overview(df)"),
 md("* Ratings are roughly bell-shaped around **6.7**, so the list is *popular* films, not only *great* ones.\n* The list is skewed to recent years - **2016 alone is ~30%** of it - so any time-trend must be read with that in mind.\n* Votes span 5 orders of magnitude, hence the log scale."),
 md("## Genres"),
 code("_ = viz.genres(df)"),
 md("* **Drama** is the biggest genre (~half the films) and rates above average, but earns little (~$50M).\n* **Animation** is the standout: highest rating (~7.3) *and* highest revenue (~$190M).\n* **Adventure / Sci-Fi / Fantasy / Family** are the money genres ($130-155M) without any rating advantage.\n* **Biography / War / History** rate highest among serious genres; **Horror** is lowest on both rating and revenue."),
 md("## What goes with what?"),
 code("_ = viz.correlation(df)"),
 md("* Rating ~ Metascore: **0.63** (critics and audiences broadly agree).\n* Revenue ~ Votes: **0.64**, but Revenue ~ Rating only **0.22** - money follows *popularity/reach*, not quality.\n* Year is negatively correlated with Votes (-0.41) simply because recent films have had less time to collect votes."),
 code("_ = viz.runtime_rating(df)"),
 md("Longer films rate higher: **~5.95 average for <= 90 min vs ~7.7 for > 150 min**. Caveat: long films are usually prestige projects (selection effect), so this is correlation, not advice to pad a runtime."),
 md("## Critics vs audience"),
 code("_ = viz.critic_vs_audience(df)\nd = df.dropna(subset=['Metascore'])\nprint('Audience >> critics:'); display(d.nlargest(6,'Gap')[['Title','Rating','Metascore','Votes','Gap']])\nprint('Critics >> audience (>=20k votes only):'); display(d[d.Votes>20000].nsmallest(6,'Gap')[['Title','Rating','Metascore','Votes','Gap']])"),
 md("Gaps in the *audience-loves* direction are dominated by emotional dramas and crowd-pleasers (e.g. *Taare Zameen Par*, *Seven Pounds*). For the opposite direction we require >= 20k votes, because tiny-vote films (*Megan Is Missing*) produce meaningless extremes."),
 md("## People"),
 code("_ = viz.people(df)\ndirs = df.groupby('Director').agg(films=('Title','count'), revenue_M=('Revenue','sum'), avg_rating=('Rating','mean')).query('films>=4').sort_values('revenue_M', ascending=False).round(1)\ndirs.head(8)"),
 md("Christopher Nolan combines the best average rating (**~8.7** across 5 films) with top-3 total revenue. Directors with the largest *revenue* (Abrams, Yates, Bay) are franchise directors; the highest *rated* are auteurs - two different kinds of success."),
 md("## Revenue & time"),
 code("_ = viz.revenue_votes(df)\n_ = viz.year_trend(df)"),
 md("## Take-aways\n1. Quality (rating) and commercial success (revenue) are **weakly related**; reach (votes) is what tracks revenue.\n2. Animation is the rare genre that wins on both.\n3. Critic and audience scores agree on most films; the disagreements are informative for recommendations (see notebook 02: *critic-proof crowd-pleasers* and *critic darlings*).\n4. Treat 2016-heavy sampling and missing revenue as limits on every conclusion."),
], "01_eda_imdb.ipynb")

# ------------------------------------------------------------------ 02 Recommender
save([
 md("# 02 · Movie recommender\n\nA **hybrid content-based** recommender. There is no user/ratings history in the data, so collaborative filtering is impossible; instead each film is described by its *plot text, genres, director and cast*, and two films are similar when those descriptions overlap. A *quality prior* (Bayesian weighted rating) breaks ties in favour of better-rated films.\n\n`score = (1 - alpha) * similarity + alpha * quality`"),
 code(SETUP + "\nfrom src.data_loader import load_imdb\nfrom src.recommender import MovieRecommender, evaluate_configs, DEFAULT_CONFIGS\nfrom src import viz\ndf = load_imdb()\nrec = MovieRecommender(df)\nprint(len(df), 'films;', rec.sim.shape, 'similarity matrix')"),
 md("## 1 · 'More like this'\nTitles are fuzzy-matched, so typos are fine. The `Why` column explains each recommendation."),
 code("display(rec.recommend('Inception', n=8))\ndisplay(rec.recommend('the intouchables', n=8))"),
 md("## 2 · Filters\nSame query with constraints: only highly rated, after 2012, under 2 hours."),
 code("rec.recommend('Whiplash', n=8, min_rating=7.5, year_range=(2012, 2016), max_runtime=120)"),
 md("## 3 · Taste profile\nGive several liked (and optionally disliked) films; candidates are scored by mean similarity to the liked set, minus a penalty for similarity to the disliked set. `Closest liked film` shows which favourite pulled each result in."),
 code("rec.recommend_for_profile(['The Dark Knight', 'Whiplash', 'Interstellar'], disliked=['Transformers: Age of Extinction'], n=10)"),
 md("## 4 · Hidden gems and best-of-genre\nHidden gems = rating >= 7.5, fewer votes than the median film, but >= 5,000 votes so the rating means something."),
 code("display(rec.hidden_gems(10))\nrec.top_by_genre('Animation', n=8)"),
 md("## 5 · Does it work? Proxy evaluation\nNo clicks exist, so we measure what we can (see `evaluate_configs`): genre overlap, whether *other films by the same director* are retrieved, mean rating, in-list diversity and **catalogue coverage** (how much of the catalogue ever gets recommended). A random recommender is the floor.\n\n*Caveat:* genre/director metrics naturally favour configs that use those signals; `plot only` is the independent test of whether the text carries information."),
 code("table = evaluate_configs(rec, DEFAULT_CONFIGS, k=10)\ntable"),
 code("_ = viz.rec_evaluation(table)"),
 md("**Reading the table**\n* Every real config beats random by a wide margin (genre Jaccard ~0.17 for random vs 0.84-0.88).\n* `plot only` (TF-IDF on descriptions) reaches 0.25 genre overlap - well above random - and retrieves same-director films at 4x the random rate: the plot text alone carries real signal, but it is short (1-2 sentences), so it is a weaker signal than genre.\n* Adding director/cast lifts director recall from ~0.10 to **~0.67** at a small cost in genre overlap - this is how franchise and auteur siblings (*Dark Knight* -> *Prestige*) surface.\n* **Quality prior trade-off:** alpha = 0.15 keeps most of the relevance (0.64 director recall) and ~96% coverage while lifting the mean rating of recommendations from 6.72 to **7.26**; alpha = 0.35 over-promotes famous films and **coverage collapses to ~61%** (mean rating 7.96, but the same famous films keep being recommended) - the classic popularity-bias problem. We therefore ship alpha = 0.15."),
 md("## 6 · Movie map\nA 2-D projection of the feature space. Action/Adventure films occupy the upper area and Drama/Biography/Crime the lower right, a sanity check that the representation is meaningful. The tight clumps are films sharing an identical genre combination."),
 code("_ = viz.movie_map(rec)"),
 md("## Limitations & next steps\n* Content-only: cannot learn that people who like A also like B. With rating logs, add collaborative filtering and blend.\n* Descriptions are very short; richer text (keywords, reviews) or sentence embeddings would improve plot similarity.\n* Catalogue is the 2006-2016 Top 1000 only, so cold-start films outside the list cannot be recommended.\n* Evaluation is proxy-based; a real A/B test or user study is the only true validation."),
], "02_recommender.ipynb")

# ------------------------------------------------------------------ 03 Box office modeling
save([
 md("# 03 · Predicting box-office collection\n\nSecond dataset: **506 films** with budget, marketing, trailer views, cast/director ratings etc. (`data/Movie_regression.csv`, `Movie_classification.csv`).\n\n* **Task A (regression):** predict `Collection`.\n* **Task B (classification):** predict `Start_Tech_Oscar`.\n\n> **Method note.** This file is *ordered* - average collection drifts from ~60K to ~31K down the rows and the Oscar rate falls to 17% in the last block. Plain `KFold` without shuffling therefore trains and tests on different regimes and badly *under*-estimates every model. All CV here is **shuffled** and a separate 20% test set is held out."),
 code(SETUP + "\nfrom src.data_loader import load_boxoffice, load_boxoffice_classification\nfrom src.modeling import run_regression, run_classification\nfrom src import viz\nb = load_boxoffice()\nprint(b.shape); b.describe().T.round(2)"),
 md("## What moves collection?"),
 code("_ = viz.boxoffice_drivers(b)\nb.select_dtypes('number').corr()['Collection'].drop('Collection').sort_values().round(2)"),
 md("Budget (+0.70) and trailer views (+0.72) are the strongest linear signals. The *negative* correlations of marketing/production expense are **not** causal: they are confounded with budget and genre (expensive-to-market films in this data are not the best performers). 3D releases average higher collection."),
 md("## Task A - regression"),
 code("reg = run_regression(b)\nreg['table']"),
 code("_ = viz.regression_models_fig(reg)\nprint('Best model:', reg['best'])\nreg['importance'].head(8).round(3)"),
 md("* Non-linear tree ensembles clearly beat linear models (test R2 ~0.85-0.90 vs ~0.60): collection depends on *interactions* (e.g. a big budget only pays off with trailer traction).\n* **Budget and trailer views** dominate; cast/director ratings add little once those are known.\n* Gradient boosting has the best CV score *and* test score, so it is selected - the two agree, which argues against overfitting the test set.\n* Typical error is ~4K on collections averaging ~45K (MAE), i.e. roughly 9%."),
 md("## Task B - Oscar classification"),
 code("clf = run_classification(load_boxoffice_classification())\nprint('Positive rate:', round(clf['positive_rate'],3))\nclf['table']"),
 md("Signal exists but is **modest**: the best models reach ~63-66% accuracy and AUC ~0.70 against a 54.5% majority-class baseline. Repeating CV over 10 seeds, logistic regression scores 0.634 +/- 0.011. Not good enough to bet on; good enough to say technical-Oscar winners are not random. Note `Collection` is itself a post-release variable, so this is a descriptive, not a forecasting, result."),
 md("## Take-aways\n1. A gradient-boosted model predicts collection with R2 ~0.9 on held-out films, driven by **budget and trailer views**.\n2. Stars' ratings matter far less than the buzz and budget around a film.\n3. Always shuffle folds on possibly-ordered data - it changed R2 from 0.33 to 0.65 for the same linear model."),
], "03_boxoffice_modeling.ipynb")
print("notebooks written")
