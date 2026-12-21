# Movie Recommendation & Analysis - Report

**Data:** IMDB Top 1000 films 2006-2016 (999 unique titles) and a 506-film box-office dataset, both from the course material.
**Code & reproduction:** see `README.md`; every number below comes from `run_all.py` / the executed notebooks.

---
## 1. Executive summary
* **Quality and money are different games.** Audience rating tracks critic score (r = 0.63), but revenue tracks *reach* (votes, r = 0.64) far more than quality (r = 0.22).
* **Animation is the only genre that wins on both** (mean rating ≈ 7.3, mean revenue ≈ $190M). Drama is the volume genre but earns only ≈ $50M on average; Horror is weakest on both.
* **A hybrid recommender** built on plot text, genres, director and cast recovers genre-consistent and creative-team-consistent films (genre overlap 0.84 vs 0.17 random; same-director recall 0.64 vs 0.015) while a modest quality prior lifts the mean rating of recommendations from 6.72 to 7.26.
* **Box-office collection is predictable** (held-out R² ≈ 0.90 with gradient boosting), and almost entirely from **budget** and **trailer views**; star and director ratings add little.

## 2. What the IMDB data shows
![overview](figures/01_overview.png)
*Ratings are bell-shaped around 6.7 - this is a list of popular films, not only great ones. 2016 contributes ~30% of titles.*

![genres](figures/02_genres.png)
| Genre | Films | Mean rating | Mean revenue ($M) |
|---|---|---|---|
| Animation | 49 | 7.32 | 191 |
| Adventure | 259 | 6.77 | 154 |
| Sci-Fi | 120 | 6.72 | 136 |
| Action | 303 | 6.61 | 124 |
| Drama | 512 | 6.95 | 50 |
| Biography | 81 | 7.29 | 56 |
| Horror | 118 | 6.08 | 37 |

![correlation](figures/03_correlation.png)
![runtime](figures/04_runtime_rating.png)
Longer films rate higher (≈ 5.95 for ≤ 90 min vs ≈ 7.7 for > 150 min). This is largely a selection effect - long films are usually prestige projects - not evidence that padding a film improves it.

![critics](figures/05_critics_vs_audience.png)
Audiences outrate critics for emotional crowd-pleasers (*Taare Zameen Par*, *Collateral Beauty*, *Seven Pounds*); critics outrate audiences for *Boyhood*, *Moonlight*, *Carol* and *Zero Dark Thirty*.

![people](figures/06_people.png)
Christopher Nolan pairs the best average rating (≈ 8.7 over 5 films) with a top-3 total gross; the highest-grossing directors (Abrams, Yates, Bay) are franchise directors - two distinct kinds of success.

![revenue](figures/07_revenue_votes.png)

## 3. The recommender
**Design.** Similarity = weighted mean of four cosine similarities - plot TF-IDF (1-2 grams), genre set, director, cast (weights 1 / 1 / 0.5 / 0.5). Final score = `(1 − α)·similarity + α·quality`, where quality is an IMDB-style Bayesian weighted rating (shrinks ratings of low-vote films), α = 0.15. Additional features: fuzzy title matching, filters (rating, year, genre, runtime, minimum votes ≥ 1,000 by default), taste profiles with disliked films, human-readable *Why* explanations, hidden gems (≥ 5,000 votes so the rating is meaningful) and best-of-genre.

**Example** - *Inception* → *Interstellar* (same director, shared genres), *Guardians of the Galaxy*, *Mad Max: Fury Road*, *Star Trek*. Liked *The Dark Knight + Whiplash + Interstellar* → *The Prestige*, *La La Land*, *Gran Torino*, *Slumdog Millionaire*.

**Hidden gems (≥ 7.5 rating, below-median votes, ≥ 5,000 votes):** *Dangal*, *Kimi no na wa*, *Taare Zameen Par*, *Bahubali: The Beginning*, *Incendies*, *PK*, *Ah-ga-ssi*, *Relatos salvajes*.

**Evaluation** (no click data exists, so proxy metrics, top-10 lists, every film used as a query; random baseline included):

| Config | Genre Jaccard | Same-director recall | Mean rating | Coverage |
|---|---|---|---|---|
| random | 0.172 | 0.015 | 6.72 | 100% |
| genre only | 0.882 | 0.073 | 6.73 | 84% |
| plot only | 0.247 | 0.062 | 6.71 | 100% |
| plot + genre | 0.876 | 0.104 | 6.70 | 99% |
| full content | 0.850 | 0.671 | 6.72 | 99% |
| **hybrid α = 0.15 (shipped)** | 0.840 | 0.643 | 7.26 | 96% |
| hybrid α = 0.35 | 0.674 | 0.497 | 7.96 | **61%** |

![eval](figures/10_recommender_evaluation.png)
* Plot text alone beats random (genre overlap 0.25 vs 0.17; same-director recall 4× random) - it carries signal but descriptions are only a sentence or two.
* Director + cast turn a genre-matcher into something that surfaces franchise and auteur siblings.
* **Popularity bias trade-off:** α = 0.35 gives the highest mean rating but only 61% of the catalogue is ever recommended - the same famous films dominate. α = 0.15 was chosen as the best balance.

![map](figures/09_movie_map.png)

## 4. Box-office modelling (506 films)
![drivers](figures/12_boxoffice_drivers.png)

| Model | CV R² (train, shuffled 5-fold) | Test R² | Test MAE |
|---|---|---|---|
| Baseline (mean) | −0.01 | −0.03 | 12,595 |
| Linear | 0.66 | 0.60 | 7,804 |
| Ridge | 0.66 | 0.60 | 7,693 |
| Decision tree | 0.71 | 0.69 | 6,860 |
| Random forest | 0.79 | 0.85 | 4,509 |
| **Gradient boosting** | **0.84** | **0.90** | **3,973** |

![reg](figures/11_boxoffice_regression.png)
* Permutation importance (held-out): **Budget 0.47**, **Trailer views 0.36**; everything else ≤ 0.04.
* The negative raw correlation of marketing/production expense with collection is **confounded** (with budget and genre), not evidence that spending less earns more.
* **Oscar classification** (`Start_Tech_Oscar`, 54.5% positive): best models ≈ 63-66% accuracy, AUC ≈ 0.70 - a real but modest signal. `Collection` is a post-release variable, so this is descriptive, not a forecast.

> **Methodological finding.** This file is ordered (mean collection drifts from ≈ 60K to ≈ 31K down the rows; Oscar rate falls to 17% in the last block). Un-shuffled K-fold made the same linear model look like R² 0.33 instead of 0.65 and a random forest 0.61 instead of 0.84. All results here use shuffled folds plus a separate 20% test set.

## 5. Recommendations
**For a viewer:** start with the recommender's *hidden gems* and *taste profile*; set minimum votes ≥ 5,000 to avoid unreliable ratings.
**For a studio / analyst:** spend on awareness (trailer traction) and treat budget as the main scale lever; don't expect star ratings to move collection once those are known; Animation and franchise Adventure/Sci-Fi are the commercially safest genres in this sample.
**For the recommender product:** (1) add interaction data and blend collaborative filtering; (2) use richer text (reviews, keywords, sentence embeddings); (3) track coverage alongside accuracy to keep popularity bias in check; (4) validate with an A/B test.

## 6. Limitations
* IMDB list is popularity-filtered and 2016-heavy; Revenue (13%) and Metascore (6%) missing and not imputed; ends in 2016.
* Recommender is content-only; evaluation is proxy-based (genre/director metrics favour configs that use those signals; "plot only" is the independent check).
* Box-office `Collection` units are undocumented, and the target is capped at 100,000 (16 films at the cap), so the very top of the range is under-predicted. Results are associations, not causal claims.
