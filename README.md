# 🎬 Movie Recommendation & Analysis

An end-to-end data-science project built from the course material (IMDB Top 1000 + a 506-film box-office dataset):

1. **Analysis** - what drives ratings, revenue and critic/audience disagreement
2. **Recommender** - a hybrid content-based engine (plot + genre + director + cast + quality prior) with explanations, filters, taste profiles and hidden-gem discovery
3. **Prediction** - box-office `Collection` regression and technical-Oscar classification
4. **App** - an interactive Streamlit front-end

The written findings are in [`reports/REPORT.md`](reports/REPORT.md).

## Quick start
```bash
pip install -r requirements.txt
python run_all.py                  # regenerates every figure, table and metrics.json (~20 s)
streamlit run app.py               # interactive recommender
jupyter lab notebooks/             # narrated analysis (already executed)
                                   # 04_course_pipeline = course topics mapped step by step (Arabic)
pytest -q tests                    # 8 tests
```

```python
from src.data_loader import load_imdb
from src.recommender import MovieRecommender

rec = MovieRecommender(load_imdb())
rec.recommend("Inception", n=10, min_rating=7.5, year_range=(2010, 2016))   # fuzzy title + filters + 'Why'
rec.recommend_for_profile(["The Dark Knight", "Whiplash"], disliked=["Transformers: Age of Extinction"])
rec.hidden_gems(10)
```

## Layout
```
data/        IMDB-Movie-Data.csv, Movie_regression.csv, Movie_classification.csv   (from the course zip)
src/         data_loader.py  recommender.py  modeling.py  viz.py  config.py
notebooks/   01_eda_imdb  02_recommender  03_boxoffice_modeling  04_course_pipeline   (executed, with outputs)
reports/     REPORT.md, figures/*.png, metrics.json and result CSVs
tests/       unit tests for data, similarity maths, filters, fuzzy matching, evaluation
app.py       Streamlit app            run_all.py   one-command reproduction
notebooks/python_files/   every .py file of the project as a notebook (src/*, run_all, app, tests, tools)
tools/       build_notebooks.py (regenerates the analysis notebooks)   py_to_ipynb.py (regenerates notebooks/python_files)
```

## Headline results
| Area | Result |
|---|---|
| Quality vs money | Rating~Metascore r=0.63, but Revenue~Votes r=0.64 vs Revenue~Rating r=0.22 |
| Best genre | Animation: highest rating (~7.3) **and** highest revenue (~$190M) |
| Recommender | 0.84 genre overlap@10 (random 0.17); same-director recall 0.64 (random 0.015); mean rec. rating 7.26 vs 6.72 |
| Box-office model | Gradient boosting: CV R² 0.84, held-out R² 0.90, MAE ≈ 4K (≈9%); driven by **budget** and **trailer views** |
| Technical Oscar | ~63-66% accuracy / AUC ≈ 0.70 vs 54.5% baseline - modest signal |

## Honest limitations
* No user-rating history exists, so the recommender is content-only and evaluated with **proxy** metrics.
* The IMDB list is a popularity-filtered 2006-2016 sample (30% is 2016); revenue (13%) and Metascore (6%) have gaps, left un-imputed.
* The box-office file is **row-ordered** - un-shuffled CV gives misleading (too low) scores; this project always shuffles.
* `Collection` is capped at 100,000 (16 films sit exactly at the cap), so predictions near the top are conservative.
