"""Interactive movie recommender + explorer.   Run:  streamlit run app.py"""
import streamlit as st

from src.data_loader import load_imdb
from src.recommender import MovieRecommender
from src.viz import explode_genres

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_resource
def get_recommender():
    return MovieRecommender(load_imdb())


rec = get_recommender()
df = rec.df
titles = sorted(df["Title"])
all_genres = sorted({g for gs in df["Genres"] for g in gs})

st.title("🎬 Movie Recommender & Explorer")
st.caption(f"{len(df)} films from the IMDB Top 1000 (2006-2016). Content-based: plot, genre, director and cast, "
           "blended with a quality prior.")

with st.sidebar:
    st.header("Filters")
    min_rating = st.slider("Minimum rating", 1.0, 9.0, 6.0, 0.1)
    years = st.slider("Release year", 2006, 2016, (2006, 2016))
    max_rt = st.slider("Max runtime (min)", 70, 190, 190)
    genres = st.multiselect("Only these genres", all_genres)
    alpha = st.slider("Quality vs similarity", 0.0, 0.5, 0.15, 0.05,
                      help="Higher = favour well-rated films; too high over-promotes famous ones.")
    n = st.slider("How many results", 5, 20, 10)

FILTERS = dict(min_rating=min_rating, year_range=years, max_runtime=max_rt, genres=genres or None)
tab1, tab2, tab3, tab4 = st.tabs(["More like this", "My taste profile", "Hidden gems", "Explore the data"])

with tab1:
    title = st.selectbox("Pick a film you like", titles, index=titles.index("Inception"))
    st.dataframe(rec.recommend(title, n=n, alpha=alpha, **FILTERS), width="stretch", hide_index=True)

with tab2:
    liked = st.multiselect("Films you like", titles, default=["The Dark Knight", "Whiplash"])
    disliked = st.multiselect("Films you disliked (optional)", titles)
    if liked:
        st.dataframe(rec.recommend_for_profile(liked, disliked, n=n, alpha=alpha, **FILTERS),
                     width="stretch", hide_index=True)
    else:
        st.info("Choose at least one film you like.")

with tab3:
    c1, c2 = st.columns(2)
    gem_rating = c1.slider("Minimum rating ", 7.0, 9.0, 7.5, 0.1)
    gem_votes = c2.slider("Minimum votes", 1000, 50000, 5000, 1000)
    st.dataframe(rec.hidden_gems(n, min_rating=gem_rating, min_votes=gem_votes), width="stretch", hide_index=True)
    st.subheader("Best of a genre")
    g = st.selectbox("Genre", all_genres, index=all_genres.index("Animation"))
    st.dataframe(rec.top_by_genre(g, n), width="stretch", hide_index=True)

with tab4:
    g = explode_genres(df).groupby("G").agg(films=("Title", "count"), mean_rating=("Rating", "mean"),
                                           mean_revenue_M=("Revenue", "mean")).round(2).sort_values("films", ascending=False)
    st.subheader("Genres")
    st.dataframe(g, width="stretch")
    st.subheader("Rating vs revenue")
    st.scatter_chart(df.dropna(subset=["Revenue"]), x="Rating", y="Revenue", color="PrimaryGenre")
