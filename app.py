
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib


# ==========================================
# Configuration
# ==========================================

st.set_page_config(
    page_title="SteamScope",
    page_icon="🎮",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    [data-testid="stMetric"] {
        background-color: #1B2838;
        border: 1px solid #30445A;
        border-radius: 12px;
        padding: 20px;
    }

    [data-testid="stMetricValue"] {
        color: #66C0F4;
        font-weight: 700;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #30445A;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }

    h1 {
        letter-spacing: -1px;
    }

    h3 {
        color: #66C0F4;
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"


# ==========================================
# Load data and models
# ==========================================

@st.cache_data
def load_data():
    games = pd.read_csv(DATA_DIR / "model_games.csv")
    gems = pd.read_csv(DATA_DIR / "hidden_gems_v2.csv")
    results = pd.read_csv(DATA_DIR / "model_results.csv")

    return games, gems, results


@st.cache_resource
def load_models():
    basic = joblib.load(MODEL_DIR / "basic_rf.joblib")
    enhanced = joblib.load(MODEL_DIR / "enhanced_rf.joblib")

    return basic, enhanced


df, gems, results = load_data()
basic, enhanced = load_models()

genre_options = sorted({
    genre.strip()
    for value in df["genres"].dropna()
    for genre in value.split(",")
    if genre.strip()
})


# ==========================================
# Sidebar
# ==========================================

st.sidebar.title("🎮 SteamScope")

st.sidebar.caption(
    "Steam market analytics and game discovery"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Market Analytics",
        "Popularity Estimator",
        "Hidden Gems",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Built with Python, scikit-learn, "
    "Plotly and Streamlit."
)


# ==========================================
# PAGE 1: Market Analytics
# ==========================================

if page == "Market Analytics":

    st.title("Steam Market Analytics")

    st.write(
        "Explore how pricing, genres and player "
        "reviews relate to game popularity."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Games Analyzed", f"{len(df):,}")
    c2.metric("Average Price", f"${df['price'].mean():.2f}")
    c3.metric("Median Owners", f"{df['owners'].median():,.0f}")
    c4.metric("Hidden Gem Candidates", f"{len(gems):,}")

    st.divider()

    selected_genres = st.multiselect(
        "Filter by genre",
        genre_options
    )

    filtered = df.copy()

    if selected_genres:
        filtered = filtered[
            filtered["genres"].fillna("").apply(
                lambda x: any(
                    g in x.split(",")
                    for g in selected_genres
                )
            )
        ]

    st.caption(f"Showing {len(filtered):,} games")

    if filtered.empty:
        st.warning("No games match these filters.")
        st.stop()

    c1, c2 = st.columns(2)

    with c1:
        fig = px.histogram(
            filtered[filtered["price"] <= 100],
            x="price",
            nbins=50,
            title="Game Price Distribution",
            labels={"price": "Price ($)"}
        )

        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.histogram(
            filtered,
            x="log_owners",
            nbins=50,
            title="Log Ownership Distribution",
            labels={"log_owners": "Log Estimated Owners"}
        )

        st.plotly_chart(fig, use_container_width=True)

    # Price categories

    filtered["price_category"] = pd.cut(
        filtered["price"],
        bins=[-0.01, 0, 5, 10, 20, 40, 60, np.inf],
        labels=[
            "Free", "$0-5", "$5-10",
            "$10-20", "$20-40", "$40-60", "$60+"
        ]
    )

    price_stats = (
        filtered.groupby(
            "price_category",
            observed=True
        )["owners"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )

    fig = px.bar(
        price_stats,
        x="price_category",
        y=["mean", "median"],
        barmode="group",
        log_y=True,
        title="Mean vs. Median Ownership by Price",
        labels={
            "price_category": "Price Category",
            "value": "Estimated Owners",
            "variable": "Statistic"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    # Genre comparison

    genre_data = filtered[["genres", "owners"]].copy()

    genre_data["genres"] = (
        genre_data["genres"].str.split(",")
    )

    genre_data = genre_data.explode("genres")

    genre_stats = (
        genre_data.groupby("genres")["owners"]
        .agg(["mean", "count"])
        .reset_index()
    )

    genre_stats = (
        genre_stats[genre_stats["count"] >= 100]
        .nlargest(15, "mean")
        .sort_values("mean")
    )

    fig = px.bar(
        genre_stats,
        x="mean",
        y="genres",
        orientation="h",
        color="mean",
        color_continuous_scale="Viridis",
        hover_data=["count"],
        title="Top Genres by Average Ownership",
        labels={
            "mean": "Average Estimated Owners",
            "genres": "Genre"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    # Review score relationship

    filtered["review_category"] = pd.cut(
        filtered["review_score"],
        bins=[-0.01, 20, 40, 60, 80, 90, 100],
        labels=[
            "0-20%", "20-40%", "40-60%",
            "60-80%", "80-90%", "90-100%"
        ]
    )

    review_stats = (
        filtered.groupby(
            "review_category",
            observed=True
        )["owners"]
        .agg(["mean", "median", "count"])
        .reset_index()
    )

    fig = px.bar(
        review_stats,
        x="review_category",
        y="mean",
        hover_data=["median", "count"],
        title="Average Popularity by Review Score",
        labels={
            "review_category": "Positive Review Percentage",
            "mean": "Average Estimated Owners"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Ownership values are estimated range midpoints. "
        "Relationships are observational, not causal."
    )


# ==========================================
# PAGE 2: Popularity Estimator
# ==========================================

elif page == "Popularity Estimator":

    st.title("Game Popularity Estimator")

    st.write(
        "Estimate existing game popularity using "
        "trained Random Forest regression models."
    )

    model_type = st.radio(
        "Select model",
        ["Basic", "Engagement-Enhanced"],
        horizontal=True
    )

    selected_model = (
        basic if model_type == "Basic" else enhanced
    )

    with st.form("prediction_form"):

        c1, c2 = st.columns(2)

        with c1:
            price = st.number_input(
                "Game Price ($)",
                min_value=0.0,
                max_value=1000.0,
                value=19.99
            )

            review_score = st.slider(
                "Positive Review Percentage",
                0, 100, 85
            )

        with c2:
            release_year = st.number_input(
                "Release Year",
                min_value=int(df["release_year"].min()),
                max_value=int(df["release_year"].max()),
                value=int(df["release_year"].max())
            )

            genres = st.multiselect(
                "Game Genres",
                genre_options,
                default=["Action"] if "Action" in genre_options else []
            )

        if model_type == "Engagement-Enhanced":

            total_reviews = st.number_input(
                "Total Reviews",
                min_value=1,
                value=500
            )

            peak_ccu = st.number_input(
                "Peak Concurrent Players",
                min_value=0,
                value=100
            )

        submitted = st.form_submit_button(
            "Estimate Popularity",
            type="primary"
        )

    if submitted:

        features = selected_model["features"]
        model = selected_model["model"]

        inputs = {feature: 0 for feature in features}

        inputs["price"] = price
        inputs["review_score"] = review_score
        inputs["release_year"] = release_year

        for genre in genres:
            column = f"genre_{genre}"

            if column in inputs:
                inputs[column] = 1

        if model_type == "Engagement-Enhanced":
            inputs["log_reviews"] = np.log1p(total_reviews)
            inputs["log_peak_ccu"] = np.log1p(peak_ccu)

        input_df = pd.DataFrame(
            [inputs],
            columns=features
        )

        prediction = model.predict(input_df)[0]

        owners = max(0, np.expm1(prediction))

        st.divider()

        c1, c2 = st.columns(2)

        c1.metric(
            "Estimated Ownership",
            f"{owners:,.0f}"
        )

        c2.metric(
            "Model Test R²",
            "0.3118" if model_type == "Basic" else "0.7458"
        )

        st.info(
            "This is an approximate ownership estimate, "
            "not a forecast of future sales."
        )

    st.caption(
        "Both models use post-release information. "
        "Predictions may be unreliable for unusual "
        "games or extremely popular titles."
    )


# ==========================================
# PAGE 3: Hidden Gems
# ==========================================

elif page == "Hidden Gems":

    st.title("💎 Hidden Gems Discovery")

    st.write(
        "Discover highly rated games with less "
        "attention than our model expects."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        selected_genres = st.multiselect(
            "Genres",
            genre_options
        )

        max_price = st.slider(
            "Maximum Price ($)",
            0, 100, 30
        )

    with c2:
        min_rating = st.slider(
            "Minimum Positive Reviews (%)",
            85, 100, 90
        )

        min_reviews = st.slider(
            "Minimum Review Count",
            50, 1000, 100
        )

    with c3:
        max_owners = st.select_slider(
            "Maximum Estimated Owners",
            options=[10000, 35000, 75000, 150000, 200000],
            value=200000
        )

        top_n = st.slider(
            "Number of Results",
            5, 100, 20
        )

    filtered = gems[
        (gems["price"] <= max_price) &
        (gems["review_score"] >= min_rating) &
        (gems["total_reviews"] >= min_reviews) &
        (gems["owners"] <= max_owners)
    ].copy()

    if selected_genres:
        filtered = filtered[
            filtered["genres"].fillna("").apply(
                lambda x: any(
                    g in x.split(",")
                    for g in selected_genres
                )
            )
        ]

    filtered = filtered.sort_values(
        "hidden_gem_score",
        ascending=False
    )

    search = st.text_input(
        "Search games",
        placeholder="Enter a game title..."
    )

    if search.strip():
        filtered = filtered[
            filtered["name"].str.contains(
                search.strip(),
                case=False,
                regex=False,
                na=False
            )
        ]

    filtered = filtered.sort_values(
        "hidden_gem_score",
        ascending=False
    )

    st.metric("Matching Hidden Gems", f"{len(filtered):,}")

    if filtered.empty:
        st.warning("No games match your filters.")
        st.stop()

    top_games = filtered.head(top_n).copy()

    display_columns = [
        "name",
        "genres",
        "price",
        "review_score",
        "total_reviews",
        "owners",
        "expected_owners",
        "hidden_gem_score"
    ]

    app_id_col = next(
        (c for c in top_games.columns
         if c.lower().replace("_", "") == "appid"),
        None
    )

    if app_id_col:
        top_games["steam_url"] = (
            "https://store.steampowered.com/app/"
            + top_games[app_id_col].astype(int).astype(str)
        )

        display_columns.append("steam_url")

        if app_id_col:
            st.subheader("Featured Recommendations")

        featured = top_games.head(6)
        columns = st.columns(3)

        for i, (_, game) in enumerate(featured.iterrows()):

            app_id = int(game[app_id_col])

            image_url = (
                "https://cdn.cloudflare.steamstatic.com/"
                f"steam/apps/{app_id}/header.jpg"
            )

            with columns[i % 3]:

                with st.container(border=True):

                    st.image(
                        image_url,
                        use_container_width=True
                    )

                    st.markdown(f"**{game['name']}**")

                    st.caption(game["genres"])

                    st.write(
                        f"👍 {game['review_score']:.1f}% positive"
                    )

                    st.caption(
                        f"{game['total_reviews']:,} reviews"
                    )

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Price",
                        f"${game['price']:.2f}"
                    )

                    c2.metric(
                        "Gem Score",
                        f"{game['hidden_gem_score']:.1f}"
                    )

                    st.link_button(
                        "View on Steam",
                        game["steam_url"],
                        use_container_width=True
                    )

    st.subheader("All Recommendations")

    st.dataframe(
        top_games[display_columns],
        hide_index=True,
        use_container_width=True,
        column_config={
            "name": "Game",
            "genres": "Genres",
            "price": st.column_config.NumberColumn(
                "Price", format="$%.2f"
            ),
            "review_score": st.column_config.NumberColumn(
                "Positive Reviews", format="%.2f%%"
            ),
            "total_reviews": "Reviews",
            "owners": st.column_config.NumberColumn(
                "Recorded Owners", format="%d"
            ),
            "expected_owners": st.column_config.NumberColumn(
                "Expected Owners", format="%.0f"
            ),
            "hidden_gem_score": st.column_config.ProgressColumn(
                "Gem Score",
                min_value=0,
                max_value=100,
                format="%.2f"
            ),
            "steam_url": st.column_config.LinkColumn(
                "Steam Store",
                display_text="View Game"
            )
        }
    )

    fig = px.bar(
        top_games.head(15).sort_values("hidden_gem_score"),
        x="hidden_gem_score",
        y="name",
        orientation="h",
        color="hidden_gem_score",
        color_continuous_scale="Viridis",
        title="Top Hidden Gem Recommendations",
        labels={
            "name": "Game",
            "hidden_gem_score": "Hidden Gem Score"
        }
    )

    fig.update_xaxes(range=[0, 100])

    st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
        top_games.head(15),
        x=["owners", "expected_owners"],
        y="name",
        orientation="h",
        barmode="group",
        title="Recorded vs. Expected Ownership",
        labels={
            "name": "Game",
            "value": "Estimated Owners",
            "variable": "Ownership"
        }
    )

    fig.update_yaxes(autorange="reversed")

    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download Recommendations",
        data=filtered.to_csv(index=False),
        file_name="steamscope_recommendations.csv",
        mime="text/csv"
    )

    with st.expander("How is the Hidden Gem Score calculated?"):

        st.latex(
            r"S = 100(0.5Q + 0.3G + 0.2O)"
        )

        st.markdown("""
        - **Q:** Weighted review quality percentile.
        - **G:** Popularity gap percentile.
        - **O:** Obscurity percentile.

        The algorithm uses out-of-sample predictions
        from a Random Forest to estimate expected
        ownership. Ratings are adjusted to account
        for review count.
        """)

        st.caption(
            "Scores are heuristic rankings, not "
            "probabilities. Filters preserve the "
            "original V2 candidate scores."
        )


# ==========================================
# PAGE 4: Model Performance
# ==========================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Compare regression models and evaluate "
        "the contribution of player engagement features."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Best Test R²", "0.7458")
    c2.metric("Cross-Validation R²", "0.7415")
    c3.metric("Median Owner Error", "3,334")
    c4.metric("Within Factor of Two", "80.93%")

    st.dataframe(
        results.round(4),
        hide_index=True,
        use_container_width=True
    )

    fig = px.bar(
        results.sort_values("R2"),
        x="R2",
        y="Model",
        orientation="h",
        color="R2",
        color_continuous_scale="Viridis",
        title="Regression Model Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Feature importance

    importance = pd.DataFrame({
        "Feature": enhanced["features"],
        "Importance": enhanced["model"].feature_importances_
    })

    importance = (
        importance.nlargest(15, "Importance")
        .sort_values("Importance")
    )

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Random Forest Feature Importance"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Cross-validation

    cv_results = pd.DataFrame({
        "Fold": ["1", "2", "3", "4", "5"],
        "R2": [0.7522, 0.7415, 0.7463, 0.7380, 0.7293]
    })

    fig = px.bar(
        cv_results,
        x="Fold",
        y="R2",
        title="Five-Fold Cross-Validation"
    )

    fig.update_yaxes(range=[0, 1])

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Key Findings")

    st.markdown("""
    - Player engagement substantially improves
      ownership estimation.
    - Random Forest outperforms Linear Regression.
    - Review volume is the dominant predictive feature.
    - Price and review quality have weak individual
      linear correlations with log ownership.
    """)

    st.subheader("Limitations")

    st.markdown("""
    - Ownership labels are estimated range midpoints.
    - Extremely popular games can have large errors.
    - Related game editions may affect validation.
    - Some ownership estimates are inconsistent
      with review counts.
    - Hidden Gem rankings are subjective heuristics.
    - The models estimate existing popularity,
      not future commercial success.
    """)

    st.caption(
        "Evaluation metrics refer to the original "
        "modeling experiments. R², regression MAE "
        "and RMSE use log ownership unless otherwise stated."
    )
