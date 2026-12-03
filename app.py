import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Restaurant Risk Explorer", page_icon="🍽️", layout="wide")
st.title("🍽️ Restaurant Closure-Risk Explorer")
st.caption("Educational model predicting Yelp listing status — not verified future restaurant survival.")

model_path = Path("models/best_model.joblib")
meta_path = Path("models/model_metadata.joblib")
if not model_path.exists() or not meta_path.exists():
    st.error("Model artifacts are not included in this public repository. Download the dataset and run: python -m src.train")
    st.stop()

model = joblib.load(model_path)
meta = joblib.load(meta_path)
data_path = Path("data/processed/restaurant_sample.csv")
if not data_path.exists():
    st.warning("No demonstration sample is included. Place the source CSV at data/processed/yelp_fred_merged.csv and run the training script.")
    st.stop()

df = pd.read_csv(data_path)
st.sidebar.header("Restaurant filters")
if "review_count" in df:
    max_reviews = int(df.review_count.max())
    min_reviews = st.sidebar.slider("Minimum review count", 0, max(1, max_reviews), 0)
    df = df[df.review_count >= min_reviews]
st.metric("Restaurants in sample", len(df))
st.subheader("Sample restaurant records")
display_cols = [c for c in ["business_id", "review_count", "rating_x_reviews", "num_categories", "is_open"] if c in df]
st.dataframe(df[display_cols].head(100), use_container_width=True)
features = meta["feature_columns"]
if st.button("Score sample restaurants"):
    X = df[features].apply(pd.to_numeric, errors="coerce")
    p = model.predict_proba(X)[:, 1]
    risk = 1 - p
    q50 = meta["risk_thresholds"]["low_max"]
    q80 = meta["risk_thresholds"]["medium_max"]
    tier = ["Low" if r <= q50 else "Medium" if r <= q80 else "High" for r in risk]
    out = df[display_cols].copy()
    out["probability_yelp_open"] = p
    out["estimated_closure_risk"] = risk
    out["relative_risk_tier"] = tier
    st.dataframe(out, use_container_width=True)
    st.download_button("Download scored results", out.to_csv(index=False), "restaurant_risk_scores.csv", "text/csv")
st.info("Risk tiers are relative to the training distribution. They are not calibrated probabilities of future closure.")
