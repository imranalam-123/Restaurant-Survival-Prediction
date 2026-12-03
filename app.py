import streamlit as st
import pandas as pd
import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix

st.set_page_config(page_title="Restaurant Risk Explorer", page_icon="🍽️", layout="wide")
st.title("🍽️ Restaurant Closure-Risk Explorer")
st.caption("Educational model of Yelp listing status. This is not a verified future restaurant-survival forecast.")

@st.cache_data(show_spinner="Downloading and preparing the public dataset…")
def load_data():
    path = hf_hub_download(
        repo_id="PatZhang0214/business-risk-prediction-dataset",
        filename="v3/yelp_fred_merged.parquet",
        repo_type="dataset",
    )
    data = pd.read_parquet(path)
    data = data[data["cat_Restaurants"].eq(1)].drop_duplicates("business_id").copy()
    return data

@st.cache_resource(show_spinner="Training the restaurant listing-status model…")
def train_model(data):
    excluded = ["business_id", "is_open", "years_in_business", "num_checkins", "has_checkin"]
    X = data.drop(columns=[c for c in excluded if c in data.columns]).apply(pd.to_numeric, errors="coerce")
    y = data["is_open"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), X.columns.tolist())
    ])
    model = Pipeline([
        ("prep", prep),
        ("model", HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=250, max_leaf_nodes=15,
            l2_regularization=2.0, random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_test, (probs >= 0.5).astype(int)),
        "Balanced accuracy": balanced_accuracy_score(y_test, (probs >= 0.5).astype(int)),
        "F1 (open)": f1_score(y_test, (probs >= 0.5).astype(int)),
        "ROC-AUC": roc_auc_score(y_test, probs),
    }
    train_risk = 1 - model.predict_proba(X_train)[:, 1]
    q50, q80 = np.quantile(train_risk, [0.5, 0.8])
    return model, X.columns.tolist(), metrics, (float(q50), float(q80))

try:
    data = load_data()
    model, feature_cols, metrics, thresholds = train_model(data)
except Exception as exc:
    st.error("The public dataset or model could not be loaded. Please refresh the app and check the dataset availability.")
    st.exception(exc)
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Restaurant records", f"{len(data):,}")
m2.metric("Open listings", f"{int(data.is_open.sum()):,}")
m3.metric("Closed listings", f"{int((data.is_open == 0).sum()):,}")

st.subheader("Held-out model evaluation")
cols = st.columns(len(metrics))
for col, (name, value) in zip(cols, metrics.items()):
    col.metric(name, f"{value:.3f}")

st.sidebar.header("Restaurant explorer")
min_reviews = int(data.review_count.min())
max_reviews = int(data.review_count.max())
review_floor = st.sidebar.slider("Minimum review count", min_reviews, max_reviews, min_reviews)
filtered = data[data.review_count >= review_floor].copy()
st.write(f"Showing {len(filtered):,} restaurants after filtering.")

show_n = st.slider("Number of restaurants to score", 10, min(500, max(10, len(filtered))), min(100, max(10, len(filtered))))
scored = filtered.head(show_n).copy()
X_score = scored[feature_cols].apply(pd.to_numeric, errors="coerce")
prob_open = model.predict_proba(X_score)[:, 1]
risk = 1 - prob_open
q50, q80 = thresholds
tiers = np.where(risk <= q50, "Low", np.where(risk <= q80, "Medium", "High"))
scored["probability_yelp_open"] = prob_open
scored["relative_closure_risk"] = risk
scored["risk_tier"] = tiers

st.subheader("Restaurant listing-risk scores")
display_cols = [c for c in ["business_id", "review_count", "rating_x_reviews", "probability_yelp_open", "relative_closure_risk", "risk_tier"] if c in scored.columns]
st.dataframe(scored[display_cols], use_container_width=True)
st.download_button("Download scored restaurants", scored[display_cols].to_csv(index=False), "restaurant_risk_scores.csv", "text/csv")

st.subheader("Risk-tier distribution")
st.bar_chart(scored["risk_tier"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0))

st.info(
    "Interpretation: risk = 1 − predicted probability that a Yelp listing is currently open. "
    "Low/Medium/High are relative tiers based on training-set score quantiles; they are not calibrated "
    "future-closure probabilities. The target is Yelp's current is_open field, not a verified future outcome."
)
