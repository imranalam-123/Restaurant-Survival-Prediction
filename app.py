import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix

st.set_page_config(page_title="Restaurant Risk Explorer", page_icon="🍽️", layout="wide")
st.title("🍽️ Restaurant Closure-Risk Explorer")
st.caption("Educational prediction of Yelp listing status. This is not a verified forecast of future restaurant closure.")

st.warning("Upload the v3 yelp_fred_merged.csv file to run the analysis. The full source dataset is not stored in this public repository.")
uploaded = st.file_uploader("Upload yelp_fred_merged.csv", type=["csv"])

if uploaded is not None:
    raw = pd.read_csv(uploaded)
    required = {"cat_Restaurants", "is_open", "business_id"}
    missing = required - set(raw.columns)
    if missing:
        st.error(f"Missing required columns: {', '.join(sorted(missing))}")
        st.stop()

    df = raw[raw["cat_Restaurants"].eq(1)].drop_duplicates("business_id").copy()
    if len(df) < 100:
        st.error("The restaurant subset is too small for a meaningful train/test evaluation.")
        st.stop()

    excluded = ["business_id", "is_open", "years_in_business", "num_checkins", "has_checkin"]
    X = df.drop(columns=[c for c in excluded if c in df.columns]).apply(pd.to_numeric, errors="coerce")
    y = df["is_open"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    prep = ColumnTransformer([("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), X.columns.tolist())])
    model = Pipeline([("prep", prep), ("model", HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=15, l2_regularization=2, random_state=42))])
    with st.spinner("Training Gradient Boosting model..."):
        model.fit(X_train, y_train)
        p_open = model.predict_proba(X_test)[:, 1]
    pred = (p_open >= 0.5).astype(int)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Restaurant records", f"{len(df):,}")
    c2.metric("Test accuracy", f"{accuracy_score(y_test, pred):.1%}")
    c3.metric("Test ROC-AUC", f"{roc_auc_score(y_test, p_open):.3f}")
    c4.metric("Test F1 (open)", f"{f1_score(y_test, pred):.3f}")

    st.subheader("Model evaluation")
    st.write({"Balanced accuracy": round(balanced_accuracy_score(y_test, pred), 3),
              "Open records": int((y == 1).sum()), "Closed records": int((y == 0).sum())})
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    st.write("Confusion matrix (rows = actual [closed, open], columns = predicted [closed, open])")
    st.dataframe(pd.DataFrame(cm, index=["Actual closed", "Actual open"], columns=["Predicted closed", "Predicted open"]))

    st.subheader("Restaurant risk scoring")
    # Thresholds are derived from training predictions, not the test set.
    train_open = model.predict_proba(X_train)[:, 1]
    train_risk = 1 - train_open
    q50, q80 = np.quantile(train_risk, [0.5, 0.8])

    st.caption("Choose a restaurant from the uploaded data to inspect its model score.")
    view = df.reset_index(drop=True).copy()
    if "review_count" in view:
        view = view.sort_values("review_count", ascending=False)
    selected_idx = st.selectbox("Restaurant record", options=view.index.tolist(),
                                format_func=lambda i: f"{view.loc[i, 'business_id']} — reviews: {view.loc[i, 'review_count'] if 'review_count' in view else 'n/a'}")
    row = view.loc[[selected_idx], X.columns]
    probability_open = float(model.predict_proba(row)[:, 1][0])
    risk = 1 - probability_open
    tier = "Low" if risk <= q50 else ("Medium" if risk <= q80 else "High")
    a, b, c = st.columns(3)
    a.metric("Estimated Yelp-open probability", f"{probability_open:.1%}")
    b.metric("Relative closure-risk score", f"{risk:.1%}")
    c.metric("Relative risk tier", tier)

    st.subheader("Score all restaurants")
    if st.button("Generate risk scores"):
        all_p = model.predict_proba(X)[:, 1]
        all_risk = 1 - all_p
        tiers = np.where(all_risk <= q50, "Low", np.where(all_risk <= q80, "Medium", "High"))
        scored = df[["business_id"] + [c for c in ["review_count", "rating_x_reviews", "is_open"] if c in df.columns]].copy()
        scored["probability_yelp_open"] = all_p
        scored["relative_closure_risk"] = all_risk
        scored["risk_tier"] = tiers
        st.dataframe(scored.head(1000), use_container_width=True)
        st.download_button("Download all risk scores", scored.to_csv(index=False), "restaurant_risk_scores.csv", "text/csv")
else:
    st.info("After uploading the CSV, the app filters restaurant records, trains a leakage-aware baseline model, reports metrics, and creates relative risk tiers.")
