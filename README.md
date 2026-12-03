# Restaurant Survival Prediction & Risk Analysis

A reproducible machine-learning portfolio project using the v3 Yelp Business Economic Indicators dataset.

## Important target limitation
The classification target is Yelp's current `is_open` listing status. This is **not** a verified future-closure label. `years_in_business` is based on observed Yelp check-in history, not verified opening/closing dates. To reduce obvious target leakage, the model excludes `years_in_business`, `num_checkins`, and `has_checkin` from predictive features. Describe this as Yelp listing-status/closure-risk classification, not forecasting actual future restaurant survival.

## Dataset
- Source: PatZhang0214/business-risk-prediction-dataset, v3
- Total rows in supplied CSV: 16,822
- Restaurant subset: 5,793
- Target: `is_open` (1=open, 0=closed)
- Attribution and upstream license details: [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md)

The Streamlit app downloads the small public Parquet file from Hugging Face at runtime; no multi-gigabyte Yelp archive is required.

## Leakage-aware evaluation
Stratified 80/20 split, random_state=42. Three-fold cross-validation was run on the training partition during project evaluation.

| Model | Accuracy | Balanced accuracy | F1 (open) | ROC-AUC |
|---|---:|---:|---:|---:|
| Gradient Boosting | 0.714 | 0.635 | 0.802 | **0.739** |
| Random Forest | 0.687 | 0.676 | 0.750 | 0.734 |
| XGBoost | 0.712 | 0.622 | 0.805 | 0.732 |
| Logistic Regression | 0.656 | 0.663 | 0.711 | 0.713 |
| Dummy baseline | 0.664 | 0.500 | 0.798 | 0.500 |

Selected model: Gradient Boosting. Cross-validation ROC-AUC: 0.716 ± 0.008. The closed-class recall is modest (about 0.39), so this is an initial baseline, not a production-ready closure predictor.

## Explainability
- `reports/permutation_importance.csv`
- `reports/shap_importance.csv`
- `reports/figures/`

SHAP results are sampled (35 test records, 60-row background) and should be interpreted as an explanatory sample.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app downloads the v3 dataset, filters restaurant records, trains the leakage-aware Gradient Boosting pipeline, displays held-out metrics, and scores a selected sample of restaurants.

## Deploy on Streamlit Community Cloud
1. Open https://share.streamlit.io/
2. Sign in with GitHub and select this repository.
3. Choose branch `main` and main file path `app.py`.
4. Click Deploy. Streamlit installs packages from `requirements.txt`.

## Risk tiers
Risk = 1 - predicted probability of `is_open=1`. Low/Medium/High tiers use the 50th and 80th percentiles of training-set risk scores. These are relative screening tiers, not calibrated probabilities of future closure.

## Responsible use
Educational analysis of Yelp listing status only. Not suitable for lending, investment, employment, or other high-stakes decisions. Geographic/economic predictors can encode socioeconomic proxies. Temporal validity and fairness need further evaluation before real-world use.
