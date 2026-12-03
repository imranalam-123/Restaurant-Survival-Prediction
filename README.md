# Restaurant Survival Prediction & Risk Analysis

A reproducible machine-learning portfolio project using the v3 Yelp Business Economic Indicators dataset.

## Important target limitation
The classification target is Yelp's current `is_open` listing status. This is **not** a verified future-closure label. `years_in_business` is based on observed Yelp check-in history, not verified opening/closing dates. To reduce obvious target leakage, this implementation excludes `years_in_business`, `num_checkins`, and `has_checkin` from predictive features. Describe this as Yelp listing-status/closure-risk classification, not forecasting actual future restaurant survival.

## Dataset
- Source: PatZhang0214/business-risk-prediction-dataset, v3
- Total rows in supplied CSV: 16,822
- Restaurant subset (`cat_Restaurants == 1`): 5,793
- Model features: 61
- Target: `is_open` (1=open, 0=closed)
- Dataset page displays CC-BY-4.0; see [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md).

## Held-out evaluation
Stratified 80/20 split, random_state=42. Three-fold CV on training partition for the selected model.

| Model | Accuracy | Balanced accuracy | F1 (open) | ROC-AUC |
|---|---:|---:|---:|---:|
| Gradient Boosting | 0.714 | 0.635 | 0.802 | **0.739** |
| Random Forest | 0.687 | 0.676 | 0.750 | 0.734 |
| XGBoost | 0.712 | 0.622 | 0.805 | 0.732 |
| Logistic Regression | 0.656 | 0.663 | 0.711 | 0.713 |
| Dummy baseline | 0.664 | 0.500 | 0.798 | 0.500 |

Selected by ROC-AUC: **Gradient Boosting**. Cross-validation ROC-AUC: 0.716 ± 0.008.

The model's closed-class recall is modest (0.39); it misses many closed listings. This is an initial baseline, not a production-ready predictor.

## Feature controls and explainability
Excluded `business_id`, target `is_open`, `years_in_business`, `num_checkins`, and `has_checkin`. Feature importance is available in `reports/permutation_importance.csv` and `reports/shap_importance.csv`. The SHAP analysis is sampled (35 test records, 60-row background).

## Reproduce
1. Create and activate a virtual environment.
2. Install requirements: `pip install -r requirements.txt`.
3. Place the downloaded CSV at `data/processed/yelp_fred_merged.csv`.
4. Run `python -m src.train`.
5. Run `streamlit run app.py`.

Optional SHAP analysis: `python -m src.explainability`.

## Risk tiers
Closure-risk score = 1 - predicted probability of `is_open=1`. Low/Medium/High cutoffs use the 50th and 80th percentiles of training-set risk scores. These are relative screening tiers, not calibrated probabilities of future closure.

## Responsible use
Educational analysis of Yelp listing status only. Not suitable for lending, investment, employment, or other high-stakes decisions. Geographic/economic predictors can encode socioeconomic proxies. Temporal validity and fairness need further evaluation before real-world use.
