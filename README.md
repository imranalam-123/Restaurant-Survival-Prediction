# Restaurant Survival Prediction & Risk Analysis

A reproducible machine-learning portfolio project using the v3 Yelp Business Economic Indicators dataset.

## Target and limitations
The model classifies Yelp's current `is_open` listing status. This is **not** a verified future-closure label. `years_in_business` is based on observed Yelp check-in history, not verified opening/closing dates. To reduce obvious target leakage, predictive features exclude `years_in_business`, `num_checkins`, and `has_checkin`. Present this project as Yelp listing-status / closure-risk analysis, not verified restaurant survival forecasting.

## Dataset
- Source: PatZhang0214/business-risk-prediction-dataset, v3
- Uploaded source CSV: 16,822 business records
- Restaurant subset: 5,793 records
- Target: `is_open` (1=open, 0=closed)
- Dataset page displays CC-BY-4.0. See [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md).
- The source CSV is deliberately not committed to this public repository.

## Evaluation (stratified 80/20 split, random_state=42)
| Model | Accuracy | Balanced accuracy | F1 (open) | ROC-AUC |
|---|---:|---:|---:|---:|
| Gradient Boosting | 0.714 | 0.635 | 0.802 | **0.739** |
| Random Forest | 0.687 | 0.676 | 0.750 | 0.734 |
| XGBoost | 0.712 | 0.622 | 0.805 | 0.732 |
| Logistic Regression | 0.656 | 0.663 | 0.711 | 0.713 |
| Dummy baseline | 0.664 | 0.500 | 0.798 | 0.500 |

Gradient Boosting was selected by ROC-AUC. Training-partition 3-fold CV ROC-AUC: 0.716 ± 0.008. Closed-class recall was only about 0.39, so the baseline misses many closed listings and is not production-ready.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Upload `yelp_fred_merged.csv` in the app to train and evaluate. Alternatively, put it at `data/processed/yelp_fred_merged.csv` and run the scripts in `src/`.

## Deploy on Streamlit Community Cloud
1. Open https://share.streamlit.io/
2. Select this repository and branch `main`.
3. Set main file path to `app.py`.
4. Deploy, then upload your local CSV in the app.

## Risk tiers
Risk = 1 - predicted probability of Yelp `is_open=1`. Low/Medium/High cutoffs use the 50th and 80th percentiles of training-set risk scores. They are relative screening tiers, not calibrated probabilities of future closure.

## Explainability and reports
See `reports/FINAL_EVALUATION.md`, `reports/model_comparison.csv`, `reports/permutation_importance.csv`, and `reports/shap_importance.csv`. The SHAP analysis is sampled (35 test rows, 60-row background).

## Responsible use
Educational analysis of Yelp listing status only. Not suitable for high-stakes decisions. Geographic and economic variables may encode socioeconomic proxies. Temporal validity and fairness need further evaluation before real-world use.
