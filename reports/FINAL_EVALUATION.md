# Final initial evaluation

## Dataset and target
- Source CSV rows: 16,822
- Restaurant subset: 5,793
- Input columns: 66
- Restaurant target counts: open=3,846; closed=1,947
- Split: stratified 80/20, random_state=42
- Target: Yelp listing status `is_open`; not observed future closure.

## Leakage-aware feature policy
Excluded `business_id`, `is_open` (target), `years_in_business`, `num_checkins`, and `has_checkin`. The last three are derived from historical check-in activity and could create leakage or proxy the label.

## Held-out results
| Model | Accuracy | Balanced accuracy | F1 (open) | ROC-AUC |
|---|---:|---:|---:|---:|
| Gradient Boosting | 0.714 | 0.635 | 0.802 | 0.739 |
| Random Forest | 0.687 | 0.676 | 0.750 | 0.734 |
| XGBoost | 0.712 | 0.622 | 0.805 | 0.732 |
| Logistic Regression | 0.656 | 0.663 | 0.711 | 0.713 |
| Dummy baseline | 0.664 | 0.500 | 0.798 | 0.500 |

Best by ROC-AUC: Gradient Boosting. Test ROC-AUC=0.739; accuracy=0.714; balanced accuracy=0.635; open-class F1=0.802.

## Best-model classification report
Closed class: precision 0.62, recall 0.39, F1 0.48 (390 test cases).
Open class: precision 0.74, recall 0.88, F1 0.80 (769 test cases).

## 3-fold cross-validation on training partition
- ROC-AUC: 0.716 ± 0.008
- F1: 0.796 ± 0.003
- Balanced accuracy: 0.634 ± 0.007

## Relative risk tiers
Risk = 1 - P(Yelp listing is open). Training-derived thresholds: Low <= 0.299; Medium > 0.299 and <= 0.536; High > 0.536.
Held-out tier counts: Low=576, Medium=367, High=216.

These are relative screening tiers, not calibrated probabilities of future closure.

## Interpretation
The model is meaningfully better than the dummy baseline by ROC-AUC, but it is not a reliable future survival forecast. Closed-class recall is modest, so the system misses a substantial portion of closed listings. True future survival prediction requires a time-indexed dataset with features observed at a defined cutoff and closure outcomes measured in a later window.

## SHAP
A sampled model-agnostic SHAP analysis was completed using 60 background rows and 35 held-out test rows. See `shap_importance.csv` and `figures/shap_summary.png`. Treat this as a global explanation sample, not a full-population explanation.
