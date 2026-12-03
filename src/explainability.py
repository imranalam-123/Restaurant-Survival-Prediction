from pathlib import Path
import joblib, pandas as pd
import shap
import matplotlib.pyplot as plt

DATA="data/processed/yelp_fred_merged.csv"
df=pd.read_csv(DATA)
df=df[df.cat_Restaurants.eq(1)].drop_duplicates("business_id")
excluded=["business_id","is_open","years_in_business","num_checkins","has_checkin"]
X=df.drop(columns=[c for c in excluded if c in df]).apply(pd.to_numeric,errors="coerce")
model=joblib.load("models/best_model.joblib")
Xt=model.named_steps["prep"].transform(X)
est=model.named_steps["model"]
explainer=shap.Explainer(est, Xt)
sv=explainer(Xt[:500])
Path("reports/figures").mkdir(parents=True,exist_ok=True)
shap.summary_plot(sv, Xt[:500], show=False)
plt.tight_layout(); plt.savefig("reports/figures/shap_summary.png",dpi=160,bbox_inches="tight")
print("Saved reports/figures/shap_summary.png")
