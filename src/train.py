import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

def main(data_path):
    df = pd.read_csv(data_path)
    if "cat_Restaurants" not in df or "is_open" not in df:
        raise ValueError("CSV must include cat_Restaurants and is_open.")
    df = df[df.cat_Restaurants.eq(1)].drop_duplicates("business_id").copy()
    excluded = ["business_id", "is_open", "years_in_business", "num_checkins", "has_checkin"]
    X = df.drop(columns=[c for c in excluded if c in df.columns]).apply(pd.to_numeric, errors="coerce")
    y = df.is_open.astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    prep = ColumnTransformer([("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())]),X.columns.tolist())])
    models = {
      "Logistic Regression": LogisticRegression(max_iter=3000,class_weight="balanced",C=.5),
      "Random Forest": RandomForestClassifier(n_estimators=500,max_depth=12,min_samples_leaf=5,max_features="sqrt",class_weight="balanced_subsample",random_state=42,n_jobs=-1),
      "Gradient Boosting": HistGradientBoostingClassifier(learning_rate=.06,max_iter=250,max_leaf_nodes=15,l2_regularization=2,random_state=42)
    }
    try:
      from xgboost import XGBClassifier
      models["XGBoost"] = XGBClassifier(n_estimators=350,max_depth=3,learning_rate=.035,subsample=.85,colsample_bytree=.85,reg_lambda=5,min_child_weight=5,eval_metric="logloss",random_state=42,n_jobs=4)
    except Exception:
      pass
    rows=[]; fitted={}
    for name, model in models.items():
      pipe=Pipeline([("prep",prep),("model",model)])
      pipe.fit(X_train,y_train); p=pipe.predict_proba(X_test)[:,1]; pred=(p>=.5).astype(int)
      rows.append({"model":name,"accuracy":accuracy_score(y_test,pred),"balanced_accuracy":balanced_accuracy_score(y_test,pred),"precision_open":precision_score(y_test,pred,zero_division=0),"recall_open":recall_score(y_test,pred,zero_division=0),"f1_open":f1_score(y_test,pred,zero_division=0),"roc_auc":roc_auc_score(y_test,p),"average_precision":average_precision_score(y_test,p)})
      fitted[name]=pipe
    result=pd.DataFrame(rows).sort_values("roc_auc",ascending=False)
    best_name=result.iloc[0].model; best=fitted[best_name]
    p=best.predict_proba(X_test)[:,1]
    cv=cross_validate(best,X_train,y_train,cv=StratifiedKFold(3,shuffle=True,random_state=42),scoring=["roc_auc","f1","balanced_accuracy"])
    train_risk=1-best.predict_proba(X_train)[:,1]; q50,q80=np.quantile(train_risk,[.5,.8])
    out=Path("reports"); out.mkdir(exist_ok=True,parents=True); Path("models").mkdir(exist_ok=True)
    result.to_csv(out/"model_comparison.csv",index=False)
    joblib.dump(best,"models/best_model.joblib")
    joblib.dump({"feature_columns":X.columns.tolist(),"best_model":best_name,"risk_thresholds":{"low_max":float(q50),"medium_max":float(q80)}}, "models/model_metadata.joblib")
    metrics={"best_model":best_name,"metrics":result.to_dict("records"),"cv_roc_auc_mean":float(cv["test_roc_auc"].mean()),"cv_roc_auc_std":float(cv["test_roc_auc"].std()),"risk_thresholds":{"low_max":float(q50),"medium_max":float(q80)},"target":"Yelp is_open status; not future survival."}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    (out/"classification_report.txt").write_text(classification_report(y_test,(p>=.5).astype(int),zero_division=0))
    print(result.to_string(index=False)); print("Best:",best_name,"CV ROC-AUC:",metrics["cv_roc_auc_mean"])
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/processed/yelp_fred_merged.csv"); args=ap.parse_args(); main(args.data)
