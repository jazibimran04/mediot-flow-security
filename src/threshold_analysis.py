"""Trade recall for fewer false alarms: tune the alarm threshold of the reduced binary XGBoost on day 4.

Usage: python threshold_analysis.py <work folder>
"""
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

work = sys.argv[1]
X = pd.read_parquet(f"{work}/features.parquet")
lab = pd.read_parquet(f"{work}/labels.parquet")
cols = json.load(open(f"{work}/feature_sets.json"))["reduced"]
day, y = lab["day"].values, (lab["y"].values > 0).astype(int)
tr, va, te, bn = np.isin(day, [1, 2, 3]), day == 4, day == 5, np.isin(day, [6, 7])
m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, tree_method="hist", early_stopping_rounds=30,
                  eval_metric="logloss", n_jobs=-1, random_state=42)
m.fit(X.loc[tr, cols].values, y[tr], sample_weight=compute_sample_weight("balanced", y[tr]),
      eval_set=[(X.loc[va, cols].values, y[va])], sample_weight_eval_set=[compute_sample_weight("balanced", y[va])], verbose=False)
pv, pt, pb = (m.predict_proba(X.loc[s, cols].values)[:, 1] for s in [va, te, bn])
rows = []
normal_val = pv[y[va] == 0]
for name, thr in [("default 0.5", 0.5)] + [(f"day 4 FAR <= {t}%", float(np.quantile(normal_val, 1 - t / 100))) for t in [2, 1, 0.5]]:
    pred = (pt >= thr).astype(int)
    rows.append({"rule": name, "threshold": thr, "test_macro_f1": f1_score(y[te], pred, average="macro"),
                 "attack_recall": pred[y[te] == 1].mean(), "attack_precision": y[te][pred == 1].mean(),
                 "benign_far": float((pb >= thr).mean())})
out = pd.DataFrame(rows)
out.to_csv(f"{work}/results_threshold.csv", index=False)
print(out.round(4).to_string())
