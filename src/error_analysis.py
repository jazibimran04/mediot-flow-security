"""Where does the reduced five-class XGBoost go wrong on day 5? Errors broken down by device type.

Usage: python error_analysis.py <work folder>
"""
import sys
import json
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

work = sys.argv[1]
X = pd.read_parquet(f"{work}/features.parquet")
lab = pd.read_parquet(f"{work}/labels.parquet")
fs = json.load(open(f"{work}/feature_sets.json"))
cols, C = fs["reduced"], fs["classes"]
day, y = lab["day"].values, lab["y"].values
tr, va, te = np.isin(day, [1, 2, 3]), day == 4, day == 5
m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, tree_method="hist", objective="multi:softprob",
                  early_stopping_rounds=30, eval_metric="mlogloss", n_jobs=-1, random_state=42)
m.fit(X.loc[tr, cols].values, y[tr], sample_weight=compute_sample_weight("balanced", y[tr]),
      eval_set=[(X.loc[va, cols].values, y[va])], sample_weight_eval_set=[compute_sample_weight("balanced", y[va])], verbose=False)
pred = m.predict(X.loc[te, cols].values)
dev_cols = [c for c in cols if c.startswith("device_type_")]
dev = X.loc[te, dev_cols].values.argmax(1)
dev = np.array([dev_cols[i].replace("device_type_", "") for i in dev])
t = y[te]
d = pd.DataFrame({"device": dev, "true": [C[i] for i in t], "pred": [C[i] for i in pred],
                  "payload_len": X.loc[te, "payload_len"].values, "packet_length": X.loc[te, "packet_length"].values})
out = []
fa = d[(d.true == "normal") & (d.pred != "normal")]
print("false alarms by device and predicted class\n", pd.crosstab(fa.device, fa.pred, margins=True))
print("normal packets per device\n", d[d.true == "normal"].device.value_counts())
print("true class by device\n", pd.crosstab(d.device, d.true))
rc = d[d.true == "recon"]
print("recon predicted as\n", pd.crosstab(rc.device, rc.pred, margins=True))
print("payload_len median by class (day 5)\n", d.groupby("true").payload_len.median(), d.groupby("true").packet_length.median())
print("median payload_len: normal pump", d[(d.true=='normal')&(d.device=='infusion_pump')].payload_len.median(),
      "inject", d[d.true=='inject'].payload_len.median(), "normal pump flagged inject",
      d[(d.true=='normal')&(d.pred=='inject')].payload_len.median())
pd.crosstab(fa.device, fa.pred, margins=True).to_csv(f"{work}/results_false_alarms_by_device.csv")
