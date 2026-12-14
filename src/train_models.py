"""Train and evaluate Logistic Regression, Random Forest and XGBoost on MedIoT-Flow.

Runs both tasks (binary, multiclass) on both feature sets (full, reduced).
Train on days 1-3, choose settings on day 4, test once on day 5, count false alarms on days 6-7.

Usage: python train_models.py <work folder produced by prepare_data.py>
"""
import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEED = 42
work = sys.argv[1]
X = pd.read_parquet(f"{work}/features.parquet")
lab = pd.read_parquet(f"{work}/labels.parquet")
fs = json.load(open(f"{work}/feature_sets.json"))
CLASSES = fs["classes"]
day = lab["day"].values
y_multi = lab["y"].values
y_bin = (y_multi > 0).astype(int)
idx = {"train": np.isin(day, [1, 2, 3]), "val": day == 4, "test": day == 5, "benign": np.isin(day, [6, 7])}


def make_model(name, n_classes, params):
    if name == "LogisticRegression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced", random_state=SEED))
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, max_depth=params["max_depth"], class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=SEED)
    obj = "binary:logistic" if n_classes == 2 else "multi:softprob"
    return XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, tree_method="hist", objective=obj,
                         early_stopping_rounds=30, eval_metric="logloss" if n_classes == 2 else "mlogloss",
                         n_jobs=-1, random_state=SEED)


def fit(name, model, Xtr, ytr, Xva, yva, weighted=True):
    w = compute_sample_weight("balanced", ytr) if weighted else None
    t0 = time.perf_counter()
    if name == "XGBoost":
        wv = compute_sample_weight("balanced", yva) if weighted else None
        model.fit(Xtr, ytr, sample_weight=w, eval_set=[(Xva, yva)], sample_weight_eval_set=[wv] if weighted else None, verbose=False)
    else:
        model.fit(Xtr, ytr)
    return time.perf_counter() - t0


rows, perclass, confs = [], [], {}
for task, y in [("binary", y_bin), ("multiclass", y_multi)]:
    n_classes = 2 if task == "binary" else len(CLASSES)
    labels = list(range(n_classes))
    for fset in ["full", "reduced"]:
        cols = fs[fset]
        Xtr, Xva, Xte, Xbn = (X.loc[idx[k], cols].values for k in ["train", "val", "test", "benign"])
        ytr, yva, yte = y[idx["train"]], y[idx["val"]], y[idx["test"]]
        for name in ["LogisticRegression", "RandomForest", "XGBoost"]:
            params = {}
            if name == "RandomForest":  # pick tree depth on the validation day
                best = None
                for d in [12, None]:
                    m = make_model(name, n_classes, {"max_depth": d})
                    fit(name, m, Xtr, ytr, Xva, yva)
                    s = f1_score(yva, m.predict(Xva), average="macro")
                    if best is None or s > best[0]:
                        best = (s, d)
                params["max_depth"] = best[1]
            model = make_model(name, n_classes, params)
            train_s = fit(name, model, Xtr, ytr, Xva, yva)
            t0 = time.perf_counter()
            pred = model.predict(Xte)
            pred_ms = (time.perf_counter() - t0) / len(Xte) * 1e6  # microseconds per packet
            val_f1 = f1_score(yva, model.predict(Xva), average="macro")
            bpred = model.predict(Xbn)
            fpr = float(np.mean(bpred != 0))  # any non-normal prediction on attack-free days is a false alarm
            p, r, f, sup = precision_recall_fscore_support(yte, pred, labels=labels, zero_division=0)
            rows.append({"task": task, "features": fset, "model": name, "n_features": len(cols),
                         "val_macro_f1": val_f1, "test_macro_f1": f1_score(yte, pred, average="macro"),
                         "test_macro_precision": float(np.mean(p)), "test_macro_recall": float(np.mean(r)),
                         "benign_false_alarm_rate": fpr, "train_seconds": train_s, "predict_us_per_packet": pred_ms,
                         "rf_max_depth": params.get("max_depth", "")})
            names = ["normal", "attack"] if task == "binary" else CLASSES
            for i, c in enumerate(names):
                perclass.append({"task": task, "features": fset, "model": name, "class": c,
                                 "precision": p[i], "recall": r[i], "f1": f[i], "support": int(sup[i])})
            confs[f"{task}|{fset}|{name}"] = confusion_matrix(yte, pred, labels=labels).tolist()
            print(rows[-1], flush=True)

# Imbalance handling comparison on the hardest setting (multiclass, reduced features, XGBoost)
from imblearn.over_sampling import SMOTE
cols = fs["reduced"]
Xtr, Xva, Xte = (X.loc[idx[k], cols].values for k in ["train", "val", "test"])
ytr, yva, yte = y_multi[idx["train"]], y_multi[idx["val"]], y_multi[idx["test"]]
imb = []
for mode in ["none", "class_weights", "smote"]:
    m = make_model("XGBoost", 5, {})
    if mode == "smote":
        counts = np.bincount(ytr)
        target = {k: max(int(counts[k]), 50000) for k in range(1, 5)}
        Xs, ys = SMOTE(sampling_strategy=target, random_state=SEED).fit_resample(Xtr, ytr)
        t = fit("XGBoost", m, Xs, ys, Xva, yva, weighted=False)
    else:
        t = fit("XGBoost", m, Xtr, ytr, Xva, yva, weighted=(mode == "class_weights"))
    pred = m.predict(Xte)
    p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=list(range(5)), zero_division=0)
    imb.append({"method": mode, "test_macro_f1": f1_score(yte, pred, average="macro"),
                "inject_recall": r[4], "exfil_recall": r[3], "train_seconds": t})
    print(imb[-1], flush=True)

pd.DataFrame(rows).to_csv(f"{work}/results_models.csv", index=False)
pd.DataFrame(perclass).to_csv(f"{work}/results_per_class.csv", index=False)
pd.DataFrame(imb).to_csv(f"{work}/results_imbalance.csv", index=False)
json.dump(confs, open(f"{work}/confusion_matrices.json", "w"))
