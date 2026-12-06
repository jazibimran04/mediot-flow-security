"""Shortcut audit, SHAP explanation and all result figures.

Usage: python analyse_and_plot.py <work folder> <figures folder>
"""
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
import shap

work, figs = sys.argv[1], sys.argv[2]
SEED = 42
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ["#257de0", "#f47230", "#00b894", "#f2a600",
                                                           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#1f2328", "#5b616b", "#e3e6ea"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
W = 6.3  # single text column width in inches

X = pd.read_parquet(f"{work}/features.parquet")
lab = pd.read_parquet(f"{work}/labels.parquet")
fs = json.load(open(f"{work}/feature_sets.json"))
CLASSES = fs["classes"]
day, y = lab["day"].values, lab["y"].values
tr, va, te = np.isin(day, [1, 2, 3]), day == 4, day == 5

# ---------- 1. Shortcut audit: how far does one raw field go on its own? ----------
groups = {"protocol": "protocol_", "traffic_type": "traffic_type_", "hop_count": "hop_count", "latency_ms": "latency_ms",
          "ports (src, dst)": ("src_port", "dst_port", "has_ports"), "tcp_flags": "tcp_flags_",
          "packet_length": "packet_length", "payload_len": "payload_len", "device_type": "device_type_",
          "seq/ack numbers": ("seq_num", "ack_num", "has_seq")}
groups["protocol + traffic_type + hop_count"] = None
audit = []
for g, pref in groups.items():
    if pref is None:
        cols = [c for c in fs["full"] if c.startswith(("protocol_", "traffic_type_")) or c == "hop_count"]
    else:
        cols = [c for c in fs["full"] if (c in pref if isinstance(pref, tuple) else (c == pref or c.startswith(pref)))]
    row = {"field": g, "n_columns": len(cols),
           "removed_in_reduced": not any(c in fs["reduced"] for c in cols)}
    m = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=SEED)
    m.fit(X.loc[tr, cols].values, y[tr])
    pred = m.predict(X.loc[te, cols].values)
    row["multiclass_macro_f1"] = f1_score(y[te], pred, average="macro")
    for k, c in enumerate(CLASSES[1:], start=1):  # one class against the rest
        mk = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=SEED)
        mk.fit(X.loc[tr, cols].values, y[tr] == k)
        row[f"f1_{c}"] = f1_score(y[te] == k, mk.predict(X.loc[te, cols].values))
    audit.append(row)
audit = pd.DataFrame(audit)
audit.to_csv(f"{work}/results_shortcut_audit.csv", index=False)
print(audit.round(3).to_string())

# ---------- 2. SHAP on the reduced multiclass XGBoost ----------
cols = fs["reduced"]
m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, tree_method="hist", objective="multi:softprob",
                  early_stopping_rounds=30, eval_metric="mlogloss", n_jobs=-1, random_state=SEED)
m.fit(X.loc[tr, cols].values, y[tr], sample_weight=compute_sample_weight("balanced", y[tr]),
      eval_set=[(X.loc[va, cols].values, y[va])], sample_weight_eval_set=[compute_sample_weight("balanced", y[va])],
      verbose=False)
rng = np.random.default_rng(SEED)
te_idx = np.where(te)[0]
# stratified sample so the small attack classes are represented
pick = np.concatenate([rng.choice(te_idx[y[te_idx] == k], min(600, (y[te_idx] == k).sum()), replace=False)
                       for k in range(5)])
sv = shap.TreeExplainer(m).shap_values(X.iloc[pick][cols].values)
sv = np.array(sv)
if sv.shape[0] == len(pick):  # (n, features, classes) -> (classes, n, features)
    sv = np.transpose(sv, (2, 0, 1))
imp = pd.DataFrame({c: np.abs(sv[k]).mean(axis=0) for k, c in enumerate(CLASSES)}, index=cols)
imp["total"] = imp.sum(axis=1)
imp = imp.sort_values("total", ascending=False)
imp.to_csv(f"{work}/results_shap.csv")
print(imp.round(3))

# ---------- 3. Figures ----------
# Fig A: class counts by day (log scale)
cc = pd.read_csv(f"{work}/class_counts_by_day.csv", index_col=0)
fig, ax = plt.subplots(figsize=(W, 2.9))
colors = [BLUE, ORANGE, AQUA, VIOLET, RED]
wbar = 0.16
for i, c in enumerate(CLASSES):
    ax.bar(cc.index + (i - 2) * wbar, cc[c].replace(0, np.nan), width=wbar - 0.02, color=colors[i], label=c)
ax.set_yscale("log")
ax.set_xlabel("Capture day")
ax.set_ylabel("Packets (log scale)")
ax.set_xticks(cc.index)
ax.set_xticklabels([f"Day {d}\n{s}" for d, s in zip(cc.index, ["train", "train", "train", "val", "test", "benign", "benign"])])
ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15))
fig.savefig(f"{figs}/fig1_class_counts_by_day.png"); plt.close(fig)

# Fig B: shortcut audit heatmap (one attack class against the rest, one field at a time)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#a9cbf2", BLUE, "#103b6e"])
order = audit.sort_values("removed_in_reduced", ascending=False, kind="stable")
mat = order[[f"f1_{c}" for c in CLASSES[1:]]].values
fig, ax = plt.subplots(figsize=(W, 4.0))
ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if mat[i, j] > 0.55 else INK)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{c} vs rest" for c in CLASSES[1:]])
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{f}  *" if r else f for f, r in zip(order["field"], order["removed_in_reduced"])])
ax.grid(False)
ax.set_xlabel("Day 5 F1 of a depth-4 tree that sees only that field (* = dropped from reduced set)")
fig.savefig(f"{figs}/fig3_shortcut_audit.png"); plt.close(fig)

# Fig C: macro-F1 by model, feature set and task
res = pd.read_csv(f"{work}/results_models.csv")
fig, axes = plt.subplots(1, 2, figsize=(W, 2.8), sharey=True)
models = ["LogisticRegression", "RandomForest", "XGBoost"]
short = ["LR", "RF", "XGB"]
for ax, task in zip(axes, ["binary", "multiclass"]):
    for j, (fset, col) in enumerate([("full", BLUE), ("reduced", ORANGE)]):
        vals = [res.query("task==@task and features==@fset and model==@mm")["test_macro_f1"].item() for mm in models]
        xs = np.arange(3) + (j - 0.5) * 0.36
        ax.bar(xs, vals, width=0.33, color=col, label=f"{fset} ({27 if fset == 'full' else 16} features)")
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.015, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(short); ax.set_title(task.capitalize(), fontsize=10)
    ax.set_ylim(0, 1.12); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Day 5 macro-F1")
axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.05, 1.28), ncol=2)
fig.savefig(f"{figs}/fig4_macro_f1.png"); plt.close(fig)

# Fig D: normalised confusion matrix, reduced multiclass XGBoost
cm = np.array(json.load(open(f"{work}/confusion_matrices.json"))["multiclass|reduced|XGBoost"], dtype=float)
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(4.6, 3.8))
im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7.5,
                color="white" if cmn[i, j] > 0.55 else INK)
ax.set_xticks(range(5)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(5)); ax.set_yticklabels(CLASSES)
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of true class")
fig.savefig(f"{figs}/fig5_confusion_matrix.png"); plt.close(fig)

# Fig E: SHAP importance, stacked by class (top 10 features)
top = imp.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(W, 3.3))
left = np.zeros(len(top))
for c, col in zip(CLASSES, colors):
    ax.barh(top.index, top[c], left=left, color=col, height=0.62, label=c, edgecolor="white", linewidth=0.8)
    left += top[c].values
ax.set_xlabel("Mean |SHAP value| (summed over classes)")
ax.grid(axis="y", visible=False)
ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.13))
fig.savefig(f"{figs}/fig6_shap.png"); plt.close(fig)

# Fig F: cipher cost by payload size
sp = pd.read_csv(f"{work}/crypto_speed_by_size.csv")
fig, ax = plt.subplots(figsize=(W, 2.9))
for name, col, mk in [("Ascon-AEAD128 (pure Python)", RED, "o"), ("AES-128-GCM (OpenSSL)", BLUE, "s"),
                      ("ChaCha20-Poly1305 (OpenSSL)", AQUA, "^")]:
    d = sp[sp.cipher == name]
    ax.plot(d.payload_bytes, d.encrypt_us, color=col, marker=mk, markersize=5, linewidth=2, label=name)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks([16, 64, 128, 256, 512, 1024]); ax.set_xticklabels([16, 64, 128, 256, 512, 1024])
ax.set_xlabel("Payload size (bytes)"); ax.set_ylabel("Encryption time per message (µs, log)")
ax.legend(frameon=False, fontsize=8.5)
fig.savefig(f"{figs}/fig7_cipher_cost.png"); plt.close(fig)
print("figures done")
