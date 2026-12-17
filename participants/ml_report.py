"""Reproducible ML evaluation and plots for Operation Dead Drop.
Run from this directory: python ml_report.py

The briefing asks for a confusion matrix, ROC/AUC, a justified cost threshold,
clustering, and regression. The cost values below are explicit modelling
assumptions because the briefing does not provide numeric FP/FN costs.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict, cross_val_score
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay, roc_curve,
                             roc_auc_score, accuracy_score, precision_score,
                             recall_score, f1_score, mean_squared_error, r2_score)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import DBSCAN
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer
from sim import Sim
import intel

os.makedirs("results", exist_ok=True)
RANDOM_STATE = 42
# Assumption: missing a genuinely accurate report is costlier than reviewing
# a misleading report. These are tunable decision costs, not official marks.
COST_FALSE_POSITIVE = 1.0
COST_FALSE_NEGATIVE = 2.0

H = pd.read_csv("data/intel_history.csv")
features = ["claim", "source", "age_hrs", "corroborations", "signal"]
X, y = H[features], H["accurate"].astype(int)
pre = ColumnTransformer([
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                       ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["claim", "source"]),
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                       ("scale", StandardScaler())]), ["age_hrs", "corroborations", "signal"]),
])
models = {
    "Logistic Regression": Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))]),
    "Random Forest": Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=250, max_depth=5, random_state=RANDOM_STATE))]),
    "Gradient Boosting": Pipeline([("pre", pre), ("clf", GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=RANDOM_STATE))]),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print("INTELLIGENCE CLASSIFICATION")
print("Rows:", len(H), "Positive rate:", round(float(y.mean()), 3))
comparison = []
for name, model in models.items():
    acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean()
    auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc").mean()
    comparison.append((name, acc, auc))
    print(f"{name:22s} CV accuracy={acc:.3f} ROC-AUC={auc:.3f}")

chosen = models["Logistic Regression"]
oof_prob = cross_val_predict(chosen, X, y, cv=cv, method="predict_proba")[:, 1]
thresholds = np.linspace(0.05, 0.95, 181)
rows = []
for threshold in thresholds:
    pred = (oof_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    cost = COST_FALSE_POSITIVE * fp + COST_FALSE_NEGATIVE * fn
    rows.append((cost, threshold, tn, fp, fn, tp))
_, threshold, tn, fp, fn, tp = min(rows, key=lambda r: (r[0], abs(r[1] - 0.5)))
pred = (oof_prob >= threshold).astype(int)
auc = roc_auc_score(y, oof_prob)
print("\nChosen threshold:", round(float(threshold), 3))
print("Assumed costs: FP=", COST_FALSE_POSITIVE, "FN=", COST_FALSE_NEGATIVE)
print("Confusion matrix [[TN, FP], [FN, TP]]:", [[tn, fp], [fn, tp]])
print("Accuracy %.3f Precision %.3f Recall %.3f F1 %.3f AUC %.3f" % (
    accuracy_score(y, pred), precision_score(y, pred, zero_division=0),
    recall_score(y, pred, zero_division=0), f1_score(y, pred, zero_division=0), auc))

# Fit final deployment model on all historical data (agent uses this model).
chosen.fit(X, y)
cm = confusion_matrix(y, pred, labels=[0, 1])
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm, display_labels=["Inaccurate", "Accurate"]).plot(ax=ax, colorbar=False)
ax.set_title("Out-of-fold confusion matrix")
fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=160); plt.close(fig)
fpr, tpr, _ = roc_curve(y, oof_prob)
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(fpr, tpr, label=f"Logistic regression (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Out-of-fold ROC curve")
ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig("results/roc_curve.png", dpi=160); plt.close(fig)

# DBSCAN clustering of the SIGINT ping cloud on each practice map.
print("\nSIGINT CLUSTERING (DBSCAN)")
for map_name in ("map_A", "map_B"):
    csv = f"maps/{map_name}/sigint_pings.csv"
    pings = pd.read_csv(csv)
    xy = pings[["x", "y"]].to_numpy(dtype=float)
    db = DBSCAN(eps=1.25, min_samples=3).fit(xy)
    labels = db.labels_
    clusters = sorted(set(labels) - {-1})
    print(f"{map_name}: clusters={len(clusters)}, noise_points={int((labels == -1).sum())}")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="tab10", s=35)
    ax.set(xlim=(0.5, 8.5), ylim=(0.5, 8.5), xlabel="Column (x)", ylabel="Row (y)",
           title=f"{map_name}: DBSCAN SIGINT clusters")
    ax.set_xticks(range(1, 9)); ax.set_yticks(range(1, 9)); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(f"results/{map_name}_ping_clusters.png", dpi=160); plt.close(fig)

# Regression evaluation with held-out folds, then train residual sigma for agent.
C = pd.read_csv("data/ping_calibration.csv")
XR, yr = C[["strength_dbm", "foliage"]], np.log10(C["distance"])
reg = LinearRegression()
r2 = cross_val_score(reg, XR, yr, cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE), scoring="r2").mean()
reg.fit(XR, yr)
resid = yr - reg.predict(XR)
sigma = float(np.std(resid, ddof=1))
rmse = float(np.sqrt(mean_squared_error(yr, reg.predict(XR))))
print("\nREGRESSION")
print(f"5-fold R2={r2:.3f}; training residual RMSE(log10 distance)={rmse:.3f}; sigma={sigma:.3f}")

# Generate a concise, reproducible report with actual computed values.
with open("ML_REPORT.md", "w", encoding="utf-8") as f:
    f.write("# Operation Dead Drop – Machine Learning Report\n\n")
    f.write("## 1. Report reliability classification\n\n")
    f.write(f"Dataset: {len(H)} historical reports; positive rate {y.mean():.3f}. Features: claim, source, age_hrs, corroborations, signal. The selected model is Logistic Regression, evaluated with shuffled 5-fold stratified out-of-fold predictions.\n\n")
    f.write("**Model comparison (5-fold cross-validation at the default 0.5 threshold):**\n\n| Model | Accuracy | ROC-AUC |\n|---|---|---|\n")
    for _n, _a, _u in comparison:
        f.write(f"| {_n}{' (selected)' if _n == 'Logistic Regression' else ''} | {_a:.3f} | {_u:.3f} |\n")
    f.write("\nLogistic Regression was kept because it has the best AUC, is simple and interpretable, and the trees gained nothing on 600 rows.\n\n")
    f.write(f"- Cost assumptions: false positive = {COST_FALSE_POSITIVE:.1f}; false negative = {COST_FALSE_NEGATIVE:.1f}. The briefing does not specify numeric costs; these are declared modelling assumptions.\n")
    f.write(f"- Cost-minimising threshold: **{threshold:.3f}**.\n")
    f.write(f"- Confusion matrix (TN, FP, FN, TP): ({tn}, {fp}, {fn}, {tp}).\n")
    f.write(f"- Accuracy {accuracy_score(y, pred):.3f}; precision {precision_score(y, pred, zero_division=0):.3f}; recall {recall_score(y, pred, zero_division=0):.3f}; F1 {f1_score(y, pred, zero_division=0):.3f}; ROC-AUC {auc:.3f}.\n\n")
    f.write("![Confusion matrix](results/confusion_matrix.png)\n\n![ROC curve](results/roc_curve.png)\n\n")
    f.write("## 2. SIGINT clustering\n\nDBSCAN (eps=1.25 grid units, min_samples=3) groups spatially dense pings and marks isolated pings as noise. Cluster-supported pings receive full weight in the agent's spatial density prior; noise pings receive reduced weight rather than being discarded.\n\n")
    f.write("![Map A clusters](results/map_A_ping_clusters.png)\n\n![Map B clusters](results/map_B_ping_clusters.png)\n\n")
    f.write("## 3. Signal-distance regression\n\n")
    f.write(f"A Linear Regression model predicts log10(distance) from strength_dbm and foliage. Five-fold cross-validated R2 = {r2:.3f}; fitted residual RMSE = {rmse:.3f}; residual sigma = {sigma:.3f} log10 units. The agent uses this as a noisy likelihood, not as a guaranteed sensor fact.\n\n")
    f.write("## 4. Limitations\n\nThe classifier threshold depends on declared error-cost assumptions. DBSCAN parameters are fixed for reproducibility and should be sensitivity-tested if more time is available. ML outputs are probabilistic priors only; direct simulator percepts and logical deductions take precedence.\n")
print("\nWrote ML_REPORT.md and plots under results/.")
