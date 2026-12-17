# Operation Dead Drop – Machine Learning Report

## 1. Report reliability classification

Dataset: 600 historical reports; positive rate 0.483. Features: claim, source, age_hrs, corroborations, signal. The selected model is Logistic Regression, evaluated with shuffled 5-fold stratified out-of-fold predictions.

**Model comparison (5-fold cross-validation at the default 0.5 threshold):**

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression (selected) | 0.745 | 0.821 |
| Random Forest | 0.723 | 0.809 |
| Gradient Boosting | 0.735 | 0.805 |

Logistic Regression was kept because it has the best AUC, is simple and interpretable, and the trees gained nothing on 600 rows.

- Cost assumptions: false positive = 1.0; false negative = 2.0. The briefing does not specify numeric costs; these are declared modelling assumptions.
- Cost-minimising threshold: **0.325**.
- Confusion matrix (TN, FP, FN, TP): (176, 134, 32, 258).
- Accuracy 0.723; precision 0.658; recall 0.890; F1 0.757; ROC-AUC 0.819.

![Confusion matrix](results/confusion_matrix.png)

![ROC curve](results/roc_curve.png)

## 2. SIGINT clustering

DBSCAN (eps=1.25 grid units, min_samples=3) groups spatially dense pings and marks isolated pings as noise. Cluster-supported pings receive full weight in the agent's spatial density prior; noise pings receive reduced weight rather than being discarded.

![Map A clusters](results/map_A_ping_clusters.png)

![Map B clusters](results/map_B_ping_clusters.png)

## 3. Signal-distance regression

A Linear Regression model predicts log10(distance) from strength_dbm and foliage. Five-fold cross-validated R2 = 0.876; fitted residual RMSE = 0.105; residual sigma = 0.105 log10 units. The agent uses this as a noisy likelihood, not as a guaranteed sensor fact.

## 4. Limitations

The classifier threshold depends on declared error-cost assumptions. DBSCAN parameters are fixed for reproducibility and should be sensitivity-tested if more time is available. ML outputs are probabilistic priors only; direct simulator percepts and logical deductions take precedence.
