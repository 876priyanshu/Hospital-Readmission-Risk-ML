import json
import os
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier
import shap

from src.pipeline import PyTorchMLPClassifier, make_pipe

SEED = 42
np.random.seed(SEED)
os.makedirs("outputs", exist_ok=True)
os.makedirs("artifacts", exist_ok=True)

# ==========================================
# 1. Load Data & Real-World Data Quality Audit
# ==========================================
dataset = fetch_ucirepo(id=296)  # Diabetes 130-US Hospitals (101,766 rows)
X_raw = dataset.data.features.copy()
y_raw = dataset.data.targets.iloc[:, 0].copy()
ids = dataset.data.ids.copy()

# Replace '?' with NaN for accurate missingness audit
X_raw = X_raw.replace("?", np.nan)
missing_pct = (X_raw.isna().mean() * 100).sort_values(ascending=False)

print(f"Raw dataset shape: {X_raw.shape} | Unique patients: {ids['patient_nbr'].nunique()}")
print("\nTop 5 columns by missingness (%):")
print(missing_pct.head(5).round(2).to_string())

# Domain cleaning: drop expired/hospice discharges (cannot be readmitted)
expired_codes = {11, 13, 14, 19, 20, 21}
valid_mask = ~X_raw["discharge_disposition_id"].isin(expired_codes)
X = X_raw.loc[valid_mask].reset_index(drop=True)
y = (y_raw.loc[valid_mask].reset_index(drop=True) == "<30").astype(int)
groups = ids.loc[valid_mask, "patient_nbr"].reset_index(drop=True)

print(f"\nAfter removing expired/hospice discharges: {X.shape[0]} rows | Unique patients: {groups.nunique()}")
print(f"30-Day Readmission Rate (Positive Class): {y.mean()*100:.2f}% ({y.sum()} / {len(y)})")

# ==========================================
# 2. Patient-Grouped Holdout Split (Zero Patient Leakage)
# ==========================================
sgkf_holdout = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, test_idx = next(sgkf_holdout.split(X, y, groups))

X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
y_train, y_test = y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)
g_train, g_test = groups.iloc[train_idx].reset_index(drop=True), groups.iloc[test_idx].reset_index(drop=True)

overlap = len(set(g_train).intersection(set(g_test)))
print(f"Train: {len(X_train)} rows | Holdout Test: {len(X_test)} rows | Patient overlap: {overlap}")

# ==========================================
# 3. 10-Fold Patient-Grouped Stratified CV
# ==========================================
sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
scale_pos = float((len(y_train) - y_train.sum()) / y_train.sum())

models = {
    "Logistic Regression": LogisticRegression(max_iter=500, class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=12, class_weight="balanced", n_jobs=-1, random_state=SEED),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.05, random_state=SEED),
    "XGBoost": XGBClassifier(
        n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=-1
    ),
    "PyTorch MLP": PyTorchMLPClassifier(hidden_dim=64, lr=1e-3, epochs=12, batch_size=512, random_state=SEED),
}
models["Soft Voting Ensemble"] = VotingClassifier(
    estimators=[("hgb", models["HistGradientBoosting"]), ("xgb", models["XGBoost"]), ("lr", models["Logistic Regression"])],
    voting="soft",
)

scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "brier": "neg_brier_score"}

print("\n=== 10-Fold StratifiedGroupKFold CV (Grouped by patient_nbr) ===")
cv_results = {}
rows = []
for name, clf in models.items():
    pipe = make_pipe(clf, X_train)
    n_jobs = 1 if name in ("PyTorch MLP", "Random Forest", "XGBoost") else -1
    res = cross_validate(pipe, X_train, y_train, groups=g_train, cv=sgkf, scoring=scoring, n_jobs=n_jobs)
    cv_results[name] = res
    rows.append({
        "Model": name,
        "ROC-AUC": f"{res['test_roc_auc'].mean():.4f} ± {res['test_roc_auc'].std():.4f}",
        "PR-AUC": f"{res['test_pr_auc'].mean():.4f} ± {res['test_pr_auc'].std():.4f}",
        "Brier": f"{-res['test_brier'].mean():.4f}",
    })
print(pd.DataFrame(rows).to_string(index=False))

# ==========================================
# 4. Paired Wilcoxon Test vs Logistic Regression (10 Folds)
# ==========================================
print("\n=== Paired Wilcoxon Signed-Rank Test vs Logistic Regression (ROC-AUC) ===")
base_auc = cv_results["Logistic Regression"]["test_roc_auc"]
for name in models:
    if name == "Logistic Regression":
        continue
    diff = cv_results[name]["test_roc_auc"] - base_auc
    p_val = wilcoxon(cv_results[name]["test_roc_auc"], base_auc).pvalue
    sig = "Significant (p < 0.05)" if p_val < 0.05 else "Not significant"
    print(f"  {name:<22} | Mean diff: {diff.mean():+.4f} | p-value: {p_val:.4f} ({sig})")

# ==========================================
# 5. Fit Best Model (XGBoost) & Clinical Thresholding on OOF
# ==========================================
best_pipe = make_pipe(models["XGBoost"], X_train)
oof_probs = cross_val_predict(best_pipe, X_train, y_train, groups=g_train, cv=StratifiedGroupKFold(n_splits=5), method="predict_proba")[:, 1]

precisions, recalls, thresholds = precision_recall_curve(y_train, oof_probs)
f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-8)
opt_threshold = float(thresholds[np.argmax(f1_scores)])

best_pipe.fit(X_train, y_train)
test_probs = best_pipe.predict_proba(X_test)[:, 1]
preds_default = (test_probs >= 0.50).astype(int)
preds_tuned = (test_probs >= opt_threshold).astype(int)

brier = brier_score_loss(y_test, test_probs)
print("\n=== Final Holdout Test Evaluation (Untouched Patients) ===")
print(f"ROC-AUC: {roc_auc_score(y_test, test_probs):.4f} | PR-AUC: {average_precision_score(y_test, test_probs):.4f} (Baseline={y_test.mean():.4f}) | Brier: {brier:.4f}")
print(f"[Default 0.50]   Recall: {recall_score(y_test, preds_default):.4f} | Precision: {precision_score(y_test, preds_default):.4f} | F1: {f1_score(y_test, preds_default):.4f}")
print(f"[Tuned {opt_threshold:.3f}]    Recall: {recall_score(y_test, preds_tuned):.4f} | Precision: {precision_score(y_test, preds_tuned):.4f} | F1: {f1_score(y_test, preds_tuned):.4f}")
print(f"Confusion Matrix (Tuned Threshold):\n{confusion_matrix(y_test, preds_tuned)}")

# Calibration Curve
prob_true, prob_pred = calibration_curve(y_test, test_probs, n_bins=10)
plt.figure(figsize=(6, 5))
plt.plot(prob_pred, prob_true, marker="o", label=f"XGBoost (Brier={brier:.4f})")
plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfectly Calibrated")
plt.xlabel("Mean Predicted Probability"); plt.ylabel("Fraction of Positives")
plt.title("Calibration Curve (Holdout Test Set)"); plt.legend(); plt.tight_layout()
plt.savefig("outputs/calibration_curve.png", dpi=150); plt.close()

# ==========================================
# 6. TreeSHAP Interpretability (2,000-Row Holdout Sample)
# ==========================================
X_test_sample = X_test.sample(n=min(2000, len(X_test)), random_state=SEED)
X_test_tr = best_pipe[:-1].transform(X_test_sample)
feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
shap_vals = shap.TreeExplainer(best_pipe.named_steps["clf"]).shap_values(X_test_tr)

plt.figure(figsize=(9, 6))
shap.summary_plot(shap_vals, X_test_tr, feature_names=feat_names, max_display=15, show=False)
plt.tight_layout()
plt.savefig("outputs/shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

# ==========================================
# 7. Robustness: Missingness Stress Test
# ==========================================
print("\n=== Robustness: Additional Random Missingness on Holdout ===")
for miss_rate in [0.0, 0.10, 0.25]:
    rng = np.random.default_rng(SEED)
    X_miss = X_test.copy()
    mask = rng.random(X_miss.shape) < miss_rate
    X_miss = X_miss.mask(mask, np.nan)
    probs = best_pipe.predict_proba(X_miss)[:, 1]
    print(f"  +{int(miss_rate*100):>2}% Missing -> ROC-AUC: {roc_auc_score(y_test, probs):.4f} | PR-AUC: {average_precision_score(y_test, probs):.4f}")

# ==========================================
# 8. Save Artifacts for FastAPI Serving
# ==========================================
joblib.dump(best_pipe, "artifacts/best_model.joblib")
with open("artifacts/metadata.json", "w") as f:
    json.dump({"raw_features": list(X.columns), "threshold": opt_threshold}, f, indent=2)
print("\nSaved artifacts/best_model.joblib, artifacts/metadata.json, and plots in outputs/.")