"""
SECOM final validation of the winning model (Balanced Random Forest):
  1. Nested CV hyperparameter tuning (outer 5-fold honest score, inner 3-fold search)
  2. Temporal holdout: train on first 70% by (repaired) timestamp, test on last 30%
     -- the real stress test for tool drift / non-stationarity flagged in EDA P2
  3. Calibration (reliability) curve
  4. SHAP feature importance, mapped back to sensor IDs
"""
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (average_precision_score, roc_auc_score,
                              balanced_accuracy_score, matthews_corrcoef,
                              confusion_matrix, precision_recall_curve)
from sklearn.calibration import calibration_curve
from sklearn.pipeline import Pipeline
from imblearn.ensemble import BalancedRandomForestClassifier
import lightgbm as lgb
import shap

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

X_full = pd.read_pickle("data/clean/secom_clean.pkl")
y = X_full["target"].values
ts = X_full["Timestamp"].values
feat_cols = [c for c in X_full.columns if c not in ("target", "Timestamp")]
X = X_full[feat_cols].values
base_rate = y.mean()


def recall_at_k(y_true, scores, k_frac=0.10):
    n = len(y_true)
    k = max(1, int(np.ceil(n * k_frac)))
    top_idx = np.argsort(-scores)[:k]
    return y_true[top_idx].sum() / y_true.sum()


def make_brf(**kw):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", BalancedRandomForestClassifier(
            random_state=RANDOM_STATE, sampling_strategy="all",
            replacement=True, bootstrap=False, n_jobs=-1, **kw)),
    ])


# ===========================================================================
# 1. Nested CV hyperparameter tuning
# ===========================================================================
print("=== Nested CV tuning (Balanced Random Forest) ===")
param_dist = {
    "clf__n_estimators": [200, 300, 500],
    "clf__max_depth": [4, 6, 8, None],
    "clf__min_samples_leaf": [1, 2, 4, 8],
    "clf__max_features": ["sqrt", "log2", 0.3],
}

outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

nested_scores = {"pr_auc": [], "roc_auc": [], "recall_at_10pct": [], "ber": [], "mcc": []}
best_params_per_fold = []
t0 = time.time()
for fold_i, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
    Xtr, Xte = X[train_idx], X[test_idx]
    ytr, yte = y[train_idx], y[test_idx]

    search = RandomizedSearchCV(
        make_brf(), param_dist, n_iter=12, scoring="average_precision",
        cv=inner_cv, random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(Xtr, ytr)
    best = search.best_estimator_
    best_params_per_fold.append(search.best_params_)

    scores = best.predict_proba(Xte)[:, 1]
    preds = best.predict(Xte)
    nested_scores["pr_auc"].append(average_precision_score(yte, scores))
    nested_scores["roc_auc"].append(roc_auc_score(yte, scores))
    nested_scores["recall_at_10pct"].append(recall_at_k(yte, scores, 0.10))
    nested_scores["ber"].append(1 - balanced_accuracy_score(yte, preds))
    nested_scores["mcc"].append(matthews_corrcoef(yte, preds))
    print(f"  fold {fold_i+1}/5  PR-AUC={nested_scores['pr_auc'][-1]:.3f}  "
          f"best_params={search.best_params_}")

print(f"Nested CV total time: {time.time()-t0:.1f}s")
nested_summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in nested_scores.items()}
print(json.dumps(nested_summary, indent=2))

with open("reports/nested_cv_results.json", "w") as f:
    json.dump({"scores": nested_summary, "best_params_per_fold": best_params_per_fold}, f, indent=2)

# Pick the modal/most common hyperparameter set for the final model (temporal holdout + full fit)
from collections import Counter
param_strs = [json.dumps(p, sort_keys=True) for p in best_params_per_fold]
most_common_str = Counter(param_strs).most_common(1)[0][0]
final_params = {k.replace("clf__", ""): v for k, v in json.loads(most_common_str).items()}
print(f"\nSelected hyperparameters for final model: {final_params}")

# ===========================================================================
# 2. Temporal holdout -- the real stress test
# ===========================================================================
print("\n=== Temporal holdout (train=first 70%, test=last 30%, by repaired timestamp) ===")
order = np.argsort(ts)
X_t, y_t = X[order], y[order]
split_i = int(len(X_t) * 0.70)
Xtr, Xte = X_t[:split_i], X_t[split_i:]
ytr, yte = y_t[:split_i], y_t[split_i:]
print(f"train n={len(Xtr)} (fail={ytr.sum()}, rate={ytr.mean():.3f})  "
      f"test n={len(Xte)} (fail={yte.sum()}, rate={yte.mean():.3f})")

temporal_results = {}
models_for_temporal = {
    "Balanced Random Forest (tuned)": make_brf(**final_params),
    "LightGBM (class-weighted)": Pipeline([
        ("clf", lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=7,
                                    learning_rate=0.05, min_child_samples=10,
                                    class_weight="balanced", random_state=RANDOM_STATE,
                                    verbosity=-1, n_jobs=-1))]),
}
for name, pipe in models_for_temporal.items():
    pipe.fit(Xtr, ytr)
    scores = pipe.predict_proba(Xte)[:, 1]
    preds = pipe.predict(Xte)
    temporal_results[name] = {
        "pr_auc": float(average_precision_score(yte, scores)),
        "roc_auc": float(roc_auc_score(yte, scores)),
        "recall_at_10pct": float(recall_at_k(yte, scores, 0.10)),
        "ber": float(1 - balanced_accuracy_score(yte, preds)),
        "mcc": float(matthews_corrcoef(yte, preds)),
        "confusion_matrix": confusion_matrix(yte, preds).tolist(),
    }
    print(f"  {name:38s} PR-AUC={temporal_results[name]['pr_auc']:.3f}  "
          f"ROC-AUC={temporal_results[name]['roc_auc']:.3f}  "
          f"R@10%={temporal_results[name]['recall_at_10pct']:.3f}")

with open("reports/temporal_holdout_results.json", "w") as f:
    json.dump(temporal_results, f, indent=2)

# ===========================================================================
# 3. Calibration curve (Balanced RF, temporal test set)
# ===========================================================================
brf_final = make_brf(**final_params)
brf_final.fit(Xtr, ytr)
scores_test = brf_final.predict_proba(Xte)[:, 1]

frac_pos, mean_pred = calibration_curve(yte, scores_test, n_bins=8, strategy="quantile")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
ax = axes[0]
ax.plot([0, 1], [0, 1], ls="--", color="gray", label="perfectly calibrated")
ax.plot(mean_pred, frac_pos, marker="o", color="darkred", label="Balanced RF (temporal test)")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed fail rate")
ax.set_title("Calibration (reliability) curve", fontsize=12)
ax.legend(fontsize=9)

ax2 = axes[1]
precision, recall, _ = precision_recall_curve(yte, scores_test)
ax2.step(recall, precision, color="darkred", where="post", label="Balanced RF")
ax2.axhline(base_rate, color="gray", ls="--", lw=1, label=f"no-skill ({base_rate:.3f})")
ax2.set_xlabel("Recall")
ax2.set_ylabel("Precision")
ax2.set_ylim(0, 1.02)
ax2.set_title("Precision-Recall curve (temporal test)", fontsize=12)
ax2.legend(fontsize=9)
plt.tight_layout()
plt.savefig("reports/figures/P8_calibration_pr_curve.png", dpi=130)
plt.close()

# ===========================================================================
# 4. SHAP feature importance (fit on all data for interpretation only)
# ===========================================================================
print("\n=== SHAP feature importance ===")
imputer = SimpleImputer(strategy="median").fit(X)
X_imp = imputer.transform(X)
brf_interp = BalancedRandomForestClassifier(
    random_state=RANDOM_STATE, sampling_strategy="all", replacement=True,
    bootstrap=False, n_jobs=-1, **final_params)
brf_interp.fit(X_imp, y)

explainer = shap.TreeExplainer(brf_interp)
sample_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_imp), size=min(400, len(X_imp)), replace=False)
shap_values = explainer.shap_values(X_imp[sample_idx])
if isinstance(shap_values, list):
    sv = shap_values[1]  # class 1 = fail
elif shap_values.ndim == 3:
    sv = shap_values[:, :, 1]
else:
    sv = shap_values

mean_abs_shap = np.abs(sv).mean(axis=0)
shap_df = pd.DataFrame({"feature": feat_cols, "mean_abs_shap": mean_abs_shap}).sort_values(
    "mean_abs_shap", ascending=False).reset_index(drop=True)
shap_df.to_csv("reports/tables/shap_feature_importance.csv", index=False)

top15 = shap_df.head(15)
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top15["feature"][::-1], top15["mean_abs_shap"][::-1], color="teal")
ax.set_xlabel("Mean |SHAP value|  (impact on fail-probability output)")
ax.set_title("Top-15 Sensors by SHAP Importance (Balanced Random Forest)", fontsize=12)
plt.tight_layout()
plt.savefig("reports/figures/P9_shap_importance.png", dpi=130)
plt.close()

print(top15.to_string(index=False))
print("\nSaved: reports/figures/P8_calibration_pr_curve.png, P9_shap_importance.png")
print("Saved: reports/tables/shap_feature_importance.csv, reports/nested_cv_results.json, reports/temporal_holdout_results.json")
