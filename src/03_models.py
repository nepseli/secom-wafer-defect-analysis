"""
SECOM model comparison + imbalance-handling ablation.

Everything (imputation, winsorizing, scaling, resampling) lives inside
an imblearn Pipeline so it is refit per-fold -- no leakage.

Primary metric: PR-AUC (average precision) against the 6.64% no-skill
floor. Also reports ROC-AUC, recall @ top-10% alarm budget, balanced
error rate (BER, comparable to the published UCI baseline), MCC, and
per-fit / per-wafer timing.
"""
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, FunctionTransformer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (average_precision_score, roc_auc_score,
                              balanced_accuracy_score, matthews_corrcoef,
                              confusion_matrix)
from sklearn.pipeline import Pipeline as SkPipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.ensemble import BalancedRandomForestClassifier
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

X_full = pd.read_pickle("data/clean/secom_clean.pkl")
y = X_full["target"].values
feat_cols = [c for c in X_full.columns if c not in ("target", "Timestamp")]
X = X_full[feat_cols].values
n_pos, n_neg = int(y.sum()), int((1 - y).sum())
base_rate = y.mean()
scale_pos_weight = n_neg / n_pos

with open("reports/eda_summary.json") as f:
    eda = json.load(f)
top6_sensors = [d["sensor"] for d in eda["top6_sensors"]]
top6_idx = [feat_cols.index(s) for s in top6_sensors]


def winsorize_fit_transform_factory():
    """Returns a FunctionTransformer-compatible winsorizer fit per-fold via a class."""
    class Winsorizer:
        def __init__(self, lower=0.01, upper=0.99):
            self.lower, self.upper = lower, upper
        def fit(self, Xarr, y=None):
            self.lo_ = np.nanpercentile(Xarr, self.lower * 100, axis=0)
            self.hi_ = np.nanpercentile(Xarr, self.upper * 100, axis=0)
            return self
        def transform(self, Xarr):
            return np.clip(Xarr, self.lo_, self.hi_)
        def fit_transform(self, Xarr, y=None):
            return self.fit(Xarr).transform(Xarr)
        def get_params(self, deep=True):
            return {"lower": self.lower, "upper": self.upper}
        def set_params(self, **params):
            for k, v in params.items():
                setattr(self, k, v)
            return self
    return Winsorizer()


def recall_at_k(y_true, scores, k_frac=0.10):
    n = len(y_true)
    k = max(1, int(np.ceil(n * k_frac)))
    top_idx = np.argsort(-scores)[:k]
    caught = y_true[top_idx].sum()
    total_pos = y_true.sum()
    return caught / total_pos if total_pos > 0 else np.nan


def linear_preproc():
    return [
        ("impute", SimpleImputer(strategy="median")),
        ("winsor", winsorize_fit_transform_factory()),
        ("scale", RobustScaler()),
    ]


def tree_preproc_lgbm_xgb():
    # native NaN handling -- no imputation
    return []


def rf_preproc():
    return [("impute", SimpleImputer(strategy="median"))]


MODELS = {}

MODELS["Baseline: majority class"] = {
    "steps": [("impute", SimpleImputer(strategy="median"))],
    "clf": DummyClassifier(strategy="most_frequent"),
    "resample": None,
    "score_fn": "predict_proba",
}

MODELS["Baseline: top-6 univariate LR"] = {
    "steps": [("select", FunctionTransformer(lambda A: A[:, top6_idx])),
              ("impute", SimpleImputer(strategy="median")),
              ("scale", RobustScaler())],
    "clf": LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
    "resample": None,
    "score_fn": "predict_proba",
}

MODELS["ElasticNet Logistic Regression"] = {
    "steps": linear_preproc(),
    "clf": LogisticRegression(penalty="elasticnet", l1_ratio=0.5, C=0.05,
                               solver="saga", class_weight="balanced",
                               max_iter=300, tol=1e-3, random_state=RANDOM_STATE),
    "resample": None,
    "score_fn": "predict_proba",
}

MODELS["Linear SVM (class-weighted)"] = {
    "steps": linear_preproc(),
    "clf": LinearSVC(class_weight="balanced", C=0.01, max_iter=5000, random_state=RANDOM_STATE),
    "resample": None,
    "score_fn": "decision_function",
}

MODELS["PCA(20) -> Logistic (PLS-DA proxy)"] = {
    "steps": linear_preproc() + [("pca", PCA(n_components=20, random_state=RANDOM_STATE))],
    "clf": LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
    "resample": None,
    "score_fn": "predict_proba",
}

MODELS["Balanced Random Forest"] = {
    "steps": rf_preproc(),
    "clf": BalancedRandomForestClassifier(
        n_estimators=300, max_depth=6, random_state=RANDOM_STATE,
        sampling_strategy="all", replacement=True, bootstrap=False, n_jobs=-1),
    "resample": None,
    "score_fn": "predict_proba",
}

MODELS["LightGBM (class-weighted)"] = {
    "steps": tree_preproc_lgbm_xgb(),
    "clf": lgb.LGBMClassifier(
        n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.05,
        min_child_samples=10, class_weight="balanced", subsample=0.8,
        colsample_bytree=0.7, random_state=RANDOM_STATE, verbosity=-1, n_jobs=-1),
    "resample": None,
    "score_fn": "predict_proba",
}

MODELS["XGBoost (scale_pos_weight)"] = {
    "steps": tree_preproc_lgbm_xgb(),
    "clf": xgb.XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, subsample=0.8, colsample_bytree=0.7,
        min_child_weight=3, reg_lambda=1.0, random_state=RANDOM_STATE,
        eval_metric="logloss", n_jobs=-1, tree_method="hist"),
    "resample": None,
    "score_fn": "predict_proba",
}


def build_pipeline(spec):
    steps = list(spec["steps"])
    if spec["resample"] is not None:
        steps.append(("resample", spec["resample"]))
        steps.append(("clf", spec["clf"]))
        return ImbPipeline(steps)
    else:
        steps.append(("clf", spec["clf"]))
        return SkPipeline(steps)


def get_scores(pipe, X_test, score_fn):
    if score_fn == "predict_proba":
        return pipe.predict_proba(X_test)[:, 1]
    else:
        return pipe.decision_function(X_test)


# ===========================================================================
# Repeated stratified CV sweep
# ===========================================================================
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
splits = list(cv.split(X, y))

results = []
t_sweep_start = time.time()
for name, spec in MODELS.items():
    fold_metrics = {"pr_auc": [], "roc_auc": [], "recall_at_10pct": [],
                     "ber": [], "mcc": [], "fit_time_s": [], "predict_us_per_wafer": []}
    for train_idx, test_idx in splits:
        Xtr, Xte = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        pipe = build_pipeline(spec)
        t0 = time.time()
        pipe.fit(Xtr, ytr)
        fit_time = time.time() - t0

        t0 = time.time()
        scores = get_scores(pipe, Xte, spec["score_fn"])
        pred_time = (time.time() - t0) / len(Xte) * 1e6  # microseconds/wafer

        preds = pipe.predict(Xte)
        pr_auc = average_precision_score(yte, scores) if len(np.unique(yte)) > 1 else np.nan
        roc_auc = roc_auc_score(yte, scores) if len(np.unique(yte)) > 1 else np.nan
        rk = recall_at_k(yte, scores, 0.10)
        ber = 1 - balanced_accuracy_score(yte, preds)
        mcc = matthews_corrcoef(yte, preds)

        fold_metrics["pr_auc"].append(pr_auc)
        fold_metrics["roc_auc"].append(roc_auc)
        fold_metrics["recall_at_10pct"].append(rk)
        fold_metrics["ber"].append(ber)
        fold_metrics["mcc"].append(mcc)
        fold_metrics["fit_time_s"].append(fit_time)
        fold_metrics["predict_us_per_wafer"].append(pred_time)

    row = {"model": name}
    for k, v in fold_metrics.items():
        arr = np.array(v, dtype=float)
        row[f"{k}_mean"] = np.nanmean(arr)
        row[f"{k}_std"] = np.nanstd(arr)
    results.append(row)
    print(f"[{time.time()-t_sweep_start:6.1f}s] {name:38s} "
          f"PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f}  "
          f"ROC-AUC={row['roc_auc_mean']:.3f}  "
          f"R@10%={row['recall_at_10pct_mean']:.3f}  "
          f"BER={row['ber_mean']:.3f}  "
          f"fit={row['fit_time_s_mean']*1000:.0f}ms")

# ---------------------------------------------------------------------------
# Unsupervised comparators: Isolation Forest / One-Class SVM (train on pass-only)
# ---------------------------------------------------------------------------
for name, clf_factory in [
    ("Isolation Forest (unsupervised, pass-only)", lambda: IsolationForest(
        n_estimators=200, contamination=base_rate, random_state=RANDOM_STATE, n_jobs=-1)),
    ("One-Class SVM (unsupervised, pass-only)", lambda: OneClassSVM(nu=base_rate, kernel="rbf", gamma="scale")),
]:
    fold_metrics = {"pr_auc": [], "roc_auc": [], "recall_at_10pct": [],
                     "ber": [], "mcc": [], "fit_time_s": [], "predict_us_per_wafer": []}
    for train_idx, test_idx in splits:
        Xtr, Xte = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        imputer = SimpleImputer(strategy="median").fit(Xtr)
        Xtr_i, Xte_i = imputer.transform(Xtr), imputer.transform(Xte)
        winz = winsorize_fit_transform_factory().fit(Xtr_i)
        Xtr_i, Xte_i = winz.transform(Xtr_i), winz.transform(Xte_i)
        scaler = RobustScaler().fit(Xtr_i)
        Xtr_i, Xte_i = scaler.transform(Xtr_i), scaler.transform(Xte_i)

        Xtr_pass = Xtr_i[ytr == 0]
        clf = clf_factory()
        t0 = time.time()
        clf.fit(Xtr_pass)
        fit_time = time.time() - t0

        t0 = time.time()
        raw_scores = -clf.score_samples(Xte_i)  # higher = more anomalous = more likely fail
        pred_time = (time.time() - t0) / len(Xte_i) * 1e6
        preds = (clf.predict(Xte_i) == -1).astype(int)

        pr_auc = average_precision_score(yte, raw_scores) if len(np.unique(yte)) > 1 else np.nan
        roc_auc = roc_auc_score(yte, raw_scores) if len(np.unique(yte)) > 1 else np.nan
        rk = recall_at_k(yte, raw_scores, 0.10)
        ber = 1 - balanced_accuracy_score(yte, preds)
        mcc = matthews_corrcoef(yte, preds)

        fold_metrics["pr_auc"].append(pr_auc)
        fold_metrics["roc_auc"].append(roc_auc)
        fold_metrics["recall_at_10pct"].append(rk)
        fold_metrics["ber"].append(ber)
        fold_metrics["mcc"].append(mcc)
        fold_metrics["fit_time_s"].append(fit_time)
        fold_metrics["predict_us_per_wafer"].append(pred_time)

    row = {"model": name}
    for k, v in fold_metrics.items():
        arr = np.array(v, dtype=float)
        row[f"{k}_mean"] = np.nanmean(arr)
        row[f"{k}_std"] = np.nanstd(arr)
    results.append(row)
    print(f"[{time.time()-t_sweep_start:6.1f}s] {name:38s} "
          f"PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f}  "
          f"ROC-AUC={row['roc_auc_mean']:.3f}  "
          f"R@10%={row['recall_at_10pct_mean']:.3f}  "
          f"BER={row['ber_mean']:.3f}  "
          f"fit={row['fit_time_s_mean']*1000:.0f}ms")

results_df = pd.DataFrame(results).sort_values("pr_auc_mean", ascending=False)
results_df.insert(1, "no_skill_pr_auc", base_rate)
results_df.to_csv("reports/tables/model_comparison.csv", index=False)

total_sweep_time = time.time() - t_sweep_start
print(f"\nTotal model sweep time: {total_sweep_time:.1f}s")
print(results_df[["model", "pr_auc_mean", "roc_auc_mean", "recall_at_10pct_mean", "ber_mean", "fit_time_s_mean"]].to_string(index=False))

# ===========================================================================
# Imbalance-handling ablation on LightGBM (the primary candidate)
# ===========================================================================
print("\n=== Imbalance-handling ablation (LightGBM) ===")
ablation_variants = {
    "none (no weighting, no resampling)": dict(
        steps=[], clf=lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=7,
                                          learning_rate=0.05, min_child_samples=10,
                                          random_state=RANDOM_STATE, verbosity=-1, n_jobs=-1),
        resample=None),
    "class_weight=balanced": dict(
        steps=[], clf=lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=7,
                                          learning_rate=0.05, min_child_samples=10,
                                          class_weight="balanced", random_state=RANDOM_STATE,
                                          verbosity=-1, n_jobs=-1),
        resample=None),
    "SMOTE oversample (train fold only)": dict(
        steps=[("impute", SimpleImputer(strategy="median"))],
        clf=lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=7,
                                learning_rate=0.05, min_child_samples=10,
                                random_state=RANDOM_STATE, verbosity=-1, n_jobs=-1),
        resample=SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
    "SMOTE + class_weight=balanced": dict(
        steps=[("impute", SimpleImputer(strategy="median"))],
        clf=lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=7,
                                learning_rate=0.05, min_child_samples=10,
                                class_weight="balanced", random_state=RANDOM_STATE,
                                verbosity=-1, n_jobs=-1),
        resample=SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
    "Random undersample (majority)": dict(
        steps=[("impute", SimpleImputer(strategy="median"))],
        clf=lgb.LGBMClassifier(n_estimators=200, max_depth=3, num_leaves=7,
                                learning_rate=0.05, min_child_samples=10,
                                random_state=RANDOM_STATE, verbosity=-1, n_jobs=-1),
        resample=RandomUnderSampler(random_state=RANDOM_STATE)),
}

ablation_results = []
for name, spec in ablation_variants.items():
    fold_metrics = {"pr_auc": [], "roc_auc": [], "recall_at_10pct": [], "ber": []}
    for train_idx, test_idx in splits:
        Xtr, Xte = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        pipe = build_pipeline(spec)
        pipe.fit(Xtr, ytr)
        scores = get_scores(pipe, Xte, "predict_proba")
        preds = pipe.predict(Xte)
        fold_metrics["pr_auc"].append(average_precision_score(yte, scores))
        fold_metrics["roc_auc"].append(roc_auc_score(yte, scores))
        fold_metrics["recall_at_10pct"].append(recall_at_k(yte, scores, 0.10))
        fold_metrics["ber"].append(1 - balanced_accuracy_score(yte, preds))
    row = {"variant": name}
    for k, v in fold_metrics.items():
        arr = np.array(v, dtype=float)
        row[f"{k}_mean"] = np.nanmean(arr)
        row[f"{k}_std"] = np.nanstd(arr)
    ablation_results.append(row)
    print(f"  {name:38s} PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f}  "
          f"ROC-AUC={row['roc_auc_mean']:.3f}  R@10%={row['recall_at_10pct_mean']:.3f}  BER={row['ber_mean']:.3f}")

ablation_df = pd.DataFrame(ablation_results).sort_values("pr_auc_mean", ascending=False)
ablation_df.to_csv("reports/tables/imbalance_ablation.csv", index=False)

print("\nSaved: reports/tables/model_comparison.csv, reports/tables/imbalance_ablation.csv")
