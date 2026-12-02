"""
SECOM data cleaning.

Fixes, in order:
  1. Repair corrupted timestamps (day/month swapped on a subset of rows)
  2. Relabel -1/+1 -> 0/1 (0=pass, 1=fail) so "positive" means "fail"
  3. Low-information columns: any column with zero variance among its
     OBSERVED (non-missing) values -- whether truly constant or "single
     value plus scattered missingness" (all 116 "constant" columns in
     this dataset turn out to be the latter) -- is tested for whether
     its is_missing indicator predicts the target. Kept as a binary
     indicator if significant (chi-square, p<0.05), dropped otherwise.
  4. Collapse exact-duplicate columns to one representative each
  5. Columns with >50% missing (but not zero-variance): same
     is_missing-indicator test as step 3.
Everything else (imputation, winsorizing, scaling) happens inside the
CV pipeline in 03_models.py to avoid leakage.
"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

RAW = "data/raw/uci-secom.csv"
OUT_PKL = "data/clean/secom_clean.pkl"
OUT_REPORT = "reports/cleaning_report.json"

df = pd.read_csv(RAW)
n_rows_raw, n_cols_raw = df.shape
report = {"raw_shape": [n_rows_raw, n_cols_raw]}

# ---------------------------------------------------------------------------
# 1. Repair timestamps
# ---------------------------------------------------------------------------
def parse_swap(t):
    y, m, d = int(t[:4]), int(t[5:7]), int(t[8:10])
    if m not in (7, 8, 9, 10):  # documented collection window is Jul-Oct 2008
        m, d = d, m
    rest = t[10:]
    return f"{y:04d}-{m:02d}-{d:02d}{rest}"

fixed = df["Time"].apply(parse_swap)
ts = pd.to_datetime(fixed, format="%Y-%m-%d %H:%M:%S", errors="coerce")
n_swapped = int((fixed != df["Time"]).sum())
n_unparsed = int(ts.isna().sum())
df["Timestamp"] = ts
report["timestamps_repaired"] = n_swapped
report["timestamps_unparseable_after_repair"] = n_unparsed

order = df["Timestamp"].argsort(kind="stable")
df = df.iloc[order].reset_index(drop=True)
report["time_span"] = [str(df["Timestamp"].min()), str(df["Timestamp"].max())]

# ---------------------------------------------------------------------------
# 2. Relabel
# ---------------------------------------------------------------------------
df["target"] = (df["Pass/Fail"] == 1).astype(int)  # 1 = fail (rare, positive)
report["class_counts"] = {"pass_0": int((df["target"] == 0).sum()),
                           "fail_1": int((df["target"] == 1).sum())}
report["fail_rate"] = float(df["target"].mean())
y = df["target"].values

sensor_cols = [c for c in df.columns if c not in ("Time", "Timestamp", "Pass/Fail", "target")]
X = df[sensor_cols].apply(pd.to_numeric, errors="coerce")


def missingness_signal_test(series, y, alpha=0.05):
    """Chi-square test of is_missing(series) vs y. Returns (keep_bool, p_value)."""
    ind = series.isna().astype(int)
    if ind.nunique() < 2:
        return False, None, ind
    table = pd.crosstab(ind, y)
    if table.shape != (2, 2):
        return False, None, ind
    chi2, p, _, _ = stats.chi2_contingency(table)
    return (p < alpha), float(p), ind


# ---------------------------------------------------------------------------
# 3. Zero-variance-in-observed-values columns
# ---------------------------------------------------------------------------
nunique = X.nunique(dropna=True)
zero_var_cols = nunique[nunique <= 1].index.tolist()
zero_var_no_missing = [c for c in zero_var_cols if X[c].isna().sum() == 0]  # truly constant
zero_var_with_missing = [c for c in zero_var_cols if X[c].isna().sum() > 0]  # single value + gaps

kept_zero_var_indicators = []
new_indicator_cols = {}
for c in zero_var_with_missing:
    keep, p, ind = missingness_signal_test(X[c], y)
    if keep:
        new_indicator_cols[f"{c}__is_missing"] = ind
        kept_zero_var_indicators.append({"col": c, "p_value": p})

X = X.drop(columns=zero_var_cols)
report["zero_variance_columns_total"] = len(zero_var_cols)
report["zero_variance_truly_constant_no_missing"] = len(zero_var_no_missing)
report["zero_variance_single_value_plus_missing"] = len(zero_var_with_missing)
report["zero_variance_kept_as_missing_indicator"] = kept_zero_var_indicators

# ---------------------------------------------------------------------------
# 4. Collapse exact-duplicate columns (on the surviving, varying columns)
# ---------------------------------------------------------------------------
seen = {}
for c in X.columns:
    key = tuple(X[c].fillna(-999999.123456).round(6).values.tolist())
    seen.setdefault(key, []).append(c)

dup_groups = [cols for cols in seen.values() if len(cols) > 1]
keep_cols = [cols[0] for cols in seen.values()]
n_dup_removed = X.shape[1] - len(keep_cols)
X = X[keep_cols]
report["duplicate_column_groups"] = len(dup_groups)
report["duplicate_columns_removed"] = int(n_dup_removed)

os.makedirs("reports", exist_ok=True)
with open("reports/duplicate_column_groups.json", "w") as f:
    json.dump(dup_groups, f, indent=2)

# ---------------------------------------------------------------------------
# 5. High-missing (but non-constant) columns
# ---------------------------------------------------------------------------
miss_rate = X.isna().mean()
high_missing = miss_rate[miss_rate > 0.50].index.tolist()

kept_high_missing_indicators = []
dropped_high_missing = 0
for c in high_missing:
    keep, p, ind = missingness_signal_test(X[c], y)
    if keep:
        new_indicator_cols[f"{c}__is_missing"] = ind
        kept_high_missing_indicators.append({"col": c, "p_value": p})
    else:
        dropped_high_missing += 1
    X = X.drop(columns=[c])

report["high_missing_columns_total"] = len(high_missing)
report["high_missing_kept_as_indicator"] = kept_high_missing_indicators
report["high_missing_dropped_entirely"] = dropped_high_missing

# ---------------------------------------------------------------------------
# Final assembly
# ---------------------------------------------------------------------------
if new_indicator_cols:
    X = pd.concat([X, pd.DataFrame(new_indicator_cols, index=X.index)], axis=1)

X["target"] = y
X["Timestamp"] = df["Timestamp"].values
X = X.reset_index(drop=True)

report["clean_shape"] = list(X.shape)
report["remaining_missing_rate"] = float(
    X.drop(columns=["target", "Timestamp"]).isna().mean().mean()
)

os.makedirs("data/clean", exist_ok=True)
X.to_pickle(OUT_PKL)

with open(OUT_REPORT, "w") as f:
    json.dump(report, f, indent=2, default=str)

print(json.dumps(report, indent=2, default=str))
