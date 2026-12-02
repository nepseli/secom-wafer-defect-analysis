"""
SECOM EDA: 2 tables + 7 figures, each answering one specific question.
Reads the cleaned pickle from 01_clean.py. EDA-only median imputation is
used strictly for visualization (never for model training/eval).
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import RobustScaler

sns.set_theme(style="whitegrid", context="notebook")
FIG_DIR = "reports/figures"
TAB_DIR = "reports/tables"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

X_full = pd.read_pickle("data/clean/secom_clean.pkl")
y = X_full["target"].values
ts = X_full["Timestamp"]
feat_cols = [c for c in X_full.columns if c not in ("target", "Timestamp")]
sensor_cols = [c for c in feat_cols if not c.endswith("__is_missing")]
X = X_full[feat_cols].copy()

with open("reports/cleaning_report.json") as f:
    clean_report = json.load(f)

raw = pd.read_csv("data/raw/uci-secom.csv")

# ===========================================================================
# T1 -- Dataset fact sheet
# ===========================================================================
t1 = {
    "Raw shape (rows x cols)": f"{clean_report['raw_shape'][0]} x {clean_report['raw_shape'][1]-2} sensors",
    "Clean shape (rows x features)": f"{X.shape[0]} x {len(feat_cols)}",
    "Class counts": f"pass={clean_report['class_counts']['pass_0']}, fail={clean_report['class_counts']['fail_1']}",
    "Fail (base) rate": f"{clean_report['fail_rate']:.4f} ({clean_report['fail_rate']*100:.2f}%)",
    "Imbalance ratio (pass:fail)": f"{clean_report['class_counts']['pass_0']/clean_report['class_counts']['fail_1']:.1f} : 1",
    "Raw missing rate (overall)": f"{raw.drop(columns=['Time','Pass/Fail']).isna().mean().mean()*100:.2f}%",
    "Remaining missing rate (clean)": f"{clean_report['remaining_missing_rate']*100:.2f}%",
    "Timestamps repaired (day/month swap)": clean_report["timestamps_repaired"],
    "Time span (repaired)": f"{clean_report['time_span'][0]} to {clean_report['time_span'][1]}",
    "Duplicate rows": int(raw.duplicated(subset=[c for c in raw.columns if c not in ("Time",)]).sum()),
}
pd.Series(t1, name="value").to_csv(f"{TAB_DIR}/T1_fact_sheet.csv")
print("=== T1: Dataset Fact Sheet ===")
for k, v in t1.items():
    print(f"  {k}: {v}")

# ===========================================================================
# T2 -- Column health inventory
# ===========================================================================
t2_rows = [
    ("Zero-variance (single value + missing)", clean_report["zero_variance_columns_total"], "dropped (no missingness signal)"),
    ("High-missing >50% (non-constant)", clean_report["high_missing_columns_total"],
     f"{len(clean_report['high_missing_kept_as_indicator'])} kept as indicator, {clean_report['high_missing_dropped_entirely']} dropped"),
    ("Duplicate columns removed", clean_report["duplicate_columns_removed"], "collapsed to representative"),
    ("Surviving numeric sensor features", len(sensor_cols), "used for modeling"),
    ("Missingness-indicator features added", len(feat_cols) - len(sensor_cols), "used for modeling"),
    ("Total raw sensor columns", clean_report["raw_shape"][1] - 2, ""),
]
t2 = pd.DataFrame(t2_rows, columns=["Category", "Count", "Disposition"])
t2.to_csv(f"{TAB_DIR}/T2_column_health.csv", index=False)
print("\n=== T2: Column Health Inventory ===")
print(t2.to_string(index=False))

# ===========================================================================
# EDA-only median imputation (visualization purposes only)
# ===========================================================================
X_imp = X.copy()
X_imp[sensor_cols] = X_imp[sensor_cols].fillna(X_imp[sensor_cols].median())

# ===========================================================================
# P1 -- Missingness structure map
# ===========================================================================
miss_mask = X[sensor_cols].isna()
order_by_time = ts.argsort().values
col_order = miss_mask.mean().sort_values().index.tolist()
mm = miss_mask.iloc[order_by_time][col_order].values

fig = plt.figure(figsize=(14, 8))
gs = GridSpec(1, 2, width_ratios=[20, 1], wspace=0.02)
ax = fig.add_subplot(gs[0])
ax.imshow(mm.T, aspect="auto", cmap="Greys", interpolation="none")
ax.set_xlabel("Wafer (time-ordered)")
ax.set_ylabel("Sensor column (sorted by missing rate, low -> high)")
ax.set_title("P1 -- Missingness Structure (black = missing)", fontsize=13)
ax2 = fig.add_subplot(gs[1], sharey=None)
fail_strip = y[order_by_time].reshape(1, -1)
ax2.imshow(fail_strip, aspect="auto", cmap="Reds", interpolation="none")
ax2.set_xticks([])
ax2.set_yticks([])
ax2.set_title("fail", fontsize=9)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/P1_missingness_structure.png", dpi=130)
plt.close()

# ===========================================================================
# P2 -- Class-over-time panel
# ===========================================================================
df_time = pd.DataFrame({"ts": ts, "y": y}).sort_values("ts").reset_index(drop=True)
df_time["rolling_fail_rate"] = df_time["y"].rolling(50, min_periods=10).mean()
daily = df_time.set_index("ts").resample("D")["y"].count().rename("count")

fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
axes[0].plot(df_time["ts"], df_time["rolling_fail_rate"], color="crimson", lw=1.2)
axes[0].axhline(clean_report["fail_rate"], color="black", ls="--", lw=1, label=f"base rate {clean_report['fail_rate']:.3f}")
axes[0].set_ylabel("Rolling fail rate\n(window=50 wafers)")
axes[0].set_title("P2 -- Fail Rate Stability & Throughput Over Time", fontsize=13)
axes[0].legend(loc="upper right", fontsize=9)

axes[1].bar(daily.index, daily.values, width=0.8, color="steelblue")
axes[1].set_ylabel("Wafers/day")
axes[1].set_xlabel("Date")
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/P2_class_over_time.png", dpi=130)
plt.close()

# ===========================================================================
# P3 -- Clustered correlation structure
# ===========================================================================
corr = X_imp[sensor_cols].corr().fillna(0)
dist = 1 - corr.abs()
condensed = squareform(dist.values, checks=False)
Z = linkage(condensed, method="average")
clusters = fcluster(Z, t=1 - 0.9, criterion="distance")  # r > 0.9 grouping
n_eff = len(set(clusters))

dendro = dendrogram(Z, no_plot=True)
leaf_order = dendro["leaves"]
corr_ordered = corr.values[np.ix_(leaf_order, leaf_order)]

fig = plt.figure(figsize=(11, 11))
gs = GridSpec(2, 1, height_ratios=[1, 6], hspace=0.02)
ax_d = fig.add_subplot(gs[0])
dendrogram(Z, ax=ax_d, no_labels=True, color_threshold=1 - 0.9)
ax_d.set_xticks([]); ax_d.set_ylabel("dist"); ax_d.set_title(
    f"P3 -- Clustered Correlation Structure  (effective independent groups @ r>0.9: {n_eff} of {len(sensor_cols)})",
    fontsize=12)
ax_h = fig.add_subplot(gs[1])
im = ax_h.imshow(corr_ordered, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax_h.set_xticks([]); ax_h.set_yticks([])
fig.colorbar(im, ax=ax_h, fraction=0.03, pad=0.02, label="Pearson r")
plt.savefig(f"{FIG_DIR}/P3_correlation_structure.png", dpi=130)
plt.close()

# ===========================================================================
# P4 -- Volcano plot of univariate signal (Cohen's d vs -log10 p, BH-FDR)
# ===========================================================================
fail = X_imp[y == 1]
passd = X_imp[y == 0]

effect_sizes, pvals = [], []
for c in sensor_cols:
    a, b = fail[c].values, passd[c].values
    n1, n2 = len(a), len(b)
    pooled_sd = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / pooled_sd if pooled_sd > 0 else 0.0
    try:
        _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    except ValueError:
        p = 1.0
    effect_sizes.append(d)
    pvals.append(p)

univ = pd.DataFrame({"sensor": sensor_cols, "cohens_d": effect_sizes, "p_value": pvals})
univ = univ.sort_values("p_value").reset_index(drop=True)
m = len(univ)
univ["bh_threshold"] = (np.arange(1, m + 1) / m) * 0.05
univ["bh_significant"] = univ["p_value"] <= univ["bh_threshold"]
# proper BH: significant up to the largest k where p_(k) <= (k/m)*alpha
sig_idx = univ.index[univ["bh_significant"]]
k_max = sig_idx.max() if len(sig_idx) else -1
univ["bh_significant"] = univ.index <= k_max
n_sig = int(univ["bh_significant"].sum())
univ.to_csv(f"{TAB_DIR}/univariate_signal_all_sensors.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [3, 1]})
ax = axes[0]
colors = np.where(univ["bh_significant"], "crimson", "lightgray")
ax.scatter(univ["cohens_d"], -np.log10(univ["p_value"].clip(lower=1e-300)), c=colors, s=14, alpha=0.8, edgecolor="none")
ax.axhline(-np.log10(0.05), color="steelblue", ls="--", lw=1, label="raw p=0.05")
ax.set_xlabel("Cohen's d (fail - pass)")
ax.set_ylabel("-log10(p)  [Mann-Whitney U]")
ax.set_title(f"P4 -- Univariate Signal Volcano Plot\n{n_sig}/{m} sensors BH-FDR significant (alpha=0.05)", fontsize=12)
ax.legend(fontsize=9)

ax2 = axes[1]
observed = -np.log10(np.sort(univ["p_value"].values))
expected = -np.log10(np.linspace(1 / m, 1, m))
ax2.scatter(expected, observed, s=8, color="darkorange", alpha=0.7)
lims = [0, max(expected.max(), observed.max()) * 1.05]
ax2.plot(lims, lims, color="gray", ls="--", lw=1)
ax2.set_xlabel("Expected -log10(p) [uniform null]")
ax2.set_ylabel("Observed -log10(p)")
ax2.set_title("QQ plot of p-values", fontsize=11)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/P4_volcano_plot.png", dpi=130)
plt.close()

# ===========================================================================
# P5 -- Top-6 discriminative sensors, small multiple
# ===========================================================================
top6 = univ.reindex(univ["cohens_d"].abs().sort_values(ascending=False).index).head(6)
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (_, row) in zip(axes.flat, top6.iterrows()):
    c = row["sensor"]
    sns.kdeplot(passd[c], ax=ax, fill=True, alpha=0.4, color="steelblue", label="pass", warn_singular=False)
    sns.kdeplot(fail[c], ax=ax, fill=True, alpha=0.4, color="crimson", label="fail", warn_singular=False)
    ax.set_title(f"sensor {c}  (d={row['cohens_d']:.2f}, p={row['p_value']:.1e})", fontsize=10)
    ax.set_xlabel("")
    ax.legend(fontsize=8)
fig.suptitle("P5 -- Top-6 Most Discriminative Sensors (by |Cohen's d|)", fontsize=13)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/P5_top_sensors.png", dpi=130)
plt.close()

# ===========================================================================
# P6 -- Global separability: PCA scree + PCA->t-SNE embedding
# ===========================================================================
Xs = RobustScaler().fit_transform(X_imp[sensor_cols].values)
pca_full = PCA(n_components=min(30, Xs.shape[1]), random_state=0).fit(Xs)
evr = pca_full.explained_variance_ratio_

pca20 = PCA(n_components=20, random_state=0).fit_transform(Xs)
tsne = TSNE(n_components=2, perplexity=30, random_state=0, init="pca", learning_rate="auto")
emb = tsne.fit_transform(pca20)

fig = plt.figure(figsize=(15, 6))
gs = GridSpec(1, 3, width_ratios=[1, 2, 0.08], wspace=0.35)
ax0 = fig.add_subplot(gs[0])
ax0.plot(range(1, len(evr) + 1), np.cumsum(evr), marker="o", ms=3, color="teal")
ax0.set_xlabel("Principal component")
ax0.set_ylabel("Cumulative variance explained")
ax0.set_title("Scree (cumulative)", fontsize=11)
ax0.axhline(0.8, color="gray", ls=":", lw=1)

ax1 = fig.add_subplot(gs[1])
order_plot = np.argsort(y)  # plot pass first, fail on top
sc = ax1.scatter(emb[order_plot, 0], emb[order_plot, 1],
                  c=np.array(ts)[order_plot].astype("int64"),
                  cmap="viridis", s=14, alpha=0.55, edgecolor="none")
fail_mask_plot = y[order_plot] == 1
ax1.scatter(emb[order_plot][fail_mask_plot, 0], emb[order_plot][fail_mask_plot, 1],
            facecolors="none", edgecolors="red", s=45, linewidths=1.1, label="fail")
ax1.set_title("PCA(20) -> t-SNE embedding\n(color=time, red ring=fail)", fontsize=11)
ax1.legend(fontsize=9, loc="upper right")
ax1.set_xticks([]); ax1.set_yticks([])

cax = fig.add_subplot(gs[2])
cb = fig.colorbar(sc, cax=cax)
cb.set_label("time ->", fontsize=9)
cb.set_ticks([])

fig.suptitle("P6 -- Global Separability & Dimensionality", fontsize=13)
plt.savefig(f"{FIG_DIR}/P6_embedding.png", dpi=130)
plt.close()

n_pc_80 = int(np.argmax(np.cumsum(evr) >= 0.8) + 1)

# ===========================================================================
# P7 -- Outlier & scale profile
# ===========================================================================
def robust_z(col):
    med = col.median()
    mad = (col - med).abs().median() * 1.4826
    if mad == 0:
        return pd.Series(0, index=col.index)
    return (col - med).abs() / mad

max_rz = X_imp[sensor_cols].apply(robust_z).max().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(range(len(max_rz)), max_rz.values, color="darkorange")
ax.set_yscale("log")
ax.axhline(10, color="gray", ls="--", lw=1, label="|robust z| = 10")
ax.set_xlabel("Sensor rank (sorted by max |robust z-score|)")
ax.set_ylabel("Max |robust z-score| (log scale)")
ax.set_title("P7 -- Outlier / Scale Contamination Profile", fontsize=13)
n_extreme = int((max_rz > 10).sum())
for i in range(min(5, len(max_rz))):
    ax.annotate(max_rz.index[i], (i, max_rz.values[i]), fontsize=7, rotation=45,
                textcoords="offset points", xytext=(2, 2))
ax.legend(fontsize=9)
ax.text(0.98, 0.95, f"{n_extreme}/{len(max_rz)} sensors have a wafer\nwith |robust z| > 10",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8))
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/P7_outlier_profile.png", dpi=130)
plt.close()

# ===========================================================================
# Save EDA summary stats for the report generator
# ===========================================================================
eda_summary = {
    "n_bh_significant_sensors": n_sig,
    "n_total_sensors": m,
    "n_effective_independent_clusters_r09": int(n_eff),
    "n_pcs_for_80pct_variance": n_pc_80,
    "n_extreme_outlier_sensors_rz10": n_extreme,
    "top6_sensors": top6[["sensor", "cohens_d", "p_value"]].to_dict("records"),
}
with open("reports/eda_summary.json", "w") as f:
    json.dump(eda_summary, f, indent=2, default=str)

print("\n=== EDA summary ===")
print(json.dumps(eda_summary, indent=2, default=str))
print("\nAll figures saved to reports/figures/, tables to reports/tables/")
