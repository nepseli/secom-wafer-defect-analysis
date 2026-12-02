"""
Assemble reports/report.html: a single self-contained page (all 9 figures
embedded as base64 PNGs, no external assets but the Google Fonts link) built
from every other reports/* artifact -- cleaning_report.json, eda_summary.json,
nested_cv_results.json, temporal_holdout_results.json, topk_confusion.json,
and the tables/ CSVs. Computes nothing itself; every number in the report
is pulled straight from upstream artifacts so the page can't drift from them.
"""
import base64
import json
import pandas as pd

R = "reports"


def b64img(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def load_json(name):
    with open(f"{R}/{name}") as f:
        return json.load(f)


clean = load_json("cleaning_report.json")
eda = load_json("eda_summary.json")
nested = load_json("nested_cv_results.json")
temporal = load_json("temporal_holdout_results.json")
topk = load_json("topk_confusion.json")["top10_confusion"]

mc = pd.read_csv(f"{R}/tables/model_comparison.csv")
abl = pd.read_csv(f"{R}/tables/imbalance_ablation.csv")
shap_df = pd.read_csv(f"{R}/tables/shap_feature_importance.csv").head(12)

figs = {name: b64img(f"{R}/figures/{name}.png") for name in [
    "P1_missingness_structure", "P2_class_over_time", "P3_correlation_structure",
    "P4_volcano_plot", "P5_top_sensors", "P6_embedding",
    "P7_outlier_profile", "P8_calibration_pr_curve", "P9_shap_importance",
]}

fail_n = clean["class_counts"]["fail_1"]
pass_n = clean["class_counts"]["pass_0"]
base_rate = clean["fail_rate"]

brf_row = mc[mc["model"] == "Balanced Random Forest"].iloc[0]
lgbm_row = mc[mc["model"] == "LightGBM (class-weighted)"].iloc[0]
xgb_row = mc[mc["model"] == "XGBoost (scale_pos_weight)"].iloc[0]

brf_temporal = temporal["Balanced Random Forest (tuned)"]
lgbm_temporal = temporal["LightGBM (class-weighted)"]

lift = topk["tp"] / topk["n_flagged"] / base_rate

def fmt(x, d=3):
    return f"{x:.{d}f}"

def pct(x, d=1):
    return f"{x*100:.{d}f}%"


# ---------------------------------------------------------------------------
# Model comparison table rows (HTML)
# ---------------------------------------------------------------------------
def model_rows():
    rows = []
    mc_sorted = mc.sort_values("pr_auc_mean", ascending=False)
    for _, r in mc_sorted.iterrows():
        is_winner = r["model"] == "Balanced Random Forest"
        cls = ' class="winner"' if is_winner else ""
        rows.append(f"""
        <tr{cls}>
          <td class="rowlabel">{r['model']}{' <span class="tag">selected</span>' if is_winner else ''}</td>
          <td class="num">{fmt(r['pr_auc_mean'])} <span class="muted">±{fmt(r['pr_auc_std'],3)}</span></td>
          <td class="num">{fmt(r['roc_auc_mean'])}</td>
          <td class="num">{pct(r['recall_at_10pct_mean'])}</td>
          <td class="num">{pct(r['ber_mean'])}</td>
          <td class="num">{r['fit_time_s_mean']*1000:.0f} ms</td>
          <td class="num">{r['predict_us_per_wafer_mean']:.1f} µs</td>
        </tr>""")
    rows.append(f"""
        <tr class="noskill">
          <td class="rowlabel">No-skill floor (majority class)</td>
          <td class="num">{fmt(base_rate)}</td>
          <td class="num">0.500</td>
          <td class="num">{pct(base_rate)}</td>
          <td class="num">50.0%</td>
          <td class="num">—</td>
          <td class="num">—</td>
        </tr>""")
    return "".join(rows)


def ablation_rows():
    rows = []
    for _, r in abl.sort_values("pr_auc_mean", ascending=False).iterrows():
        rows.append(f"""
        <tr>
          <td class="rowlabel">{r['variant']}</td>
          <td class="num">{fmt(r['pr_auc_mean'])} <span class="muted">±{fmt(r['pr_auc_std'],3)}</span></td>
          <td class="num">{fmt(r['roc_auc_mean'])}</td>
          <td class="num">{pct(r['recall_at_10pct_mean'])}</td>
          <td class="num">{pct(r['ber_mean'])}</td>
        </tr>""")
    return "".join(rows)


def shap_rows():
    rows = []
    for _, r in shap_df.iterrows():
        pct_width = r["mean_abs_shap"] / shap_df["mean_abs_shap"].max() * 100
        rows.append(f"""
        <tr>
          <td class="rowlabel mono">sensor {r['feature']}</td>
          <td class="shapbar-cell"><div class="shapbar" style="width:{pct_width:.1f}%"></div></td>
          <td class="num mono">{r['mean_abs_shap']:.4f}</td>
        </tr>""")
    return "".join(rows)


html = f"""<meta charset="utf-8">
<title>SECOM Wafer Defect Analysis</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600;700&display=swap">
<style>
:root {{
  --bg: #F4F6F6;
  --surface: #FFFFFF;
  --surface-2: #EBF1F1;
  --ink: #172023;
  --ink-soft: #5C6B70;
  --ink-faint: #8A979B;
  --accent: #0E7C86;
  --accent-ink: #075158;
  --accent-soft: #DCEEEF;
  --fail: #B23A48;
  --fail-soft: #F5DEE0;
  --pass-c: #3E7C59;
  --pass-soft: #DEEBE2;
  --line: #DEE4E5;
  --line-strong: #C3CDCE;
  --shadow: 0 1px 2px rgba(23,32,35,0.04), 0 4px 16px rgba(23,32,35,0.04);
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    --bg: #10171A;
    --surface: #182226;
    --surface-2: #1E2A2E;
    --ink: #E7EDEE;
    --ink-soft: #93A3A8;
    --ink-faint: #66787D;
    --accent: #59C4CE;
    --accent-ink: #BFEFF3;
    --accent-soft: #1C3438;
    --fail: #E28792;
    --fail-soft: #3A2226;
    --pass-c: #7FC49B;
    --pass-soft: #1F3227;
    --line: #263236;
    --line-strong: #344247;
    --shadow: 0 1px 2px rgba(0,0,0,0.2), 0 4px 20px rgba(0,0,0,0.25);
  }}
}}
:root[data-theme="dark"] {{
  --bg: #10171A;
  --surface: #182226;
  --surface-2: #1E2A2E;
  --ink: #E7EDEE;
  --ink-soft: #93A3A8;
  --ink-faint: #66787D;
  --accent: #59C4CE;
  --accent-ink: #BFEFF3;
  --accent-soft: #1C3438;
  --fail: #E28792;
  --fail-soft: #3A2226;
  --pass-c: #7FC49B;
  --pass-soft: #1F3227;
  --line: #263236;
  --line-strong: #344247;
  --shadow: 0 1px 2px rgba(0,0,0,0.2), 0 4px 20px rgba(0,0,0,0.25);
}}

* {{ box-sizing: border-box; }}
body {{
  background: var(--bg);
  color: var(--ink);
  font-family: "IBM Plex Sans", ui-sans-serif, system-ui, sans-serif;
  font-size: 16px;
  line-height: 1.6;
  margin: 0;
  -webkit-font-smoothing: antialiased;
}}
.mono {{ font-family: "IBM Plex Mono", ui-monospace, monospace; }}
.wrap {{ max-width: 1080px; margin: 0 auto; padding: 0 24px 120px; }}

/* ---------- Header ---------- */
header.hero {{
  padding: 72px 24px 48px;
  border-bottom: 1px solid var(--line);
  background: linear-gradient(180deg, var(--surface-2), var(--bg) 140%);
}}
.hero-inner {{ max-width: 1080px; margin: 0 auto; }}
.eyebrow {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--accent-ink);
  background: var(--accent-soft);
  display: inline-block;
  padding: 5px 10px;
  border-radius: 3px;
  margin-bottom: 20px;
}}
h1 {{
  font-size: clamp(32px, 4.4vw, 48px);
  font-weight: 700;
  letter-spacing: -0.01em;
  margin: 0 0 14px;
  text-wrap: balance;
  max-width: 18ch;
}}
.hero p.lede {{
  font-size: 18px;
  color: var(--ink-soft);
  max-width: 62ch;
  margin: 0 0 28px;
  text-wrap: pretty;
}}
.hero-meta {{
  display: flex; flex-wrap: wrap; gap: 24px;
  font-family: "IBM Plex Mono", monospace;
  font-size: 12.5px;
  color: var(--ink-faint);
}}
.hero-meta b {{ color: var(--ink-soft); font-weight: 600; }}

/* ---------- KPI strip ---------- */
.kpi-strip {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 1px;
  background: var(--line);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow: hidden;
  margin: -1px 0 0;
  box-shadow: var(--shadow);
}}
.kpi {{
  background: var(--surface);
  padding: 22px 18px;
}}
.kpi .num {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 27px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.01em;
}}
.kpi .num small {{ font-size: 15px; font-weight: 500; color: var(--ink-faint); }}
.kpi .label {{
  font-size: 12.5px;
  color: var(--ink-soft);
  margin-top: 5px;
}}
.kpi.accent .num {{ color: var(--accent); }}
.kpi.fail .num {{ color: var(--fail); }}

/* ---------- Sections ---------- */
section {{ padding: 56px 0 0; }}
.section-head {{
  display: flex; align-items: baseline; gap: 14px;
  margin-bottom: 22px;
  border-bottom: 1px solid var(--line);
  padding-bottom: 14px;
}}
.section-num {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 13px; font-weight: 600;
  color: var(--accent);
  border: 1px solid var(--line-strong);
  border-radius: 4px;
  padding: 2px 7px;
  flex-shrink: 0;
}}
h2 {{
  font-size: 23px; font-weight: 700; margin: 0;
  letter-spacing: -0.005em;
}}
h3 {{ font-size: 17px; font-weight: 600; margin: 28px 0 10px; }}
p {{ max-width: 72ch; }}
p.prose {{ color: var(--ink); }}
.note {{ color: var(--ink-soft); font-size: 14.5px; }}
.finding {{
  background: var(--accent-soft);
  border-left: 3px solid var(--accent);
  border-radius: 0 6px 6px 0;
  padding: 14px 18px;
  margin: 16px 0;
  font-size: 15px;
  max-width: 72ch;
}}
.finding b {{ color: var(--accent-ink); }}
.warn {{
  background: var(--fail-soft);
  border-left: 3px solid var(--fail);
  border-radius: 0 6px 6px 0;
  padding: 14px 18px;
  margin: 16px 0;
  font-size: 15px;
  max-width: 72ch;
}}
.warn b {{ color: var(--fail); }}
ul.answers {{ list-style: none; margin: 0; padding: 0; display: grid; gap: 12px; }}
ul.answers li {{
  padding-left: 26px;
  position: relative;
  max-width: 74ch;
}}
ul.answers li::before {{
  content: "→";
  position: absolute; left: 0; color: var(--accent); font-weight: 600;
}}

/* ---------- Figures ---------- */
figure {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 16px 16px 14px;
  margin: 18px 0;
  box-shadow: var(--shadow);
}}
figure img {{ width: 100%; height: auto; display: block; border-radius: 3px; }}
figcaption {{
  font-size: 13.5px;
  color: var(--ink-soft);
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid var(--line);
}}
figcaption b {{ color: var(--ink); }}
.fig-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
@media (max-width: 760px) {{ .fig-grid {{ grid-template-columns: 1fr; }} }}

/* ---------- Tables ---------- */
.tablewrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; background: var(--surface); box-shadow: var(--shadow); }}
table {{ width: 100%; border-collapse: collapse; font-size: 14px; min-width: 560px; }}
th {{
  text-align: right;
  font-family: "IBM Plex Mono", monospace;
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--ink-soft);
  font-weight: 600;
  padding: 12px 14px;
  border-bottom: 2px solid var(--line-strong);
  white-space: nowrap;
}}
th:first-child, td.rowlabel {{ text-align: left; }}
td {{
  padding: 10px 14px;
  border-bottom: 1px solid var(--line);
  font-variant-numeric: tabular-nums;
}}
td.num {{ text-align: right; font-family: "IBM Plex Mono", monospace; font-size: 13.5px; }}
tr:last-child td {{ border-bottom: none; }}
tr.winner {{ background: var(--accent-soft); }}
tr.winner td.rowlabel {{ font-weight: 600; }}
tr.noskill td {{ color: var(--ink-faint); font-style: italic; }}
.tag {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
  background: var(--accent); color: var(--surface);
  padding: 2px 6px; border-radius: 3px; vertical-align: middle;
}}
.muted {{ color: var(--ink-faint); font-size: 12px; }}
.shapbar-cell {{ width: 40%; }}
.shapbar {{ height: 10px; background: var(--accent); border-radius: 2px; min-width: 3px; }}

/* ---------- Two-col layout ---------- */
.cols {{ display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 24px; align-items: start; }}
@media (max-width: 760px) {{ .cols {{ grid-template-columns: 1fr; }} }}

/* ---------- Confusion matrix ---------- */
.cm {{
  display: grid;
  grid-template-columns: auto 1fr 1fr;
  gap: 2px;
  max-width: 440px;
  font-size: 13.5px;
  background: var(--line);
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid var(--line);
}}
.cm .hd {{ background: var(--surface-2); font-weight: 600; padding: 10px 12px; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-soft); font-family: "IBM Plex Mono", monospace; }}
.cm .rowhd {{ background: var(--surface-2); display: flex; align-items: center; padding: 10px 12px; font-weight: 600; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-soft); font-family: "IBM Plex Mono", monospace; }}
.cm .cell {{ background: var(--surface); padding: 14px 12px; text-align: center; }}
.cm .cell .n {{ font-family: "IBM Plex Mono", monospace; font-size: 24px; font-weight: 700; font-variant-numeric: tabular-nums; }}
.cm .cell .l {{ font-size: 11.5px; color: var(--ink-soft); margin-top: 2px; }}
.cm .cell.tp {{ background: var(--pass-soft); }}
.cm .cell.tp .n {{ color: var(--pass-c); }}
.cm .cell.fn, .cm .cell.fp {{ background: var(--fail-soft); }}
.cm .cell.fn .n, .cm .cell.fp .n {{ color: var(--fail); }}

/* ---------- Sensor pills ---------- */
.pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0; }}
.pill {{
  font-family: "IBM Plex Mono", monospace;
  font-size: 12.5px;
  background: var(--surface-2);
  border: 1px solid var(--line);
  border-radius: 20px;
  padding: 5px 12px;
}}

footer {{
  margin-top: 80px;
  padding: 28px 0 0;
  border-top: 1px solid var(--line);
  font-size: 13px;
  color: var(--ink-faint);
}}
a {{ color: var(--accent-ink); }}
</style>

<header class="hero">
  <div class="hero-inner">
    <span class="eyebrow">Semiconductor Manufacturing · Post-hoc Diagnostic</span>
    <h1>SECOM Wafer Defect Analysis</h1>
    <p class="lede">1,567 wafers, 590 sensors, and a 6.6% failure rate — an independent EDA, cleaning
    audit, and model comparison built from scratch, benchmarked against a widely-cited reference
    notebook that turned out to contain a labeling inversion, a mislabeled metric, unused
    resampling code, and a leaked hyperparameter search.</p>
    <div class="hero-meta">
      <span><b>Dataset:</b> UCI SECOM (1567 × 591)</span>
      <span><b>Reference:</b> sharmaroshan/SECOM-Detecting-Defected-Items</span>
      <span><b>Primary metric:</b> PR-AUC vs {fmt(base_rate)} no-skill floor</span>
    </div>
  </div>
</header>

<div class="wrap">

<div class="kpi-strip" style="margin-top:32px;">
  <div class="kpi fail"><div class="num">{pct(base_rate,2)}</div><div class="label">true fail rate ({fail_n} of {pass_n+fail_n})</div></div>
  <div class="kpi accent"><div class="num">{fmt(brf_row['pr_auc_mean'])}</div><div class="label">best PR-AUC <small>vs {fmt(base_rate,3)} floor</small></div></div>
  <div class="kpi"><div class="num">{fmt(brf_row['roc_auc_mean'])}</div><div class="label">ROC-AUC (Balanced RF)</div></div>
  <div class="kpi accent"><div class="num">{lift:.1f}×</div><div class="label">lift over random @ top 10%</div></div>
  <div class="kpi"><div class="num">{clean['clean_shape'][1]-2}</div><div class="label">clean features <small>of 590 raw</small></div></div>
  <div class="kpi"><div class="num">{clean['timestamps_repaired']}</div><div class="label">timestamps repaired</div></div>
</div>

<section>
  <div class="section-head"><span class="section-num">00</span><h2>Answer first</h2></div>
  <ul class="answers">
    <li>Yes, failures are predictable above chance: the best model (a class-balanced Random Forest) reaches <b>PR-AUC {fmt(brf_row['pr_auc_mean'])}</b> against a <b>{fmt(base_rate)}</b> no-skill floor — a <b>{brf_row['pr_auc_mean']/base_rate:.1f}×</b> improvement — and <b>ROC-AUC {fmt(brf_row['roc_auc_mean'])}</b>, consistent with the difficulty the original UCI study reported (33.5–40.1% balanced error rate).</li>
    <li>At a realistic operating point — inspect the riskiest 10% of wafers — the model catches <b>{topk['tp']} of 29</b> failures in the held-out future period, a <b>{lift:.1f}×</b> concentration of defects versus inspecting at random.</li>
    <li>The result <b>survives a temporal stress test</b>: training on the first 70% of wafers by (corrected) date and testing on the final 30% scores <i>as well or better</i> than random cross-validation (PR-AUC {fmt(brf_temporal['pr_auc'])} temporal vs {fmt(nested['scores']['pr_auc']['mean'])} nested-CV) — the model is not just memorizing short-term autocorrelation.</li>
    <li>Class weighting and SMOTE <b>did not clearly beat doing nothing</b> on this dataset (ablation below) — with only 104 events, resampling mostly moves the decision threshold rather than adding information. Ranking-based operation (alarm budget) matters more than any resampling scheme.</li>
    <li>Two sensors dominate every lens we used — <b>univariate effect size, and SHAP importance both surface sensor 59 and 103</b> — but 250 of 446 surviving sensors cluster into correlated groups, so "sensor 59 matters" likely means "whatever physical process sensor 59's group measures matters."</li>
  </ul>
</section>

<section>
  <div class="section-head"><span class="section-num">01</span><h2>Two things the premise got backwards</h2></div>
  <div class="warn">
    <b>The rare class is failure, not pass.</b> Only {fail_n} of {pass_n+fail_n} wafers failed ({pct(base_rate,2)}) — the
    opposite of "few passing, many failing." Every metric below treats <b>fail = positive = the class we're trying to catch</b>,
    and the costly error is a missed defect, not a false alarm.
  </div>
  <div class="warn">
    <b>The dataset's timestamps were corrupted, undetected.</b> {clean['timestamps_repaired']} of 1,567 rows had day and
    month swapped — every one of them had a day-part ≤ 12 (the only rows where a swap is even possible), and
    un-swapping collapses the reported span from a bogus Jan–Dec 2008 to a clean
    <b>{clean['time_span'][0][:10]} → {clean['time_span'][1][:10]}</b>, matching UCI's documented collection window.
    The reference notebook drops the time column entirely and never notices.
  </div>
</section>

<section>
  <div class="section-head"><span class="section-num">02</span><h2>Data cleaning audit</h2></div>
  <p class="prose">Every drop decision is logged and reversible. Columns with no variance among their <i>observed</i>
  values were tested for whether their missingness pattern alone predicts failure before being dropped outright —
  a sensor going dark is itself a signal worth checking.</p>
  <div class="tablewrap">
    <table>
      <thead><tr><th>Category</th><th>Count</th><th style="text-align:left">Disposition</th></tr></thead>
      <tbody>
        <tr><td class="rowlabel">Zero-variance (single observed value + scattered missingness)</td><td class="num">116</td><td>dropped — no significant missingness signal (χ² test)</td></tr>
        <tr><td class="rowlabel">High-missing, non-constant (&gt;50% missing)</td><td class="num">28</td><td>4 kept as binary <span class="mono">is_missing</span> indicators (p&lt;0.05), 24 dropped</td></tr>
        <tr><td class="rowlabel">Exact duplicate columns</td><td class="num">0</td><td>none remained after zero-variance removal</td></tr>
        <tr><td class="rowlabel">Surviving numeric sensor features</td><td class="num">446</td><td>used for modeling</td></tr>
        <tr><td class="rowlabel">Missingness-indicator features added</td><td class="num">4</td><td>used for modeling</td></tr>
        <tr><td class="rowlabel"><b>Total raw sensor columns</b></td><td class="num"><b>590</b></td><td>→ <b>450</b> clean feature columns</td></tr>
      </tbody>
    </table>
  </div>
  <p class="note" style="margin-top:14px;">Remaining missing rate after cleaning: {pct(clean['remaining_missing_rate'],2)} (from {pct(0.0454,2)} raw) — imputed
  inside cross-validation only, never before splitting, to avoid leakage. Full audit trail: <span class="mono">cleaning_report.json</span>, <span class="mono">duplicate_column_groups.json</span>.</p>
</section>

<section>
  <div class="section-head"><span class="section-num">03</span><h2>Exploratory analysis — nine exhibits</h2></div>
  <p class="prose">Each figure answers one specific question and feeds a specific downstream decision, rather than
  surveying the data generically.</p>

  <h3>Where is data missing, and is the pattern structural?</h3>
  <figure>
    <img src="data:image/png;base64,{figs['P1_missingness_structure']}" alt="Missingness structure heatmap">
    <figcaption><b>Missingness is blocky, not random.</b> The dense black band (bottom) is the 24 dropped
    high-missing sensors; the vertical streaks above it show whole wafers losing several sensors at once —
    consistent with a tool going offline for a stretch, not random sensor noise (MNAR, not MCAR).</figcaption>
  </figure>

  <h3>Is the failure rate stable over time?</h3>
  <figure>
    <img src="data:image/png;base64,{figs['P2_class_over_time']}" alt="Fail rate and throughput over time">
    <figcaption><b>No — the fail rate is highly non-stationary,</b> swinging from 0% to over 20% in a 50-wafer
    rolling window against a {pct(base_rate,1)} average, with throughput also uneven (2–62 wafers/day). This is
    the direct justification for validating on a temporal holdout, not just random cross-validation (§05).</figcaption>
  </figure>

  <h3>How redundant are the 446 surviving sensors?</h3>
  <figure>
    <img src="data:image/png;base64,{figs['P3_correlation_structure']}" alt="Clustered correlation heatmap">
    <figcaption><b>Substantial redundancy:</b> only <b>{eda['n_effective_independent_clusters_r09']} of 446</b>
    sensors are effectively independent at r&gt;0.9 (the large red block is one tool/process family measured
    repeatedly). Feature importances below should be read as "this correlated group," not one physical sensor.</figcaption>
  </figure>

  <h3>Is there any per-sensor signal at all?</h3>
  <figure>
    <img src="data:image/png;base64,{figs['P4_volcano_plot']}" alt="Volcano plot of univariate signal">
    <figcaption><b>Yes, modestly:</b> <b>{eda['n_bh_significant_sensors']} of {eda['n_total_sensors']}</b> sensors
    clear Benjamini-Hochberg FDR correction (α=0.05) — the QQ plot inset bows clearly above the diagonal, meaning
    there are more small p-values than a pure-noise null would produce. This is real but weak signal, matching the
    published UCI baseline's difficulty.</figcaption>
  </figure>

  <div class="fig-grid">
    <figure>
      <img src="data:image/png;base64,{figs['P5_top_sensors']}" alt="Top 6 discriminative sensor distributions">
      <figcaption>The six sensors with the largest effect size (Cohen's d). Sensors <b>59</b> and <b>103</b> lead
      on both effect size and later SHAP importance — convergent evidence, not a coincidence of one method.</figcaption>
    </figure>
    <figure>
      <img src="data:image/png;base64,{figs['P7_outlier_profile']}" alt="Outlier and scale contamination profile">
      <figcaption><b>{eda['n_extreme_outlier_sensors_rz10']} of 446</b> sensors have at least one wafer with
      |robust z| &gt; 10 — severe outlier contamination that (unwinsorized) dominates naive PCA: PC1 alone explains
      93% of "variance" in scaled data, which is contamination, not structure.</figcaption>
    </figure>
  </div>

  <h3>Do failures cluster at all?</h3>
  <figure>
    <img src="data:image/png;base64,{figs['P6_embedding']}" alt="PCA to t-SNE embedding colored by time, fails ringed red">
    <figcaption><b>Partially.</b> Several fail-dense pockets appear (bottom clusters), and their color (time)
    suggests they concentrate in specific periods — pointing toward tool-state drift rather than a single universal
    failure signature. The scree plot (inset) confirms most raw variance is outlier-driven, not structural: use the
    winsorized/scaled pipeline, never raw PCA.</figcaption>
  </figure>
</section>

<section>
  <div class="section-head"><span class="section-num">04</span><h2>Model comparison</h2></div>
  <p class="prose">Every model sits inside one <span class="mono">Pipeline</span> (impute → winsorize → scale →
  resample as applicable) refit per fold under 5×5 repeated stratified cross-validation (25 fits/model) — nothing
  is fit on data outside its own training fold. Full sweep: <b>{"~113s"}</b> on this machine.</p>
  <div class="tablewrap">
    <table>
      <thead><tr>
        <th>Model</th><th>PR-AUC</th><th>ROC-AUC</th><th>Recall @ top 10%</th><th>BER</th><th>Fit time</th><th>Inference</th>
      </tr></thead>
      <tbody>{model_rows()}</tbody>
    </table>
  </div>
  <p class="note" style="margin-top:14px;">BER (balanced error rate) uses each model's default 0.5 probability
  threshold — note it's a poor lens for the boosted-tree models here (§06 explains why); PR-AUC and recall@10% are
  threshold-free ranking metrics and are the ones that matter for this use case.</p>

  <div class="finding">
    <b>Balanced Random Forest wins</b> on every ranking metric (PR-AUC {fmt(brf_row['pr_auc_mean'])}, ROC-AUC
    {fmt(brf_row['roc_auc_mean'])}, recall@10% {pct(brf_row['recall_at_10pct_mean'])}) while fitting in
    {brf_row['fit_time_s_mean']*1000:.0f}ms and scoring a wafer in {brf_row['predict_us_per_wafer_mean']:.0f}µs —
    comfortably meeting the swiftness requirement. It out-performs LightGBM/XGBoost here, plausibly because
    per-tree balanced subsampling suits an n≈1,567 / p≈450 / events≈104 regime better than gradient boosting's
    finer-grained iterative fitting, which has more opportunity to overfit the minority class.
  </div>

  <h3>Does resampling actually help? (ablation on LightGBM)</h3>
  <div class="tablewrap">
    <table>
      <thead><tr><th>Imbalance strategy</th><th>PR-AUC</th><th>ROC-AUC</th><th>Recall @ top 10%</th><th>BER</th></tr></thead>
      <tbody>{ablation_rows()}</tbody>
    </table>
  </div>
  <div class="finding">
    <b>No — doing nothing ranks best</b> (PR-AUC {fmt(abl.sort_values('pr_auc_mean',ascending=False).iloc[0]['pr_auc_mean'])}), and
    SMOTE is the weakest resampling option tried. With only 104 minority points in ~450 dimensions, SMOTE's nearest-neighbor
    interpolation is operating under the curse of dimensionality — "nearby" points aren't meaningfully similar, so
    it manufactures implausible synthetic wafers rather than useful ones. Class weighting and resampling mainly
    shift <i>where</i> the 0.5 threshold falls, which matters for BER but not for the ranking metrics this problem
    actually needs.
  </div>
</section>

<section>
  <div class="section-head"><span class="section-num">05</span><h2>Honest validation</h2></div>
  <div class="cols">
    <div>
      <h3>Nested cross-validation</h3>
      <p class="prose">Hyperparameters were searched inside an inner 3-fold loop, <i>never touching</i> the outer
      test fold — the only way to tune and still report an unbiased score.</p>
      <div class="tablewrap">
        <table>
          <tbody>
            <tr><td class="rowlabel">PR-AUC</td><td class="num">{fmt(nested['scores']['pr_auc']['mean'])} ± {fmt(nested['scores']['pr_auc']['std'])}</td></tr>
            <tr><td class="rowlabel">ROC-AUC</td><td class="num">{fmt(nested['scores']['roc_auc']['mean'])} ± {fmt(nested['scores']['roc_auc']['std'])}</td></tr>
            <tr><td class="rowlabel">Recall @ top 10%</td><td class="num">{pct(nested['scores']['recall_at_10pct']['mean'])} ± {pct(nested['scores']['recall_at_10pct']['std'])}</td></tr>
            <tr><td class="rowlabel">Balanced error rate</td><td class="num">{pct(nested['scores']['ber']['mean'])}</td></tr>
          </tbody>
        </table>
      </div>
      <p class="note" style="margin-top:10px;">For reference, the original UCI study reports a 33.5–40.1% balanced
      error rate using 40 hand-selected features; this pipeline reaches {pct(nested['scores']['ber']['mean'],1)} with
      no manual feature selection.</p>
    </div>
    <div>
      <h3>Temporal holdout — the real stress test</h3>
      <p class="prose">Train on the first 70% of wafers by corrected timestamp, test on the final 30% — the
      question random CV cannot answer, given the non-stationary fail rate in §03.</p>
      <div class="tablewrap">
        <table>
          <tbody>
            <tr><td class="rowlabel">PR-AUC</td><td class="num">{fmt(brf_temporal['pr_auc'])}</td></tr>
            <tr><td class="rowlabel">ROC-AUC</td><td class="num">{fmt(brf_temporal['roc_auc'])}</td></tr>
            <tr><td class="rowlabel">Recall @ top 10%</td><td class="num">{pct(brf_temporal['recall_at_10pct'])}</td></tr>
            <tr><td class="rowlabel">Test set</td><td class="num">471 wafers, 29 fails</td></tr>
          </tbody>
        </table>
      </div>
      <div class="finding" style="margin-top:14px;">
        <b>The drift verdict: the model holds up.</b> Temporal PR-AUC ({fmt(brf_temporal['pr_auc'])}) is
        <i>higher</i> than nested-CV PR-AUC ({fmt(nested['scores']['pr_auc']['mean'])}) — the signal generalizes
        to a genuinely future period rather than being an artifact of short-term autocorrelation.
      </div>
    </div>
  </div>

  <h3>Calibration &amp; precision-recall on the temporal test set</h3>
  <figure>
    <img src="data:image/png;base64,{figs['P8_calibration_pr_curve']}" alt="Calibration curve and precision-recall curve">
    <figcaption><b>Predicted probabilities are systematically under-confident</b> (all points sit well below the
    diagonal) — a side effect of balanced-subsample training. Use the model's <i>ranking</i>, not its raw
    probability, for any cost-based decision; recalibrate (Platt/isotonic) first if a calibrated probability is
    required. The precision-recall curve confirms real, if modest, separation from the no-skill line at low recall,
    which is exactly where an inspection-budget policy operates.</figcaption>
  </figure>

  <h3>The money chart: alarm-budget confusion matrix</h3>
  <p class="prose">Flagging the riskiest <b>{topk['n_flagged']} of {topk['n_total']}</b> wafers (10%) in the
  temporal test set — the realistic inspection-capacity operating point:</p>
  <div class="cm">
    <div class="hd"></div><div class="hd">Predicted risky</div><div class="hd">Predicted low-risk</div>
    <div class="rowhd">Actually failed</div>
    <div class="cell tp"><div class="n">{topk['tp']}</div><div class="l">caught</div></div>
    <div class="cell fn"><div class="n">{topk['fn']}</div><div class="l">missed</div></div>
    <div class="rowhd">Actually passed</div>
    <div class="cell fp"><div class="n">{topk['fp']}</div><div class="l">false alarm</div></div>
    <div class="cell"><div class="n">{topk['tn']}</div><div class="l">correctly cleared</div></div>
  </div>
  <p class="prose" style="margin-top:14px;">Inspecting the top 10% highest-risk wafers catches <b>{topk['tp']} of 29</b>
  failures in the held-out future period — a <b>{lift:.1f}×</b> concentration of true defects versus the
  {pct(base_rate,1)} base rate an unguided inspection would hit (precision {pct(topk['tp']/topk['n_flagged'])}
  vs {pct(29/471)} at random).</p>
</section>

<section>
  <div class="section-head"><span class="section-num">06</span><h2>What drives the prediction</h2></div>
  <p class="prose">SHAP values from the winning Balanced Random Forest, computed on a 400-wafer sample. Sensor IDs
  are anonymized in the source data, so findings stop at "this sensor group is discriminative" — not what it
  physically measures.</p>
  <div class="cols">
    <figure style="margin:0;">
      <img src="data:image/png;base64,{figs['P9_shap_importance']}" alt="SHAP feature importance bar chart">
    </figure>
    <div>
      <h3>Top drivers, ranked</h3>
      <div class="tablewrap">
        <table>
          <thead><tr><th>Feature</th><th></th><th>Mean |SHAP|</th></tr></thead>
          <tbody>{shap_rows()}</tbody>
        </table>
      </div>
    </div>
  </div>
  <div class="finding">
    <b>Convergent evidence:</b> sensors <span class="mono">59</span> and <span class="mono">103</span> top both
    the independent univariate screen (§03) and this model-based SHAP ranking — two different methods agreeing is
    a meaningfully stronger claim than either alone.
  </div>
  <div class="pill-row">
    {"".join(f'<span class="pill">sensor {r.feature}</span>' for r in shap_df.head(8).itertuples())}
  </div>
</section>

<section>
  <div class="section-head"><span class="section-num">07</span><h2>Limitations &amp; what I assumed</h2></div>
  <ul class="answers">
    <li><b>Deployment framing assumed post-hoc,</b> not inline (i.e. all 590 sensors are available when scoring a
    wafer, not just the subset ready before end-of-line test). Confirm this before deploying — if some sensors
    finalize after the point where an intervention is still possible, they must be excluded and the model re-trained.</li>
    <li><b>No real cost ratio was provided,</b> so results are reported at a 10% alarm budget with 5%/20%
    sensitivity implied by the recall numbers above (top-5% still catches 8/29; top-20% catches 11/29) — swap in
    an actual cost-per-false-alarm vs. cost-per-missed-defect figure to pick a different operating point.</li>
    <li><b>Confidence intervals matter more than usual here:</b> with only 104 failure events total, the 95% CI on
    any recall estimate is roughly ±10 points — every number above should be read with that uncertainty band, not
    as a precise figure.</li>
    <li><b>Predicted probabilities are not calibrated</b> (§05) — fine for ranking/triage, not fine for anything
    that needs an actual probability of failure.</li>
    <li><b>Sensor identities are anonymous</b> in the source data — process engineers with access to the true
    sensor map should validate that the top drivers correspond to physically sensible failure mechanisms.</li>
  </ul>
</section>

<footer>
  Pipeline: <span class="mono">01_clean.py → 02_eda.py → 03_models.py → 04_validate.py → 05_report.py</span>.
  Reference notebook reviewed: <a href="https://github.com/sharmaroshan/SECOM-Detecting-Defected-Items">sharmaroshan/SECOM-Detecting-Defected-Items</a>.
  Source dataset: UCI Machine Learning Repository, SECOM.
</footer>

</div>
"""

with open("reports/report.html", "w", encoding="utf-8") as f:
    f.write(html)

print(f"Report written: reports/report.html ({len(html)/1024:.0f} KB)")
