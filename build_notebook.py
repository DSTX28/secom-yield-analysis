"""Build and execute analysis.ipynb from the cells below (keeps the notebook diff-able and reproducible).

    python build_notebook.py
"""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Yield excursion analysis on a real semiconductor production line (UCI SECOM)

**Question a yield engineer would be asked:** *of 590 in-line sensor signals, which ones are associated with lots
failing final test, and could we catch failing lots before test?*

**Data:** 1,567 production lots from a real fab, July–October 2008, 590 anonymised sensor/metrology signals per lot,
pass/fail at in-house line test (104 fails, 6.6 %). Source: McCann & Johnston, UCI Machine Learning Repository
(CC BY 4.0).

**Approach:** SPC first (is the line stable?), then sensor screening with false-discovery control, then
predictive models, evaluated the way they would actually be deployed: trained on the past, tested on the future."""),
code("""import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, norm
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from yieldtools.data import load, screen_features
from yieldtools import spc

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
SAVE = lambda name: plt.savefig(f"figures/{name}.png", dpi=150, bbox_inches="tight")

X_raw, y, ts = load()
cols = screen_features(X_raw)
X = X_raw[cols]
print(f"{len(y)} lots, {y.sum()} fails ({y.mean():.1%}), {ts.min():%d %b} – {ts.max():%d %b %Y}")
print(f"{X_raw.shape[1]} signals -> {len(cols)} after dropping {X_raw.shape[1]-len(cols)} that are >50% missing or constant")"""),

md("""## 1. Is the line in statistical control? A p-chart of weekly fail rate

A p-chart plots the fraction defective per subgroup (here, per week) against 3σ limits computed from the
overall fail rate. Limits widen for weeks with few lots."""),
code("""week = ts.dt.to_period("W")
wk = pd.DataFrame({"fails": y.groupby(week).sum(), "lots": y.groupby(week).size()})
pc = spc.p_chart(wk.fails, wk.lots)
x = np.arange(len(wk))
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.step(x, pc["ucl"], where="mid", color="C3", lw=1, label="UCL (3σ)")
ax.axhline(pc["p_bar"], color="k", lw=1, label=f"centre p̄ = {pc['p_bar']:.1%}")
out = (pc["p"] > pc["ucl"]) | (pc["p"] < pc["lcl"])
ax.plot(x, pc["p"], "o-", color="C0")
ax.plot(x[out], pc["p"][out], "o", ms=11, mfc="none", mec="C3", mew=2, label="out of control")
ax.set_xticks(x, [p.start_time.strftime("%d %b") for p in wk.index], rotation=45)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_ylabel("fail rate"); ax.set_title("Weekly fail-rate p-chart: the line was not stable", loc="left")
ax.legend(fontsize=8); SAVE("p_chart"); plt.show()
print(wk.assign(rate=(wk.fails/wk.lots).round(3), beyond_3sigma=out).to_string())
from scipy.stats import fisher_exact
before = ts < pd.Timestamp("2008-08-25")
tab = [[y[before].sum(), (~y[before].astype(bool)).sum()], [y[~before].sum(), (~y[~before].astype(bool)).sum()]]
print(f"\\nfail rate before 25 Aug: {y[before].mean():.1%} ({y[before].sum()}/{before.sum()} lots)"
      f"   after: {y[~before].mean():.1%} ({y[~before].sum()}/{(~before).sum()})"
      f"   Fisher exact p = {fisher_exact(tab)[1]:.1e}")"""),
md("""**Reading:** only one week breaks the 3σ limit, but the pattern is unmistakable: **all six weeks before
25 August sit above the centre line, and the fail rate then drops by about two-thirds** (13 % → 4 %, Fisher exact
test above), with a smaller excursion in early October. That's a **yield ramp**, not a stable process. It
matters for everything below: any sensor that drifted over the same period will *look* like it predicts
failure."""),

md("""## 2. Screening 446 sensors, with false-discovery control

Each sensor is compared between failing and passing lots with a Mann-Whitney U test (no normality assumption;
many signals are skewed). Testing 446 sensors at p < 0.05 would produce ~22 false positives by chance, so
p-values are adjusted with Benjamini-Hochberg to control the false discovery rate (q-value)."""),
code("""t_num = (ts - ts.min()).dt.total_seconds()
rows = []
for c in cols:
    v, m = X[c], X[c].notna()
    rows.append({"sensor": c,
                 "p": mannwhitneyu(v[m & (y == 1)], v[m & (y == 0)]).pvalue,
                 "AUC": roc_auc_score(y[m], v[m]),
                 "corr_with_time": v.corr(t_num, method="spearman")})
screen = pd.DataFrame(rows).set_index("sensor")
screen["q"] = spc.benjamini_hochberg(screen.p)
print(f"{(screen.q < .05).sum()} sensors significant at FDR 5 %")
screen.sort_values("p").head(10).round(4)"""),
md("""Most of the top sensors are **strongly correlated with time** (|ρ| ≈ 0.4–0.6). Because the fail rate also
moved with time, we can't tell yet whether these sensors relate to failures, or just drifted while yield improved
for some other reason (a recipe change, a tool PM, a new material lot).

### Controlling for time: compare only lots from the same week

A stratified rank test (van Elteren) runs the Mann-Whitney comparison *within* each week and combines the
results. A sensor survives only if fails differ from passes **produced in the same week**. (The sparse
first weeks are pooled so every stratum contains fails and passes.)"""),
code("""stratum = week.astype(str).where(ts >= pd.Timestamp("2008-08-04"), "July")

def stratified_test(col):
    num = var = 0.0; aucs = []; wts = []
    for _, idx in stratum.groupby(stratum).groups.items():
        v, yy = X.loc[idx, col], y[idx]
        m = v.notna(); v, yy = v[m], yy[m]
        n1, n0 = (yy == 1).sum(), (yy == 0).sum()
        if n1 == 0 or n0 == 0: continue
        U = v.rank()[yy == 1].sum() - n1 * (n1 + 1) / 2
        w = 1 / (n1 + n0 + 1)
        num += w * (U - n1 * n0 / 2); var += w * w * n1 * n0 * (n1 + n0 + 1) / 12
        aucs.append(U / (n1 * n0)); wts.append(n1)
    return 2 * norm.sf(abs(num / np.sqrt(var))), np.average(aucs, weights=wts)

screen[["p_within_week", "AUC_within_week"]] = [stratified_test(c) for c in cols]
screen["q_within_week"] = spc.benjamini_hochberg(screen.p_within_week)
naive_top = screen.sort_values("p").head(10).index
robust = screen[screen.q_within_week < .05].sort_values("p_within_week")
print(f"Significant overall: {(screen.q < .05).sum()}   still significant within week: {len(robust)}")
print("Of the naive top 10, survive time control:", [s for s in naive_top if s in robust.index])
robust[["AUC", "AUC_within_week", "corr_with_time", "q", "q_within_week"]].round(3)"""),
code("""fig, ax = plt.subplots(figsize=(7, 5))
sig = screen.q < .05
ax.scatter(screen.corr_with_time, -np.log10(screen.p), s=10, c="lightgray", label="all sensors")
ax.scatter(screen.corr_with_time[sig], -np.log10(screen.p[sig]), s=25, c="C1", label="significant overall (FDR 5 %)")
ax.scatter(screen.corr_with_time[robust.index], -np.log10(screen.p[robust.index]), s=60, facecolors="none",
           edgecolors="C0", linewidths=2, label="still significant within week")
for s in naive_top[:6]:
    ax.annotate(s, (screen.corr_with_time[s], -np.log10(screen.p[s])), fontsize=8, xytext=(4, 2), textcoords="offset points")
ax.set_xlabel("Spearman correlation of sensor with time"); ax.set_ylabel("−log₁₀ p  (fail vs pass)")
ax.set_title("Strong 'signals' that are really time trends", loc="left"); ax.legend(fontsize=8)
SAVE("confounding"); plt.show()"""),

md("""## 3. SPC on the leading sensor: individuals (I-MR) chart

Control limits come from the **first 200 lots** (the reference period), with σ estimated from the average moving
range, as on a fab SPC system. Points violating any Western Electric rule are flagged; failing lots are marked."""),
code("""s = robust.index[0]
v = X[s].values
ref = v[:200]
lim = spc.imr_limits(ref)
flags = spc.western_electric(np.nan_to_num(v, nan=lim["centre"]), lim["centre"], lim["sigma"])
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(ts, v, ".", ms=3, color="C0", alpha=.6, label="lot")
ax.plot(ts[y == 1], v[y == 1], "x", color="C3", ms=6, label="failed final test")
for k, st in [("ucl", "--"), ("lcl", "--"), ("centre", "-")]:
    ax.axhline(lim[k], color="k", ls=st, lw=1)
ax.axvspan(ts.iloc[0], ts.iloc[199], color="C2", alpha=.08, label="reference period")
ax.set_title(f"I-chart for sensor {s} (limits from first 200 lots)", loc="left"); ax.legend(fontsize=8, ncol=4)
SAVE("imr_chart"); plt.show()
fr_flag, fr_ok = y[flags].mean(), y[~flags].mean()
print(f"{flags.mean():.0%} of lots violate a Western Electric rule on {s}")
print(f"fail rate when flagged: {fr_flag:.1%}  vs not flagged: {fr_ok:.1%}")"""),
md("""**Reading:** this sensor did **not** stay where it was during the reference period: most later lots violate
a run rule. Yet flagged lots fail *less* often. The sensor's level shifted when the process changed, and that
same change came with the yield improvement. So the chart documents **when the process changed** (useful for
the investigation) but isn't a failure alarm. Fab SPC limits get re-baselined after an intentional
process change for exactly this reason."""),

md("""## 4. Can we predict failing lots before test? Evaluate it honestly.

Two evaluation schemes for the same models:

* **Shuffled 10-fold cross-validation**, as in the dataset's published baselines. Lots from October help
  predict lots from July: this is impossible in production.
* **Walk-forward validation**: for each week, train only on earlier weeks and predict that week, as a deployed
  model would have to.

A deliberately silly third model predicts failure from the **timestamp alone**, as a leakage detector."""),
code("""def logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(penalty="l1", C=0.05, solver="liblinear", class_weight="balanced"))
def forest():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced_subsample",
                                                random_state=0, n_jobs=-1))
def time_only():
    return LogisticRegression(class_weight="balanced")
T = pd.DataFrame({"t": (t_num - t_num.mean()) / t_num.std(), "t2": ((t_num - t_num.mean()) / t_num.std()) ** 2})

def shuffled_cv(make, data):
    p = cross_val_predict(make(), data, y, cv=StratifiedKFold(10, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return roc_auc_score(y, p), spc.balanced_error_rate(y, (p > .5).astype(int))

def walk_forward(make, data, first_test=pd.Timestamp("2008-08-25")):
    preds = pd.Series(np.nan, index=y.index)
    for wkp in week[ts >= first_test].unique():
        tr, te = (week < wkp).values, (week == wkp).values
        preds[te] = make().fit(data[tr], y[tr]).predict_proba(data[te])[:, 1]
    m = preds.notna()
    return roc_auc_score(y[m], preds[m]), spc.balanced_error_rate(y[m], (preds[m] > .5).astype(int)), m.sum(), y[m].sum()

results = []
for name, make, data in [("L1 logistic regression (446 sensors)", logit, X),
                         ("Random forest (446 sensors)", forest, X),
                         ("Timestamp only (leakage check)", time_only, T)]:
    a1, b1 = shuffled_cv(make, data)
    a2, b2, n, f = walk_forward(make, data)
    results.append({"model": name, "shuffled-CV AUC": a1, "shuffled-CV BER": b1,
                    "walk-forward AUC": a2, "walk-forward BER": b2})
results = pd.DataFrame(results).set_index("model")
print(f"walk-forward test set: {n} lots, {f} fails (25 Aug – 17 Oct)")
results.round(3)"""),
code("""fig, ax = plt.subplots(figsize=(8, 3.6))
yy = np.arange(len(results))
ax.barh(yy + .2, results["shuffled-CV AUC"], .4, label="shuffled 10-fold CV", color="C7")
ax.barh(yy - .2, results["walk-forward AUC"], .4, label="walk-forward (past → future)", color="C0")
ax.axvline(.5, color="k", lw=1, ls=":"); ax.text(.505, len(results) - .45, "chance", fontsize=8)
ax.set_yticks(yy, results.index); ax.set_xlim(.4, .85); ax.set_xlabel("ROC AUC on failing lots")
ax.set_title("Shuffled cross-validation overstates what a deployed model would achieve", loc="left")
ax.legend(fontsize=8, loc="lower right"); ax.invert_yaxis()
SAVE("validation_gap"); plt.show()"""),

md("""## 5. Conclusions for the process engineer

1. **The line was not in control.** Fail rate fell from 12.9 % to 4.1 % around 25 August, with a smaller
   excursion in early October. The first question to the module owners is *what changed in late August*, and
   sensor S059's I-chart dates a level shift to that same period.
2. **Most "top predictors" are time trends.** Ranking 446 sensors by pass/fail difference gives a confident
   top 10, but 7 of those 10 lose significance when only lots from the same week are compared. Those sensors
   drifted *while* yield changed. That's a lead, not a root cause.
3. **12 sensors survive time control** (S059, S477, S205 lead the list). Within the same week they still
   separate fails from passes (AUC ≈ 0.60). These are the signals worth taking to the tool owners for a split-lot
   experiment, the only way to establish cause.
4. **Shuffled cross-validation overstates predictive power.** Under shuffled CV even the timestamp alone
   reaches AUC 0.62, which shows that evaluation leaks information from the future. The sensor models fall from AUC
   0.74–0.77 (shuffled) to 0.54–0.58 (walk-forward). With ~100 fails in 3 months, a pre-test fail predictor is
   **not** ready to deploy. SPC with run rules on the time-robust sensors is the practical next step.

**Limitations:** sensors are anonymised, so physical interpretation isn't possible; 104 fails is a small sample;
the label is a single pass/fail, with no defect type or wafer map.""")
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
nbf.write(nb, "analysis.ipynb")
print("wrote analysis.ipynb")
