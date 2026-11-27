# Yield excursion analysis on real semiconductor fab data

[![tests](https://github.com/DSTX28/secom-yield-analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/DSTX28/secom-yield-analysis/actions/workflows/tests.yml)

**The question a yield engineer gets:** *a production line has 590 in-line sensor and metrology signals per
lot. Which ones are associated with lots that fail final test, and could we catch those lots before test?*

**Data:** [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom), 1,567 lots from a real semiconductor
line (Jul–Oct 2008), 590 anonymised signals, 104 fails (6.6 %).
**→ Full analysis: [`analysis.ipynb`](analysis.ipynb)**

## Findings

### 1. The line wasn't stable: there was a yield ramp
![p-chart](figures/p_chart.png)

A weekly p-chart shows every week before 25 August above the centre line, then a drop in fail rate from
**12.9 % to 4.1 %** (Fisher exact p = 2×10⁻⁹), with a smaller excursion in early October.

### 2. Most of the "best predictors" are just time trends
![confounding](figures/confounding.png)

Screening 446 sensors (Mann-Whitney U, Benjamini-Hochberg FDR 5 %) flags 20. But the strongest are highly
correlated with *time*: they drifted while yield improved. Re-testing with a **stratified rank test that only
compares lots produced in the same week** removes 7 of the top 10. **12 sensors survive** (S059, S477, S205
lead). Those are the leads worth taking to tool owners for a split-lot experiment.

### 3. Standard cross-validation overstates what a model can do
![validation](figures/validation_gap.png)

Most published SECOM results use shuffled k-fold CV, where lots from October help predict July. Under that
scheme **even the timestamp alone gets AUC 0.62**, a sign of leakage. Evaluated **walk-forward** (train on past
weeks, predict the next), as a deployed model would run, sensor models drop from AUC 0.74–0.77 to **0.54–0.58**.

**Recommendation:** a pre-test fail predictor isn't ready to deploy on this data. Run SPC with
Western Electric rules on the time-robust sensors, and investigate what changed around 25 August.

### SPC on the lead sensor
![I-MR chart](figures/imr_chart.png)

The I-chart (limits from the first 200 lots, σ from the moving range) shows S059 shifted level around the yield
change. It dates the process change rather than acting as a fail alarm.

## What's in here

| Path | Contents |
|---|---|
| [`analysis.ipynb`](analysis.ipynb) | The full analysis, executed, with outputs |
| [`yieldtools/spc.py`](yieldtools/spc.py) | SPC toolkit: I-MR limits, Western Electric rules, p-chart, Cpk, Wilson interval, Benjamini-Hochberg, balanced error rate |
| [`tests/`](tests/test_spc.py) | Unit tests for the toolkit (e.g. I-MR σ recovers the true σ; in-control false-alarm rate < 2 %; BH matches R's `p.adjust`) |
| [`build_notebook.py`](build_notebook.py) | Builds and re-executes the notebook from source |
| [`data/`](data/) | SECOM dataset (CC BY 4.0) |

## Methods, in brief
- **Cleaning:** drop signals > 50 % missing or constant (590 → 446); median imputation inside each model's training fold.
- **Screening:** Mann-Whitney U per sensor; Benjamini-Hochberg FDR. Time control: van Elteren stratified rank test by week.
- **SPC:** p-chart with variable subgroup size; I-MR chart with σ = MR̄ / 1.128; Western Electric rules 1–4.
- **Models:** L1-regularised logistic regression and random forest, both class-balanced. Shuffled 10-fold CV vs
  walk-forward weekly validation; ROC AUC and balanced error rate (the dataset's published metric).

## Limitations
Signals are anonymised, so physical interpretation (which tool, which parameter) isn't possible; 104 fails is a
small sample; the label is a single pass/fail with no defect classification or wafer maps.

## Run it
```bash
pip install -r requirements.txt
pytest                      # SPC toolkit tests
python build_notebook.py    # re-executes analysis.ipynb and regenerates figures/
```

## Data credit
M. McCann & A. Johnston, *SECOM* dataset, UCI Machine Learning Repository (2008),
https://doi.org/10.24432/C54305, licensed CC BY 4.0.

---
Daniel Shaheen · Electrical Engineering (Micro & Nano Devices), Texas State University · MIT License (code)
