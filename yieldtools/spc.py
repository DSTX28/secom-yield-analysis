"""Statistical process control (SPC) building blocks, as used on a fab floor.

- Individuals / moving-range (I-MR) chart limits for one sensor
- Western Electric run rules for detecting out-of-control behaviour
- p-chart limits for a fraction-defective (fail rate) with varying sample size
- Process capability (Cpk)
- Wilson interval, Benjamini-Hochberg FDR control and balanced error rate for yield analysis
"""
import math

import numpy as np

D2_N2 = 1.128      # bias-correction constant d2 for moving ranges of size 2
D4_N2 = 3.267      # upper limit constant D4 for the moving-range chart


def imr_limits(x):
    """Centre line and 3-sigma limits for an individuals chart, sigma estimated from the average moving range.

    Using MR-bar / d2 rather than the sample standard deviation makes the limits robust to slow drifts,
    which is the point: drifts should show up as signals, not inflate the limits.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    mr = np.abs(np.diff(x))
    sigma = mr.mean() / D2_N2
    centre = x.mean()
    return {"centre": centre, "sigma": sigma, "lcl": centre - 3 * sigma, "ucl": centre + 3 * sigma,
            "mr_bar": mr.mean(), "mr_ucl": D4_N2 * mr.mean()}


def western_electric(x, centre, sigma):
    """Return a boolean array flagging points that violate any of the four Western Electric rules.

    1. one point beyond 3 sigma
    2. two of three consecutive points beyond 2 sigma on the same side
    3. four of five consecutive points beyond 1 sigma on the same side
    4. eight consecutive points on the same side of the centre line
    """
    z = (np.asarray(x, dtype=float) - centre) / sigma
    n = z.size
    flag = np.abs(z) > 3
    for side in (1, -1):
        s = side * z
        for i in range(n):
            if i >= 2 and np.sum(s[i - 2:i + 1] > 2) >= 2 and s[i] > 2:
                flag[i] = True
            if i >= 4 and np.sum(s[i - 4:i + 1] > 1) >= 4 and s[i] > 1:
                flag[i] = True
            if i >= 7 and np.all(s[i - 7:i + 1] > 0):
                flag[i] = True
    return flag


def p_chart(defects, sizes):
    """p-chart: per-subgroup fail fraction with 3-sigma limits that widen for small subgroups."""
    d = np.asarray(defects, dtype=float)
    n = np.asarray(sizes, dtype=float)
    p_bar = d.sum() / n.sum()
    half = 3 * np.sqrt(p_bar * (1 - p_bar) / n)
    return {"p": d / n, "p_bar": p_bar, "lcl": np.clip(p_bar - half, 0, None), "ucl": p_bar + half}


def cpk(x, lsl=None, usl=None):
    """Process capability index Cpk = min(USL - mu, mu - LSL) / 3 sigma."""
    x = np.asarray(x, dtype=float)
    mu, s = x.mean(), x.std(ddof=1)
    sides = []
    if usl is not None:
        sides.append((usl - mu) / (3 * s))
    if lsl is not None:
        sides.append((mu - lsl) / (3 * s))
    return min(sides)


def wilson(k, n, z=1.96):
    """Wilson score interval for a binomial proportion; well behaved for small k (rare fails)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (centre - half, centre + half)


def benjamini_hochberg(pvalues):
    """Adjusted p-values (q-values) controlling the false discovery rate across many sensors."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * p.size / np.arange(1, p.size + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out


def balanced_error_rate(y_true, y_pred):
    """Mean of the miss rate on fails and the false-alarm rate on passes (labels: 1 = fail)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fail, ok = y_true == 1, y_true != 1
    return 0.5 * (np.mean(y_pred[fail] != 1) + np.mean(y_pred[ok] == 1))
