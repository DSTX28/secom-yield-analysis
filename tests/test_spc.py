import numpy as np
import pytest

from yieldtools import spc


def test_imr_sigma_recovers_true_sigma():
    rng = np.random.default_rng(0)
    x = rng.normal(10, 2, 20000)
    lim = spc.imr_limits(x)
    assert lim["sigma"] == pytest.approx(2, rel=0.03)
    assert lim["ucl"] - lim["centre"] == pytest.approx(6, rel=0.03)


def test_imr_is_robust_to_drift():
    """A slow ramp inflates the standard deviation but barely moves the moving-range sigma."""
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 1000) + np.linspace(0, 10, 1000)
    assert spc.imr_limits(x)["sigma"] < 1.1 < x.std()


def test_western_electric_rules():
    assert spc.western_electric([0, 0, 3.5, 0], 0, 1)[2]                  # rule 1
    assert spc.western_electric([0, 2.5, 0, 2.5], 0, 1)[3]                 # rule 2
    assert spc.western_electric([1.5, 1.5, 0, 1.5, 1.5], 0, 1)[4]          # rule 3
    assert spc.western_electric([0.1] * 8, 0, 1)[7]                        # rule 4
    assert not spc.western_electric([0.5, -0.5] * 10, 0, 1).any()          # in control


def test_in_control_false_alarm_rate_is_small():
    rng = np.random.default_rng(2)
    flags = spc.western_electric(rng.normal(0, 1, 100000), 0, 1)
    assert flags.mean() < 0.02


def test_p_chart_limits_widen_for_small_samples():
    c = spc.p_chart([5, 5], [50, 500])
    assert c["ucl"][0] > c["ucl"][1]
    assert c["p_bar"] == pytest.approx(10 / 550)


def test_cpk():
    x = np.random.default_rng(3).normal(0, 1, 100000)
    assert spc.cpk(x, lsl=-3, usl=3) == pytest.approx(1.0, rel=0.02)
    assert spc.cpk(x, usl=1.5) == pytest.approx(0.5, rel=0.02)


def test_wilson_contains_true_rate():
    lo, hi = spc.wilson(104, 1567)
    assert lo < 104 / 1567 < hi
    assert spc.wilson(0, 50)[0] == pytest.approx(0, abs=1e-12)


def test_benjamini_hochberg_matches_reference():
    # reference values from R: p.adjust(c(0.01, 0.04, 0.03, 0.005), "BH")
    q = spc.benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    assert q == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_balanced_error_rate():
    y = np.array([1, 1, -1, -1, -1, -1])
    assert spc.balanced_error_rate(y, np.array([1, -1, -1, -1, -1, 1])) == pytest.approx(0.5 * (0.5 + 0.25))
