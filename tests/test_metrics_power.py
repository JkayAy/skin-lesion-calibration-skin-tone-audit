"""Metrics and the section 9 simulation, on synthetic data only (no study data)."""

import numpy as np
import pytest

from p4 import metrics as M
from p4 import power as P
from p4 import power as P_


def test_ece_and_brier_perfect_and_bad():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=20000)
    y = (rng.uniform(size=20000) < p).astype(int)   # calibrated by construction
    assert M.ece(y, p) < 0.02
    assert M.ece(y, np.full_like(p, 0.9)) > 0.3
    assert M.brier(y, y) == 0.0


def test_calibration_slope_recovers_temperature():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 40000)
    y = (rng.uniform(size=z.size) < 1 / (1 + np.exp(-z))).astype(int)
    slope, icpt = M.calibration_slope_intercept(y, 1 / (1 + np.exp(-z)))
    assert abs(slope - 1) < 0.05 and abs(icpt) < 0.05
    slope2, _ = M.calibration_slope_intercept(y, 1 / (1 + np.exp(-2 * z)))   # overconfident
    assert abs(slope2 - 0.5) < 0.05


def test_threshold_at_sensitivity():
    y = np.r_[np.ones(100), np.zeros(100)]
    p = np.r_[np.linspace(0.01, 1, 100), np.linspace(0, 0.5, 100)]
    thr = M.threshold_at_sensitivity(y, p, 0.90)
    assert M.sens_spec(y, p, thr)[0] >= 0.90
    assert M.sens_spec(y, p, thr + 1e-9)[0] < 0.90


def _synthetic(n_per=1500, prev=0.15, seed=2):
    rng = np.random.default_rng(seed)
    groups = np.array(["I-II"] * n_per + ["V-VI"] * n_per, dtype=object)
    y = (rng.uniform(size=2 * n_per) < prev).astype(int)
    p = np.clip(np.where(y == 1, rng.beta(5, 2, y.size), rng.beta(2, 5, y.size)), 1e-4, 1 - 1e-4)
    clusters = np.arange(y.size)
    clusters[1::50] = clusters[0::50][: len(clusters[1::50])]   # a few 2-image clusters
    return y, p, groups, clusters


def test_bootstrap_difference_null_and_seeds():
    y, p, g, c = _synthetic()
    thr = 0.5
    est, lo, hi, reps = M.bootstrap_group_difference(y, p, g, c, thr, M.sensitivity_metric, n_boot=300)
    assert lo < est < hi and len(reps) == 300
    est2, *_ = M.bootstrap_group_difference(y, p, g, c, thr, M.sensitivity_metric, n_boot=50,
                                            p_seeds=np.vstack([p, p]))
    assert abs(est2 - est) < 1e-12           # averaging identical seeds changes nothing


def test_inject_gap_exact():
    y, p, g, c = _synthetic()
    thr = 0.5
    base = M.sens_spec(y[g == "V-VI"], p[g == "V-VI"], thr)[0]
    pp = P.inject_gap(y, p, g, thr, 10, np.random.default_rng(0))
    new = M.sens_spec(y[g == "V-VI"], pp[g == "V-VI"], thr)[0]
    npos = int(y[g == "V-VI"].sum())
    assert abs((base - new) - round(0.10 * npos) / npos) < 1e-12
    assert np.array_equal(pp[g == "I-II"], p[g == "I-II"])   # I-II untouched


def test_frozen_design_fails_null_check():
    """Documents why deviation 1 is needed: the frozen section 9 design reuses one
    fixed sample, so at d=0 its 'false-positive rate' is degenerate (here far
    above 5%) and cannot check interval calibration."""
    y, p, g, c = _synthetic(n_per=1400, prev=0.14)
    curve = P.power_curve(y, p, g, c, 0.5, gaps=(0,), n_rep=40, n_boot=200, seed=3)
    assert curve[0] > 0.2


@pytest.mark.slow
def test_power_dry_run_resampled_recovers_gaps():
    """Dry run on a synthetic set sized like Fitzpatrick17k V-VI (about 200
    positives): false-positive rate near 5% at d=0, and power rising with d."""
    y, p, g, c = _synthetic(n_per=1400, prev=0.14)
    curve = P.power_curve_resampled(y, p, g, c, 0.5, gaps=(0, 10, 20), n_rep=200, n_boot=300, seed=3)
    assert curve[0] <= 0.10
    assert curve[10] > curve[0] and curve[20] >= 0.80
    print(curve)


def test_bootstrap_per_seed_thresholds_match_single_seed():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    g = np.where(rng.random(n) < 0.5, "I-II", "V-VI").astype(object)
    c = np.arange(n)
    p1 = np.clip(y * 0.4 + rng.random(n) * 0.6, 0, 1)
    est_a, *_ = M.bootstrap_group_difference(y, p1, g, c, 0.5, M.sensitivity_metric, n_boot=50, seed=1)
    est_b, *_ = M.bootstrap_group_difference(y, None, g, c, [0.5, 0.5], M.sensitivity_metric, n_boot=50, seed=1,
                                             p_seeds=np.stack([p1, p1]))
    assert abs(est_a - est_b) < 1e-12
    # a seed with a different threshold changes the average
    est_c, *_ = M.bootstrap_group_difference(y, None, g, c, [0.5, 0.9], M.sensitivity_metric, n_boot=50, seed=1,
                                             p_seeds=np.stack([p1, p1]))
    assert not np.isclose(est_a, est_c)


def test_power_seeds_chunking_is_deterministic_and_null_is_calibrated():
    rng = np.random.default_rng(5)
    n = 900
    y = (rng.random(n) < 0.3).astype(int)
    g = np.where(rng.random(n) < 0.7, "I-II", "V-VI").astype(object)
    c = np.arange(n)
    P = np.stack([np.clip(0.55 * y + 0.5 * rng.random(n), 0, 1) for _ in range(3)])
    thrs = [0.5, 0.52, 0.48]
    whole = P_.power_curve_seeds(y, P, g, c, thrs, gaps=(0,), n_rep=6, n_boot=100, seed=2)
    a = P_.power_curve_seeds(y, P, g, c, thrs, gaps=(0,), n_boot=100, seed=2, reps=range(0, 3))
    b = P_.power_curve_seeds(y, P, g, c, thrs, gaps=(0,), n_boot=100, seed=2, reps=range(3, 6))
    assert whole[0] == (a[0][0] + b[0][0], 6, 6)
    null = P_.power_curve_seeds(y, P, g, c, thrs, gaps=(0, 15), n_rep=120, n_boot=200, seed=4)
    assert null[0][0] / 120 < 0.15 and null[15][0] / 120 > null[0][0] / 120


def test_fast_sensitivity_bootstrap_matches_reference_exactly():
    rng = np.random.default_rng(11)
    n = 600
    y = (rng.random(n) < 0.35).astype(int)
    g = np.where(rng.random(n) < 0.6, "I-II", "V-VI").astype(object)
    c = rng.integers(0, 450, n)          # clusters with several members
    P = np.stack([np.clip(0.5 * y + 0.6 * rng.random(n), 0, 1) for _ in range(4)])
    thr = [0.45, 0.5, 0.55, 0.6]
    ref = M.bootstrap_group_difference(y, None, g, c, thr, M.sensitivity_metric, n_boot=200, seed=9, p_seeds=P)
    fast = M.bootstrap_sensitivity_difference_fast(y, P, g, c, thr, n_boot=200, seed=9)
    assert abs(ref[0] - fast[0]) < 1e-12
    assert np.allclose(ref[3], fast[3], atol=1e-12)


def test_power_seeds_counts_infeasible_replicates():
    """Deviation 5: a gap larger than the V-VI sensitivity cannot be injected; such
    replicates are counted as infeasible instead of raising."""
    rng = np.random.default_rng(1)
    n = 400
    y = (rng.random(n) < 0.3).astype(int)
    g = np.where(rng.random(n) < 0.5, "I-II", "V-VI").astype(object)
    c = np.arange(n)
    P = np.stack([np.where(y == 1, rng.random(n) * 0.6, rng.random(n) * 0.4)])   # sensitivity ~1/6 at 0.5
    out = P_.power_curve_seeds(y, P, g, c, [0.5], gaps=(0, 20), n_rep=10, n_boot=50, seed=0)
    assert out[0][1:] == (10, 10)
    assert out[20][2] == 10 and out[20][1] < 10
