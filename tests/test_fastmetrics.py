import numpy as np

from p4 import fastmetrics as F
from p4 import metrics as M


def _data(seed=0, n=800, S=4):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.25).astype(int)
    P = np.stack([np.clip(1 / (1 + np.exp(-(1.5 * y - 1 + rng.normal(0, 1.2, n)))), 0, 1) for _ in range(S)])
    P[0, :20] = 0.5                                  # ties
    return y, P


def test_fast_metrics_match_reference():
    y, P = _data()
    thr = np.array([0.3, 0.4, 0.5, 0.6])
    auc = F.auroc(y, P)
    se, sp = F.sens_spec(y, P, thr)
    br, ec = F.brier(y, P), F.ece(y, P)
    a, b = F.slope_intercept(y, P)
    for s in range(P.shape[0]):
        assert abs(auc[s] - M.auroc(y, P[s])) < 1e-12
        rs, rp = M.sens_spec(y, P[s], thr[s])
        assert abs(se[s] - rs) < 1e-12 and abs(sp[s] - rp) < 1e-12
        assert abs(br[s] - M.brier(y, P[s])) < 1e-12
        assert abs(ec[s] - M.ece(y, P[s])) < 1e-12
        ra, rb = M.calibration_slope_intercept(y, P[s])
        # sklearn's lbfgs stops at tol 1e-4; Newton reaches the exact maximum-likelihood fit,
        # so require agreement to 1e-3 and a likelihood at least as high
        assert abs(a[s] - ra) < 1e-3 and abs(b[s] - rb) < 1e-3
        x = np.log(np.clip(P[s], 1e-6, 1 - 1e-6) / (1 - np.clip(P[s], 1e-6, 1 - 1e-6)))

        def ll(sl, ic):
            mu = 1 / (1 + np.exp(-(ic + sl * x)))
            return np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu))
        assert ll(a[s], b[s]) >= ll(ra, rb) - 1e-9


def test_degenerate_groups_give_nan():
    y = np.zeros(10, int)
    P = np.random.default_rng(0).random((2, 10))
    assert np.isnan(F.auroc(y, P)).all()
    assert np.isnan(F.slope_intercept(y, P)[0]).all()


def test_resampler_matches_reference_cluster_index():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from analyse import Resampler
    rng = np.random.default_rng(0)
    clusters = rng.integers(0, 60, 200).astype(str)
    a = Resampler(clusters).sample(np.random.default_rng(7))
    b = M._ClusterIndex(clusters).sample(np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_slope_fit_converges_on_overconfident_scores():
    """Plain Newton diverged here (found in the 18 Nov analysis run); damped Newton
    must agree with sklearn and never return absurd values."""
    rng = np.random.default_rng(3)
    n = 5000
    y = (rng.random(n) < 0.13).astype(int)
    z = 6 * (2 * rng.random((5, n)) - 1) + 1.5 * y      # many scores near 0 or 1
    P = 1 / (1 + np.exp(-z))
    P[:, :300] = 1.0                                     # exact 1s (clipped to 1 - 1e-6)
    a, b = F.slope_intercept(y, P)
    assert np.all(np.isfinite(a)) and np.all(np.abs(a) < 10)
    for s in range(5):
        ra, rb = M.calibration_slope_intercept(y, P[s])
        assert abs(a[s] - ra) < 1e-3 and abs(b[s] - rb) < 1e-3
