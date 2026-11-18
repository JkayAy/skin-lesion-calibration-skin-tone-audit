"""Vectorised versions of the section 7 metrics, computed for all seeds at once.

Each function takes y (n,) and P (S, n) and returns one value per seed (S,).
They reproduce p4.metrics (checked by tests) and exist only for speed, because
the main analysis evaluates them on 2,000 bootstrap resamples.
"""

import numpy as np
from scipy.stats import rankdata

from .metrics import ECE_BINS

EPS = 1e-6


def auroc(y, P):
    y = np.asarray(y).astype(bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return np.full(P.shape[0], np.nan)
    r = rankdata(P, axis=1)                       # average ranks for ties
    return (r[:, y].sum(1) - npos * (npos + 1) / 2) / (npos * nneg)


def sens_spec(y, P, thr):
    y = np.asarray(y).astype(bool)
    pred = P >= np.asarray(thr, float)[:, None]
    sens = pred[:, y].mean(1) if y.any() else np.full(P.shape[0], np.nan)
    spec = (~pred[:, ~y]).mean(1) if (~y).any() else np.full(P.shape[0], np.nan)
    return sens, spec


def brier(y, P):
    return ((P - np.asarray(y, float)[None, :]) ** 2).mean(1)


def ece(y, P, n_bins=ECE_BINS):
    y = np.asarray(y, float)
    n = P.shape[1]
    out = np.empty(P.shape[0])
    for s in range(P.shape[0]):
        b = np.clip((P[s] * n_bins).astype(int), 0, n_bins - 1)
        cnt = np.bincount(b, minlength=n_bins)
        sy = np.bincount(b, weights=y, minlength=n_bins)
        sp = np.bincount(b, weights=P[s], minlength=n_bins)
        m = cnt > 0
        out[s] = np.sum(np.abs(sy[m] - sp[m])) / n      # sum_b (n_b/n) |mean_y - mean_p|
    return out


def _loglik(y, X, a, b):
    eta = b[:, None] + a[:, None] * X
    return (y[None, :] * eta - np.logaddexp(0, eta)).sum(1)


def slope_intercept(y, P, iters=100, tol=1e-10):
    """Unpenalised logistic regression of y on logit(p), per seed.

    Damped Newton-Raphson: each step is halved until the log-likelihood does not
    decrease, so the fit converges to the maximum-likelihood estimate even when
    the plain Newton step overshoots (very confident, badly calibrated scores).
    """
    y = np.asarray(y, float)
    S = P.shape[0]
    if not 0 < y.sum() < len(y):
        return np.full(S, np.nan), np.full(S, np.nan)
    Pc = np.clip(P, EPS, 1 - EPS)
    X = np.log(Pc / (1 - Pc))                     # (S, n)
    b = np.zeros(S)                               # intercept
    a = np.ones(S)                                # slope
    ll = _loglik(y, X, a, b)
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-np.clip(b[:, None] + a[:, None] * X, -35, 35)))
        w = mu * (1 - mu)
        r = y[None, :] - mu
        g0, g1 = r.sum(1), (r * X).sum(1)
        h00, h01, h11 = w.sum(1), (w * X).sum(1), (w * X * X).sum(1)
        det = h00 * h11 - h01 ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            db = (h11 * g0 - h01 * g1) / det
            da = (h00 * g1 - h01 * g0) / det
        bad = ~np.isfinite(db) | ~np.isfinite(da)
        db[bad] = da[bad] = 0
        step = np.ones(S)
        for _ in range(60):                       # backtracking line search
            ll_new = _loglik(y, X, a + step * da, b + step * db)
            worse = ll_new < ll - 1e-12
            if not worse.any():
                break
            step[worse] /= 2
        a, b, ll = a + step * da, b + step * db, ll_new
        if np.all(np.abs(step * db) + np.abs(step * da) < tol):
            break
    return a, b
