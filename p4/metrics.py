"""Metrics and cluster bootstrap (analysis plan v1.0, sections 7 and 8).

All functions take numpy arrays: y (0/1), p (probability of malignancy),
and where needed a cluster id per case (patient or near-duplicate cluster).
"""

import numpy as np

ECE_BINS = 15
N_BOOT = 2000


def _clip(p, eps=1e-6):
    return np.clip(np.asarray(p, dtype=float), eps, 1 - eps)


def auroc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def sens_spec(y, p, thr):
    y = np.asarray(y).astype(bool)
    pred = np.asarray(p) >= thr
    sens = pred[y].mean() if y.any() else np.nan
    spec = (~pred[~y]).mean() if (~y).any() else np.nan
    return float(sens), float(spec)


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def ece(y, p, n_bins=ECE_BINS):
    """Expected calibration error, equal-width bins on [0, 1]."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def calibration_slope_intercept(y, p):
    """Logistic regression of y on logit(p): returns (slope, intercept).

    Intercept is calibration-in-the-large estimated with the slope free, as is
    common in practice; perfect calibration is slope 1, intercept 0.
    """
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(y)
    if not 0 < y.sum() < len(y):
        return float("nan"), float("nan")
    lp = np.log(_clip(p) / (1 - _clip(p))).reshape(-1, 1)
    m = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000).fit(lp, y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def threshold_at_sensitivity(y_val, p_val, target=0.90):
    """Highest threshold whose validation sensitivity is >= target."""
    y = np.asarray(y_val).astype(bool)
    pos = np.sort(np.asarray(p_val)[y])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[k - 1])


def all_metrics(y, p, thr):
    s, sp = sens_spec(y, p, thr)
    slope, icpt = calibration_slope_intercept(y, p)
    y = np.asarray(y)
    return {"n": int(len(y)), "positives": int(y.sum()), "prevalence": float(y.mean()) if len(y) else np.nan,
            "auroc": auroc(y, p), "sensitivity": s, "specificity": sp, "brier": brier(y, p),
            "ece": ece(y, p), "cal_slope": slope, "cal_intercept": icpt}


def _resample_clusters(clusters, rng):
    """Indices of a cluster bootstrap resample (clusters drawn with replacement)."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    pick = rng.integers(0, len(uniq), len(uniq))
    return np.concatenate([members[i] for i in pick])


class _ClusterIndex:
    """Precomputed cluster membership for fast repeated resampling."""

    def __init__(self, clusters):
        uniq, inv = np.unique(clusters, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        counts = np.bincount(inv)
        self.starts = np.r_[0, np.cumsum(counts)[:-1]]
        self.counts = counts
        self.order = order
        self.n = len(uniq)

    def sample(self, rng):
        pick = rng.integers(0, self.n, self.n)
        return np.concatenate([self.order[self.starts[i]:self.starts[i] + self.counts[i]] for i in pick])


def bootstrap_group_difference(y, p, groups, clusters, thr, metric, g1="V-VI", g0="I-II",
                               n_boot=N_BOOT, seed=0, p_seeds=None):
    """Unpaired, within-group stratified cluster bootstrap of metric(g1) - metric(g0).

    metric: function (y, p, thr) -> float.
    p_seeds: optional array (n_seeds, n_cases); the same resample is applied to all
    seeds and the metric is averaged over seeds (analysis plan section 8).
    thr: scalar, or one frozen threshold per seed (each seed's own validation threshold).
    Returns (point estimate, 2.5th percentile, 97.5th percentile, replicate array).
    """
    y = np.asarray(y)
    groups = np.asarray(groups, dtype=object)
    P = np.atleast_2d(p if p_seeds is None else p_seeds)
    idx = {g: np.flatnonzero(groups == g) for g in (g0, g1)}
    ci = {g: _ClusterIndex(np.asarray(clusters)[idx[g]]) for g in (g0, g1)}

    T = np.broadcast_to(np.asarray(thr, dtype=float), (P.shape[0],))  # scalar or one threshold per seed

    def stat(sel):
        out = {}
        for g in (g0, g1):
            ii = idx[g] if sel is None else idx[g][sel[g]]
            out[g] = np.nanmean([metric(y[ii], P[s, ii], T[s]) for s in range(P.shape[0])])
        return out[g1] - out[g0]

    point = stat(None)
    rng = np.random.default_rng(seed)
    reps = np.array([stat({g: ci[g].sample(rng) for g in (g0, g1)}) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return float(point), float(lo), float(hi), reps


def sensitivity_metric(y, p, thr):
    return sens_spec(y, p, thr)[0]


def slope_metric(y, p, thr):
    return calibration_slope_intercept(y, p)[0]


def bootstrap_sensitivity_difference_fast(y, p_seeds, groups, clusters, thr, g1="V-VI", g0="I-II",
                                          n_boot=N_BOOT, seed=0):
    """Same result as bootstrap_group_difference(..., sensitivity_metric, p_seeds=...),
    computed from per-cluster counts instead of per-case arrays.

    Draws the identical cluster indices from the identical RNG stream (group g0 then
    g1, once per replicate), so replicates match the reference implementation exactly
    (checked by tests). Used where the bootstrap runs millions of times (simulation).
    """
    y = np.asarray(y).astype(bool)
    P = np.atleast_2d(np.asarray(p_seeds, dtype=float))
    T = np.broadcast_to(np.asarray(thr, dtype=float), (P.shape[0],))
    groups = np.asarray(groups, dtype=object)
    clusters = np.asarray(clusters)
    hit = (P >= T[:, None]) & y[None, :]                       # (S, n)
    pos, hits, ncl = {}, {}, {}
    for g in (g0, g1):
        ii = np.flatnonzero(groups == g)
        _, inv = np.unique(clusters[ii], return_inverse=True)
        k = inv.max() + 1
        ncl[g] = k
        pos[g] = np.bincount(inv, weights=y[ii].astype(float), minlength=k)          # (k,)
        hits[g] = np.stack([np.bincount(inv, weights=hit[s, ii].astype(float), minlength=k)
                            for s in range(P.shape[0])], axis=1)                        # (k, S)

    def sens(g, pick):
        with np.errstate(invalid="ignore", divide="ignore"):
            if pick is None:
                return np.nanmean(hits[g].sum(0) / pos[g].sum())
            return np.nanmean(hits[g][pick].sum(1) / pos[g][pick].sum(1)[:, None], axis=1)

    point = float(sens(g1, None) - sens(g0, None))
    rng = np.random.default_rng(seed)
    picks = {g0: np.empty((n_boot, ncl[g0]), np.int64), g1: np.empty((n_boot, ncl[g1]), np.int64)}
    for b in range(n_boot):
        for g in (g0, g1):
            picks[g][b] = rng.integers(0, ncl[g], ncl[g])
    reps = sens(g1, picks[g1]) - sens(g0, picks[g0])
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return point, float(lo), float(hi), reps
