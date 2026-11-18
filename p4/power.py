"""Simulation check of detectability (analysis plan v1.0, section 9).

Injects a known sensitivity gap into the V-VI group of real (or synthetic)
frozen-threshold predictions and measures how often the section 8 bootstrap
interval for the V-VI minus I-II sensitivity difference excludes zero.
Works on predictions only; the real test result is never changed.
"""

import numpy as np

from .metrics import bootstrap_group_difference, bootstrap_sensitivity_difference_fast, sensitivity_metric

GAPS = (0, 5, 10, 15, 20)


def inject_gap(y, p, groups, thr, d_points, rng, g1="V-VI"):
    """Lower V-VI sensitivity by d_points percentage points.

    Among V-VI malignant cases currently above threshold, pick the number needed
    and replace each score with a score drawn from benign cases in the same group
    that fall below threshold (so the flipped cases fall below threshold).
    """
    p = np.array(p, dtype=float, copy=True)
    y = np.asarray(y).astype(bool)
    g = np.asarray(groups, dtype=object) == g1
    pos = np.flatnonzero(g & y)
    hit = pos[p[pos] >= thr]
    n_flip = int(round(d_points / 100 * len(pos)))
    if n_flip > len(hit):
        raise ValueError(f"cannot inject {d_points} points: only {len(hit)} V-VI positives above threshold")
    if n_flip == 0:
        return p
    donors = p[g & ~y & (p < thr)]
    if len(donors) == 0:
        donors = np.array([thr / 2])
    flip = rng.choice(hit, n_flip, replace=False)
    p[flip] = rng.choice(donors, n_flip, replace=True)
    return p


def power_curve(y, p, groups, clusters, thr, gaps=GAPS, n_rep=1000, n_boot=1000, seed=0):
    """Returns dict gap -> fraction of replicates whose 95% interval excludes zero.

    n_boot=1000 inner resamples is the pre-specified compute saving for the
    simulation only (analysis plan section 9).
    """
    rng = np.random.default_rng(seed)
    out = {}
    for d in gaps:
        excl = 0
        for r in range(n_rep):
            pp = inject_gap(y, p, groups, thr, d, rng)
            _, lo, hi, _ = bootstrap_group_difference(y, pp, groups, clusters, thr, sensitivity_metric,
                                                      n_boot=n_boot, seed=int(rng.integers(1 << 31)))
            excl += (lo > 0) or (hi < 0)
        out[d] = excl / n_rep
    return out


def power_curve_resampled(y, p, groups, clusters, thr, gaps=GAPS, n_rep=1000, n_boot=1000, seed=0,
                          g0="I-II", g1="V-VI"):
    """Corrected design (proposed deviation 1, found by the 18 Nov 2026 dry run).

    Each replicate builds a NEW test set in which the true gap is zero: clusters
    from both groups are pooled, then each group is refilled by drawing clusters
    from the pool with replacement, keeping each group's observed number of
    clusters. The gap d is injected into the refilled V-VI group only, and the
    full section 8 bootstrap is run. At d = 0 the exclusion rate is therefore the
    method's real false-positive rate (target about 5%), and power at d is the
    probability of detecting a true gap of d points with this test set's sizes
    and score distributions.
    """
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    groups = np.asarray(groups, dtype=object)
    clusters = np.asarray(clusters)
    keep = np.isin(groups, [g0, g1])
    y, p, groups, clusters = y[keep], p[keep], groups[keep], clusters[keep]
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    n_cl = {g: len(np.unique(clusters[groups == g])) for g in (g0, g1)}
    rng = np.random.default_rng(seed)
    out = {}
    for d in gaps:
        excl = 0
        for _ in range(n_rep):
            parts, gl, cl = [], [], []
            for g in (g0, g1):
                pick = rng.integers(0, len(uniq), n_cl[g])
                for k, ci in enumerate(pick):
                    parts.append(members[ci])
                    gl += [g] * len(members[ci])
                    cl += [f"{g}_{k}"] * len(members[ci])
            idx = np.concatenate(parts)
            yy, gg, cc = y[idx], np.array(gl, dtype=object), np.array(cl)
            pp = inject_gap(yy, p[idx], gg, thr, d, rng, g1=g1)
            _, lo, hi, _ = bootstrap_group_difference(yy, pp, gg, cc, thr, sensitivity_metric, g1=g1, g0=g0,
                                                      n_boot=n_boot, seed=int(rng.integers(1 << 31)))
            excl += (lo > 0) or (hi < 0)
        out[d] = excl / n_rep
    return out


def smallest_detectable(curve, power=0.80):
    ok = [d for d, v in sorted(curve.items()) if d > 0 and v >= power]
    return ok[0] if ok else None


def power_curve_seeds(y, P, groups, clusters, thrs, gaps=GAPS, n_rep=1000, n_boot=1000, seed=0,
                      g0="I-II", g1="V-VI", reps=None):
    """Seed-averaged version of power_curve_resampled (clarification of 18 Nov 2026,
    option (a)): mirrors the main analysis, which averages each metric over the
    5 seeds, each seed with its own frozen validation threshold, and applies the
    same cluster resample to every seed.

    Each replicate: pool I-II and V-VI clusters and refill each group with its
    observed number of clusters (true gap zero); inject the gap d into the refilled
    V-VI group of every seed separately at that seed's threshold; run the
    seed-averaged section 8 bootstrap. Replicate r of gap d uses its own RNG
    stream (seed, d, r), so results do not depend on how the work is chunked.

    reps: optional iterable of replicate indices to run (for chunked runs).
    Deviation 5: a replicate in which some seed has too few V-VI positives above its
    threshold to remove d points is counted as infeasible and skipped.
    Returns dict gap -> (n_excluded, n_feasible, n_run).
    """
    y = np.asarray(y)
    P = np.atleast_2d(np.asarray(P, dtype=float))
    T = np.broadcast_to(np.asarray(thrs, dtype=float), (P.shape[0],))
    groups = np.asarray(groups, dtype=object)
    clusters = np.asarray(clusters)
    keep = np.isin(groups, [g0, g1])
    y, P, groups, clusters = y[keep], P[:, keep], groups[keep], clusters[keep]
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    n_cl = {g: len(np.unique(clusters[groups == g])) for g in (g0, g1)}
    rep_ids = range(n_rep) if reps is None else reps
    out = {}
    for d in gaps:
        excl = feas = n = 0
        for r in rep_ids:
            rng = np.random.default_rng([seed, int(d), int(r)])
            parts, gl, cl = [], [], []
            for g in (g0, g1):
                pick = rng.integers(0, len(uniq), n_cl[g])
                for k, ci in enumerate(pick):
                    parts.append(members[ci])
                    gl += [g] * len(members[ci])
                    cl += [f"{g}_{k}"] * len(members[ci])
            idx = np.concatenate(parts)
            yy, gg, cc = y[idx], np.array(gl, dtype=object), np.array(cl)
            n += 1
            try:
                PP = np.stack([inject_gap(yy, P[s, idx], gg, T[s], d, rng, g1=g1) for s in range(P.shape[0])])
            except ValueError:          # deviation 5: gap not constructible in this replicate
                continue
            feas += 1
            _, lo, hi, _ = bootstrap_sensitivity_difference_fast(yy, PP, gg, cc, T, g1=g1, g0=g0, n_boot=n_boot,
                                                                 seed=int(rng.integers(1 << 31)))
            excl += (lo > 0) or (hi < 0)
        out[d] = (excl, feas, n)
    return out
