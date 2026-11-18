"""Main analysis (analysis plan sections 7 and 8): per-group metrics and group
differences with cluster-bootstrap 95% intervals, averaged over the 5 seeds.

  python scripts/analyse.py --arm A --dataset fitzpatrick17k --tag scale \
      --predictions predictions/armA_fitzpatrick17k.csv --labels labels/fitzpatrick17k_labels.csv \
      --tone-col tone_scale --clusters dedupe_f17k/f17k_clusters.csv \
      --frozen analysis/frozen_validation.json --out analysis/results_armA_fitzpatrick17k_scale.json \
      --max-seconds 150

Groups: overall, and I-II / III-IV / V-VI when --tone-col is given (conflicting-
tone clusters and missing tones leave the tone groups only). Versions: raw,
temperature-scaled and isotonic (fitted on validation only). Threshold metrics
(sensitivity, specificity at the frozen 0.90 and 0.95 validation thresholds)
use the raw scores. Bootstrap: 2,000 resamples; clusters resampled within each
group independently (unpaired); the same resample is applied to every seed and
each metric is averaged over seeds. Replicate b uses RNG stream (seed, b), so
chunked runs give identical results. Resumable: rerun until it prints DONE.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4 import fastmetrics as F  # noqa: E402

N_BOOT, SEED = 2000, 20261119
TONES = ("I-II", "III-IV", "V-VI")
VERSIONS = ("raw", "temperature", "isotonic")
CAL = ("auroc", "brier", "ece", "cal_slope", "cal_intercept")
THR = ("sens090", "spec090", "sens095", "spec095")
KEYS = [f"{v}:{m}" for v in VERSIONS for m in CAL] + [f"raw:{m}" for m in THR]
MIN_POS, MIN_AUROC = 50, 0.60


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(a):
    pred = pd.read_csv(a.predictions, dtype={"image_id": str})
    lab = pd.read_csv(a.labels, dtype={"image_id": str})
    frozen = {r["run_id"]: r for r in json.loads(Path(a.frozen).read_text())["runs"]}
    runs = [c[len("prob_"):] for c in pred.columns if c.startswith("prob_")]
    if any(frozen[r]["arm"] != a.arm for r in runs):
        raise SystemExit("prediction runs do not match --arm")
    df = lab.merge(pred, on="image_id", how="inner")
    if len(df) != len(lab):
        raise SystemExit(f"labels ({len(lab)}) and predictions do not align ({len(df)} matched)")
    if a.clusters:
        cl = pd.read_csv(a.clusters, dtype=str)
        df = df.merge(cl, on="image_id", how="left")
        df["cluster_id"] = df["cluster_id"].fillna(df["image_id"])
    else:
        df["cluster_id"] = df[a.cluster_col].astype(str)
    y = df[a.label_col].astype(int).to_numpy()
    P = np.stack([df[f"prob_{r}"].to_numpy(float) for r in runs])
    fz = [frozen[r] for r in runs]
    versions = {"raw": P}
    Pc = np.clip(P, 1e-6, 1 - 1e-6)
    z = np.log(Pc / (1 - Pc))
    versions["temperature"] = np.stack([1 / (1 + np.exp(-z[s] / fz[s]["temperature"])) for s in range(len(runs))])
    versions["isotonic"] = np.stack([np.interp(P[s], fz[s]["isotonic"]["x"], fz[s]["isotonic"]["y"])
                                     for s in range(len(runs))])
    thr = {"090": np.array([f["thr_sens090"] for f in fz]), "095": np.array([f["thr_sens095"] for f in fz])}
    groups = {"overall": np.ones(len(df), bool)}
    info = {"runs": runs, "n_images": int(len(df)), "label_col": a.label_col}
    if a.tone_col:
        tone = df[a.tone_col]
        n_tone = df.assign(t=tone).dropna(subset=["t"]).groupby("cluster_id")["t"].nunique()
        conflict = set(n_tone[n_tone > 1].index)
        info["conflicting_tone_clusters"] = len(conflict)
        info["conflicting_tone_images"] = int(df.cluster_id.isin(conflict).sum())
        info["missing_tone_images"] = int(tone.isna().sum())
        ok = ~df.cluster_id.isin(conflict)
        for g in TONES:
            groups[g] = ((tone == g) & ok).to_numpy()
    return y, versions, thr, df.cluster_id.to_numpy(), groups, info


class Resampler:
    def __init__(self, clusters):
        uniq, inv = np.unique(clusters, return_inverse=True)
        self.order = np.argsort(inv, kind="stable")
        self.counts = np.bincount(inv)
        self.starts = np.r_[0, np.cumsum(self.counts)[:-1]]
        self.n = len(uniq)

    def sample(self, rng):
        pick = rng.integers(0, self.n, self.n)
        c = self.counts[pick]
        offs = np.repeat(self.starts[pick] - np.r_[0, np.cumsum(c)[:-1]], c) + np.arange(c.sum())
        return self.order[offs]


def metrics(y, versions, thr, idx):
    """Seed-averaged metric vector (len(KEYS),) and per-seed matrix (S, len(KEYS))."""
    yy = y[idx]
    cols = []
    for v in VERSIONS:
        Pv = versions[v][:, idx]
        a, b = F.slope_intercept(yy, Pv)
        cols += [F.auroc(yy, Pv), F.brier(yy, Pv), F.ece(yy, Pv), a, b]
    Pr = versions["raw"][:, idx]
    for t in ("090", "095"):
        cols += list(F.sens_spec(yy, Pr, thr[t]))
    M = np.stack(cols, axis=1)
    with np.errstate(invalid="ignore"):
        return np.nanmean(M, axis=0), M


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("arm", "dataset", "tag"):
        ap.add_argument(f"--{k}", required=True)
    for k in ("predictions", "labels", "frozen", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--clusters", type=Path, help="image_id,cluster_id file (near-duplicate clusters)")
    ap.add_argument("--cluster-col", help="labels column used as the cluster when --clusters is not given")
    ap.add_argument("--tone-col")
    ap.add_argument("--label-col", default="malignant")
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--block", type=int, default=25)
    a = ap.parse_args(argv)
    t0 = time.time()
    y, versions, thr, clusters, groups, info = load(a)
    gnames = list(groups)
    rs = {g: Resampler(clusters[groups[g]]) for g in gnames}
    gidx = {g: np.flatnonzero(groups[g]) for g in gnames}

    npz = a.out.with_suffix(".boot.npz")
    inputs = {k: sha(getattr(a, k)) for k in ("predictions", "labels", "frozen")}
    if a.clusters:
        inputs["clusters"] = sha(a.clusters)
    if a.out.exists() and json.loads(a.out.read_text()).get("done"):
        print("DONE (already)")
        return
    if npz.exists():
        st = np.load(npz, allow_pickle=False)
        if json.loads(str(st["inputs"])) != inputs:
            raise SystemExit("inputs changed since this analysis started")
        reps, done = st["reps"], int(st["done"])
    else:
        reps, done = np.full((N_BOOT, len(gnames), len(KEYS)), np.nan), 0
    a.out.parent.mkdir(parents=True, exist_ok=True)

    while done < N_BOOT:
        if a.max_seconds and time.time() - t0 > a.max_seconds:
            np.savez(npz, reps=reps, done=done, inputs=json.dumps(inputs))
            print(f"CONTINUE ({done}/{N_BOOT} bootstrap resamples)")
            return
        for b in range(done, min(N_BOOT, done + a.block)):
            rng = np.random.default_rng([SEED, b])
            for gi, g in enumerate(gnames):
                local = rs[g].sample(rng)
                reps[b, gi] = metrics(y, versions, thr, gidx[g][local])[0]
        done = min(N_BOOT, done + a.block)
    np.savez(npz, reps=reps, done=done, inputs=json.dumps(inputs))

    out = {"arm": a.arm, "dataset": a.dataset, "tag": a.tag, "tone_col": a.tone_col, "n_boot": N_BOOT,
           "seed": SEED, "inputs_sha256": inputs, "data": info, "keys": KEYS, "groups": {}, "differences": {}}
    point = {}
    for gi, g in enumerate(gnames):
        idx = gidx[g]
        pt, per_seed = metrics(y, versions, thr, idx)
        point[g] = pt
        lo, hi = np.nanpercentile(reps[:, gi], [2.5, 97.5], axis=0)
        npos = int(y[idx].sum())
        auc = pt[KEYS.index("raw:auroc")]
        out["groups"][g] = {
            "n": int(len(idx)), "positives": npos, "prevalence": float(y[idx].mean()) if len(idx) else None,
            "clusters": int(len(np.unique(clusters[idx]))),
            "flag_unreliable_lt50_positives": npos < MIN_POS,
            "flag_calibration_uninformative_auroc_lt060": bool(auc < MIN_AUROC),
            "metrics": {k: {"point": float(pt[i]), "lo": float(lo[i]), "hi": float(hi[i]),
                            "seeds": [float(v) for v in per_seed[:, i]]} for i, k in enumerate(KEYS)}}
    if a.tone_col:
        i0 = gnames.index("I-II")
        for g in ("III-IV", "V-VI"):
            gi = gnames.index(g)
            d = reps[:, gi] - reps[:, i0]
            lo, hi = np.nanpercentile(d, [2.5, 97.5], axis=0)
            out["differences"][f"{g} minus I-II"] = {
                k: {"point": float(point[g][i] - point["I-II"][i]), "lo": float(lo[i]), "hi": float(hi[i]),
                    "excludes_zero": bool(lo[i] > 0 or hi[i] < 0)} for i, k in enumerate(KEYS)}
    out["done"] = True
    a.out.write_text(json.dumps(out, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
