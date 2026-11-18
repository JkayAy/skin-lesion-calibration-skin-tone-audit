"""Sensitivity gap across operating points (protocol: "results across the full threshold range").
Exploratory; added after the internal hostile review (deviations log, entry 7).

For each arm and skin-tone scheme on Fitzpatrick17k, and each target overall sensitivity L,
each seed's threshold is set on the test set itself so that overall sensitivity equals L
(an oracle, test-set operating point: used only to ask whether the V-VI minus I-II gap depends
on where the threshold sits, never as a performance claim). The gap is averaged over seeds;
95% intervals come from a 1,000-resample cluster bootstrap (RNG stream (20261121, b)) with the
thresholds held fixed. The conflicting-tone rule is applied per scheme.

  python scripts/threshold_sweep.py --labels labels/fitzpatrick17k_labels.csv \
      --clusters <F>/dedupe_f17k/f17k_clusters.csv --frozen <F>/analysis/frozen_validation.json \
      --pred-a <F>/predictions/armA_fitzpatrick17k.csv --pred-b <F>/predictions/armB_fitzpatrick17k.csv \
      --out <F>/analysis/v2/threshold_sweep.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analyse import Resampler  # noqa: E402

LEVELS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)
SCHEMES = {"scale": "tone_scale", "centaur": "tone_centaur", "agree": "tone_agree"}
N_BOOT, SEED = 1000, 20261121


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sens_gap(y, P, thr, mv, mi, idx):
    """Seed-averaged sensitivity V-VI minus I-II on resampled indices idx; thr has shape (S,)."""
    out = []
    for m in (mv, mi):
        ii = idx[m[idx] & (y[idx] == 1)]
        out.append(np.mean((P[:, ii] >= thr[:, None]).mean(1)))
    return out[0] - out[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("labels", "clusters", "frozen", "pred-a", "pred-b", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        print("DONE (already)")
        return
    lab = pd.read_csv(a.labels, dtype={"image_id": str})
    cl = pd.read_csv(a.clusters, dtype=str)
    frozen = {r["run_id"]: r for r in json.loads(a.frozen.read_text())["runs"]}
    out = {"levels": list(LEVELS), "n_boot": N_BOOT, "seed": SEED, "inputs_sha256": {
        k: sha(getattr(a, k.replace("-", "_"))) for k in ("labels", "clusters", "frozen", "pred-a", "pred-b")},
        "arms": {}}
    for arm, pp in (("A", a.pred_a), ("B", a.pred_b)):
        pred = pd.read_csv(pp, dtype={"image_id": str})
        df = lab.merge(pred, on="image_id", how="inner").merge(cl, on="image_id", how="left")
        df["cluster_id"] = df["cluster_id"].fillna(df["image_id"])
        runs = [c[5:] for c in pred.columns if c.startswith("prob_")]
        P = np.stack([df[f"prob_{r}"].to_numpy(float) for r in runs])
        y = df.malignant.to_numpy(int)
        thr_frozen = np.array([frozen[r]["thr_sens090"] for r in runs])
        pos = y == 1
        thrs = {L: np.array([np.quantile(P[s, pos], 1 - L) for s in range(len(runs))]) for L in LEVELS}
        rs = Resampler(df.cluster_id.to_numpy())
        idxs = [rs.sample(np.random.default_rng([SEED, b])) for b in range(N_BOOT)]
        all_idx = np.arange(len(df))
        res = {"runs": runs, "frozen_threshold_overall_sensitivity": float(np.mean((P[:, pos] >= thr_frozen[:, None]).mean(1))),
               "schemes": {}}
        for s, col in SCHEMES.items():
            nt = df.dropna(subset=[col]).groupby("cluster_id")[col].nunique()
            conflict = df.cluster_id.isin(set(nt[nt > 1].index)).to_numpy()
            mv = (df[col].to_numpy(object) == "V-VI") & ~conflict
            mi = (df[col].to_numpy(object) == "I-II") & ~conflict
            rows = []
            for L in LEVELS:
                t = thrs[L]
                pt = sens_gap(y, P, t, mv, mi, all_idx)
                bs = np.array([sens_gap(y, P, t, mv, mi, ix) for ix in idxs])
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                rows.append({"overall_sensitivity": L, "gap": float(pt), "lo": float(lo), "hi": float(hi),
                             "excludes_zero": bool(lo > 0 or hi < 0)})
            pt = sens_gap(y, P, thr_frozen, mv, mi, all_idx)
            res["schemes"][s] = {"sweep": rows, "frozen_gap": float(pt)}
        out["arms"][arm] = res
        for s in SCHEMES:
            print(arm, s, " ".join(f'{r["overall_sensitivity"]:.2f}:{100*r["gap"]:+.1f}[{100*r["lo"]:+.1f},{100*r["hi"]:+.1f}]'
                                   for r in res["schemes"][s]["sweep"]))
    out["done"] = True
    a.out.write_text(json.dumps(out, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
