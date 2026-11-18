"""Simulation check of detectability (analysis plan section 9; deviation 1;
seed handling clarified 18 Nov 2026, option (a)). Uses predictions only; the
real test result is never computed here.

  python scripts/simulate_power.py --arm A --dataset fitzpatrick17k \
      --predictions predictions/armA_fitzpatrick17k.csv --labels labels/fitzpatrick17k_labels.csv \
      --tone-col tone_scale --clusters dedupe_f17k/f17k_clusters.csv \
      --frozen analysis/frozen_validation.json --out analysis/power_armA_fitzpatrick17k_scale.json \
      --max-seconds 150

Resumable: replicates are run in order and counts are saved after each block of
--block replicates; rerun the same command until it prints DONE. Replicate r of
gap d uses RNG stream (seed, d, r), so the result does not depend on chunking.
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
from p4.power import GAPS, power_curve_seeds, smallest_detectable  # noqa: E402

N_REP, N_BOOT, SEED = 1000, 1000, 20261118


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(a):
    pred = pd.read_csv(a.predictions, dtype={"image_id": str})
    lab = pd.read_csv(a.labels, dtype={"image_id": str})
    cl = pd.read_csv(a.clusters, dtype=str)
    frozen = {r["run_id"]: r for r in json.loads(Path(a.frozen).read_text())["runs"]}
    runs = [c[len("prob_"):] for c in pred.columns if c.startswith("prob_")]
    if any(frozen[r]["arm"] != a.arm for r in runs):
        raise SystemExit("prediction runs do not match --arm")
    df = lab.merge(pred, on="image_id", how="inner").merge(cl, on="image_id", how="left")
    if len(df) != len(lab):
        raise SystemExit("labels and predictions do not align")
    df["cluster_id"] = df["cluster_id"].fillna(df["image_id"])
    tone = df[a.tone_col]
    # conflicting-tone rule (analysis plan section 5): clusters with >1 tone group leave tone comparisons
    n_tone = df.assign(t=tone).dropna(subset=["t"]).groupby("cluster_id")["t"].nunique()
    conflict = set(n_tone[n_tone > 1].index)
    groups = tone.where(~df.cluster_id.isin(conflict))
    P = np.stack([df[f"prob_{r}"].to_numpy(float) for r in runs])
    thr = np.array([frozen[r]["thr_sens090"] for r in runs])
    info = {"runs": runs, "thr_sens090": thr.tolist(), "n_images": int(len(df)),
            "conflicting_tone_clusters": len(conflict),
            "conflicting_tone_images": int(df.cluster_id.isin(conflict).sum())}
    for g in ("I-II", "V-VI"):
        m = groups == g
        info[f"{g}_images"] = int(m.sum())
        info[f"{g}_positives"] = int(df.malignant[m].sum())
        info[f"{g}_clusters"] = int(df.cluster_id[m].nunique())
    return df.malignant.to_numpy(int), P, groups.to_numpy(object), df.cluster_id.to_numpy(), thr, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("arm", "dataset", "tone-col"):
        ap.add_argument(f"--{k}", required=True)
    for k in ("predictions", "labels", "clusters", "frozen", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--block", type=int, default=10)
    a = ap.parse_args(argv)
    t0 = time.time()
    y, P, groups, clusters, thr, info = load(a)

    state = json.loads(a.out.read_text()) if a.out.exists() else None
    inputs = {k: sha(getattr(a, k)) for k in ("predictions", "labels", "clusters", "frozen")}
    if state is None:
        state = {"arm": a.arm, "dataset": a.dataset, "tone_col": a.tone_col, "n_rep": N_REP, "n_boot": N_BOOT,
                 "seed": SEED, "gaps": list(GAPS), "inputs_sha256": inputs, "data": info,
                 "counts": {str(d): [0, 0, 0] for d in GAPS}, "done": False,
                 "design": "deviation 1 (pooled-cluster null) + seed-averaged clarification (a), 18 Nov 2026"}
    elif state["inputs_sha256"] != inputs:
        raise SystemExit("inputs changed since this simulation started")
    if state["done"]:
        print("DONE (already)")
        return
    a.out.parent.mkdir(parents=True, exist_ok=True)

    for d in GAPS:
        c = state["counts"][str(d)]
        exc, feas, n = (c[0], c[1], c[1]) if len(c) == 2 else c   # older files: no infeasible replicates
        while n < N_REP:
            if a.max_seconds and time.time() - t0 > a.max_seconds:
                a.out.write_text(json.dumps(state, indent=2))
                left = sum(N_REP - v[-1] for v in state["counts"].values())
                print(f"CONTINUE ({left} replicates left; gap {d}: {n}/{N_REP})")
                return
            hi = min(N_REP, n + a.block)
            res = power_curve_seeds(y, P, groups, clusters, thr, gaps=(d,), n_boot=N_BOOT, seed=SEED,
                                    reps=range(n, hi))
            exc, feas, n = exc + res[d][0], feas + res[d][1], hi
            state["counts"][str(d)] = [exc, feas, n]
        a.out.write_text(json.dumps(state, indent=2))

    feas_frac, curve, power_out = {}, {}, {}
    for d in GAPS:
        c = state["counts"][str(d)]
        exc, feas, n = (c[0], c[1], c[1]) if len(c) == 2 else c
        feas_frac[d] = feas / n
        curve[d] = exc / feas if feas else float("nan")
        # deviation 5: power at d is not estimable when fewer than 95% of replicates are feasible
        power_out[str(d)] = curve[d] if feas_frac[d] >= 0.95 else None
    state["feasible_fraction"] = {str(d): v for d, v in feas_frac.items()}
    state["power_among_feasible"] = {str(d): v for d, v in curve.items()}
    state["power"] = power_out
    curve = {d: v for d, v in curve.items() if feas_frac[d] >= 0.95}
    state["false_positive_rate_at_d0"] = curve[0]
    state["smallest_gap_with_80pct_power"] = smallest_detectable(curve)
    state["done"] = True
    a.out.write_text(json.dumps(state, indent=2))
    print(json.dumps({k: state[k] for k in ("arm", "dataset", "tone_col", "power", "feasible_fraction",
                                            "smallest_gap_with_80pct_power")}, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
