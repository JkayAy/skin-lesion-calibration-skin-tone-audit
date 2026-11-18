"""H3 (pre-registered): shift in the V-VI minus I-II gap when the skin-tone grouping
(or the malignancy labelling) changes, with a 95% interval. Analysis plan
section 8: paired bootstrap where the same images appear in both conditions.

  python scripts/h3_shift.py --arm A --predictions predictions/armA_fitzpatrick17k.csv \
      --labels labels/fitzpatrick17k_labels.csv --labels-orig labels/fitzpatrick17k_labels_original.csv \
      --clusters dedupe_f17k/f17k_clusters.csv --frozen analysis/frozen_validation.json \
      --out analysis/v2/h3_shift_armA.json --max-seconds 150

Schemes, all on Fitzpatrick17k: primary = Scale AI tones, primary labelling;
alternatives = Centaur tones, agreement-only tones, Scale AI tones with the
original actinic-keratosis labelling. The conflicting-tone rule is applied per
scheme. Each replicate draws one cluster resample of the whole test set (images
common to both labellings); within it every scheme's groups are formed and its
gap computed, metrics averaged over the 5 seeds; the shift is gap(alternative)
minus gap(primary). Replicate b uses RNG stream (seed, b). Resumable.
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
sys.path.insert(0, str(ROOT / "scripts"))
from analyse import Resampler  # noqa: E402
from p4 import fastmetrics as F  # noqa: E402

N_BOOT, SEED = 2000, 20261120
METRICS = ("sens090", "cal_slope", "cal_intercept", "ece")
SCHEMES = {"scale": ("tone_scale", "primary"), "centaur": ("tone_centaur", "primary"),
           "agree": ("tone_agree", "primary"), "scale_origlabels": ("tone_scale", "original")}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gap(y, P, thr, gmask, idx):
    """Seed-averaged V-VI minus I-II for each metric on the resampled indices idx."""
    out = []
    for g in ("V-VI", "I-II"):
        ii = idx[gmask[g][idx]]
        yy, Pg = y[ii], P[:, ii]
        a, b = F.slope_intercept(yy, Pg)
        se, _ = F.sens_spec(yy, Pg, thr)
        with np.errstate(invalid="ignore"):
            out.append(np.array([np.nanmean(se), np.nanmean(a), np.nanmean(b), np.nanmean(F.ece(yy, Pg))]))
    return out[0] - out[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    for k in ("predictions", "labels", "labels-orig", "clusters", "frozen", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--block", type=int, default=25)
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.out.exists():
        print("DONE (already)")
        return

    pred = pd.read_csv(a.predictions, dtype={"image_id": str})
    lab = pd.read_csv(a.labels, dtype={"image_id": str})
    orig = pd.read_csv(a.labels_orig, dtype={"image_id": str})[["image_id", "malignant"]].rename(
        columns={"malignant": "malignant_original"})
    cl = pd.read_csv(a.clusters, dtype=str)
    df = lab.merge(orig, on="image_id", how="inner").merge(pred, on="image_id", how="inner")
    df = df.merge(cl, on="image_id", how="left")
    df["cluster_id"] = df["cluster_id"].fillna(df["image_id"])
    frozen = {r["run_id"]: r for r in json.loads(a.frozen.read_text())["runs"]}
    runs = [c[5:] for c in pred.columns if c.startswith("prob_")]
    if any(frozen[r]["arm"] != a.arm for r in runs):
        raise SystemExit("runs do not match --arm")
    P = np.stack([df[f"prob_{r}"].to_numpy(float) for r in runs])
    thr = np.array([frozen[r]["thr_sens090"] for r in runs])
    ys = {"primary": df.malignant.to_numpy(int), "original": df.malignant_original.to_numpy(int)}
    masks, info = {}, {"n_images_common": int(len(df)), "runs": runs}
    for s, (col, lab_kind) in SCHEMES.items():
        nt = df.dropna(subset=[col]).groupby("cluster_id")[col].nunique()
        conflict = df.cluster_id.isin(set(nt[nt > 1].index)).to_numpy()
        masks[s] = {g: (df[col].to_numpy(object) == g) & ~conflict for g in ("I-II", "V-VI")}
        info[s] = {g: {"images": int(masks[s][g].sum()), "positives": int(ys[lab_kind][masks[s][g]].sum())}
                   for g in ("I-II", "V-VI")}
    rs = Resampler(df.cluster_id.to_numpy())
    all_idx = np.arange(len(df))

    npz = a.out.with_suffix(".boot.npz")
    inputs = {k: sha(getattr(a, k.replace("-", "_"))) for k in ("predictions", "labels", "labels-orig", "clusters", "frozen")}
    alts = [s for s in SCHEMES if s != "scale"]
    if npz.exists():
        st = np.load(npz)
        if json.loads(str(st["inputs"])) != inputs:
            raise SystemExit("inputs changed")
        reps, done = st["reps"], int(st["done"])
    else:
        reps, done = np.full((N_BOOT, len(SCHEMES), len(METRICS)), np.nan), 0
    names = list(SCHEMES)
    while done < N_BOOT:
        if a.max_seconds and time.time() - t0 > a.max_seconds:
            np.savez(npz, reps=reps, done=done, inputs=json.dumps(inputs))
            print(f"CONTINUE ({done}/{N_BOOT})")
            return
        for b in range(done, min(N_BOOT, done + a.block)):
            idx = rs.sample(np.random.default_rng([SEED, b]))
            for si, s in enumerate(names):
                reps[b, si] = gap(ys[SCHEMES[s][1]], P, thr, masks[s], idx)
        done = min(N_BOOT, done + a.block)
    np.savez(npz, reps=reps, done=done, inputs=json.dumps(inputs))

    point = {s: gap(ys[SCHEMES[s][1]], P, thr, masks[s], all_idx) for s in names}
    out = {"arm": a.arm, "test_set": "fitzpatrick17k", "n_boot": N_BOOT, "seed": SEED, "inputs_sha256": inputs,
           "data": info, "metrics": list(METRICS),
           "gaps_on_common_images": {s: {m: float(point[s][i]) for i, m in enumerate(METRICS)} for s in names},
           "shift_vs_primary": {}}
    for s in alts:
        d = reps[:, names.index(s)] - reps[:, names.index("scale")]
        lo, hi = np.nanpercentile(d, [2.5, 97.5], axis=0)
        out["shift_vs_primary"][s] = {m: {"point": float(point[s][i] - point["scale"][i]), "lo": float(lo[i]),
                                          "hi": float(hi[i]), "excludes_zero": bool(lo[i] > 0 or hi[i] < 0)}
                                      for i, m in enumerate(METRICS)}
    out["done"] = True
    a.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out["shift_vs_primary"], indent=1))
    print("DONE")


if __name__ == "__main__":
    main()
