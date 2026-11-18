"""H3 follow-up analyses requested by the internal hostile review (deviations log, entry 7).
Exploratory and post hoc; they add reporting, they do not change any pre-registered result.

  python scripts/h3_followup.py --labels labels/fitzpatrick17k_labels.csv \
      --labels-orig labels/fitzpatrick17k_labels_original.csv --clusters <F>/dedupe_f17k/f17k_clusters.csv \
      --pred-a <F>/predictions/armA_fitzpatrick17k.csv --pred-b <F>/predictions/armB_fitzpatrick17k.csv \
      --boot-a <F>/analysis/v2/h3_shift_armA.boot.npz --boot-b <F>/analysis/v2/h3_shift_armB.boot.npz \
      --out <F>/analysis/v2/h3_followup.json

1. Group composition under each skin-tone scheme (images, malignant, prevalence; I-II, III-IV, V-VI),
   after the conflicting-tone rule, on the images common to all schemes, plus where the V-VI
   images of each alternative scheme sit under the Scale AI labels.
2. Prevalence check for the calibration-intercept shift: the V-VI minus I-II difference in
   logit(prevalence) under each scheme, its shift versus Scale AI, and the intercept shift minus
   that prevalence shift. Replicate b reuses exactly the cluster resample of h3_shift.py
   (same row order, Resampler, RNG stream (20261120, b)), so the subtraction is paired.
3. Holm adjustment across the 24 H3 shifts (2 arms x 3 alternatives x 4 metrics), with two-sided
   bootstrap p-values from the saved h3_shift replicates.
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
from h3_shift import METRICS, N_BOOT, SCHEMES, SEED  # noqa: E402

GROUPS = ("I-II", "III-IV", "V-VI")
NAMES = list(SCHEMES)
ALTS = [s for s in NAMES if s != "scale"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(labels, labels_orig, pred, clusters):
    """Rebuild the h3_shift.py data frame in the same row order."""
    lab = pd.read_csv(labels, dtype={"image_id": str})
    orig = pd.read_csv(labels_orig, dtype={"image_id": str})[["image_id", "malignant"]].rename(
        columns={"malignant": "malignant_original"})
    pr = pd.read_csv(pred, dtype={"image_id": str})
    cl = pd.read_csv(clusters, dtype=str)
    df = lab.merge(orig, on="image_id", how="inner").merge(pr, on="image_id", how="inner")
    df = df.merge(cl, on="image_id", how="left")
    df["cluster_id"] = df["cluster_id"].fillna(df["image_id"])
    return df


def masks_for(df):
    out = {}
    for s, (col, _) in SCHEMES.items():
        nt = df.dropna(subset=[col]).groupby("cluster_id")[col].nunique()
        conflict = df.cluster_id.isin(set(nt[nt > 1].index)).to_numpy()
        out[s] = {g: (df[col].to_numpy(object) == g) & ~conflict for g in GROUPS}
    return out


def logit_prev_gap(y, m, idx):
    pv, pi = y[idx[m["V-VI"][idx]]].mean(), y[idx[m["I-II"][idx]]].mean()
    return float(np.log(pv / (1 - pv)) - np.log(pi / (1 - pi)))


def boot_p(d):
    d = d[~np.isnan(d)]
    b = len(d)
    lo, hi = (np.sum(d <= 0) + 1) / (b + 1), (np.sum(d >= 0) + 1) / (b + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("labels", "labels-orig", "clusters", "pred-a", "pred-b", "boot-a", "boot-b", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        print("DONE (already)")
        return

    dfa = build(a.labels, a.labels_orig, a.pred_a, a.clusters)
    dfb = build(a.labels, a.labels_orig, a.pred_b, a.clusters)
    if not (dfa.image_id.equals(dfb.image_id) and dfa.cluster_id.equals(dfb.cluster_id)):
        raise SystemExit("arm A and arm B row orders differ; resamples would not be shared")
    df = dfa
    ys = {"primary": df.malignant.to_numpy(int), "original": df.malignant_original.to_numpy(int)}
    M = masks_for(df)

    comp = {}
    for s, (col, kind) in SCHEMES.items():
        y = ys[kind]
        comp[s] = {g: {"images": int(M[s][g].sum()), "malignant": int(y[M[s][g]].sum()),
                       "prevalence": float(y[M[s][g]].mean())} for g in GROUPS}
    vv = {}
    for s in ("centaur", "agree"):
        sel = M[s]["V-VI"]
        tab = df.loc[sel, "tone_scale"].fillna("missing").value_counts().to_dict()
        tabm = df.loc[sel & (ys["primary"] == 1), "tone_scale"].fillna("missing").value_counts().to_dict()
        vv[s] = {"images_by_scale_group": {k: int(v) for k, v in tab.items()},
                 "malignant_by_scale_group": {k: int(v) for k, v in tabm.items()}}
    sv = M["scale"]["V-VI"]
    vv["scale_V-VI_under_centaur"] = {k: int(v) for k, v in
                                     df.loc[sv, "tone_centaur"].fillna("missing").value_counts().items()}

    rs = Resampler(df.cluster_id.to_numpy())
    all_idx = np.arange(len(df))
    lp_point = {s: logit_prev_gap(ys[SCHEMES[s][1]], M[s], all_idx) for s in NAMES}
    lp_reps = np.full((N_BOOT, len(NAMES)), np.nan)
    for b in range(N_BOOT):
        idx = rs.sample(np.random.default_rng([SEED, b]))
        for si, s in enumerate(NAMES):
            lp_reps[b, si] = logit_prev_gap(ys[SCHEMES[s][1]], M[s], idx)

    out = {"inputs_sha256": {k: sha(getattr(a, k.replace("-", "_"))) for k in
                             ("labels", "labels-orig", "clusters", "pred-a", "pred-b", "boot-a", "boot-b")},
           "n_images_common": int(len(df)), "seed": SEED, "n_boot": N_BOOT,
           "composition": comp, "v_vi_membership": vv,
           "logit_prevalence_gap": {s: lp_point[s] for s in NAMES}, "logit_prevalence_shift": {},
           "intercept_shift_minus_prevalence_shift": {}, "holm": []}
    si_s = NAMES.index("scale")
    for s in ALTS:
        d = lp_reps[:, NAMES.index(s)] - lp_reps[:, si_s]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        out["logit_prevalence_shift"][s] = {"point": lp_point[s] - lp_point["scale"], "lo": float(lo), "hi": float(hi)}

    ji = list(METRICS).index("cal_intercept")
    rows = []
    for arm, path in (("A", a.boot_a), ("B", a.boot_b)):
        st = np.load(path)
        reps = st["reps"]
        if int(st["done"]) != N_BOOT:
            raise SystemExit(f"{path} incomplete")
        res = json.loads(Path(str(path).replace(".boot.npz", ".json")).read_text())
        out["intercept_shift_minus_prevalence_shift"][arm] = {}
        for s in ALTS:
            si = NAMES.index(s)
            d_int = reps[:, si, ji] - reps[:, si_s, ji]
            d_lp = lp_reps[:, si] - lp_reps[:, si_s]
            adj = d_int - d_lp
            lo, hi = np.nanpercentile(adj, [2.5, 97.5])
            pt = res["shift_vs_primary"][s]["cal_intercept"]["point"] - out["logit_prevalence_shift"][s]["point"]
            out["intercept_shift_minus_prevalence_shift"][arm][s] = {
                "point": float(pt), "lo": float(lo), "hi": float(hi), "excludes_zero": bool(lo > 0 or hi < 0)}
            for mi, m in enumerate(METRICS):
                d = reps[:, si, mi] - reps[:, si_s, mi]
                r = res["shift_vs_primary"][s][m]
                rows.append({"arm": arm, "scheme": s, "metric": m, "point": r["point"], "lo": r["lo"],
                             "hi": r["hi"], "p_boot": boot_p(d)})
    adj = holm([r["p_boot"] for r in rows])
    for r, q in zip(rows, adj):
        r["p_holm"] = float(q)
        r["survives_holm_005"] = bool(q < 0.05)
    out["holm"] = rows
    out["done"] = True
    a.out.write_text(json.dumps(out, indent=2))
    print(json.dumps({"composition": comp, "v_vi_membership": vv, "logit_prevalence_gap": out["logit_prevalence_gap"],
                      "logit_prevalence_shift": out["logit_prevalence_shift"],
                      "intercept_minus_prev": out["intercept_shift_minus_prevalence_shift"]}, indent=1))
    for r in rows:
        print(f'{r["arm"]} {r["scheme"]:17s} {r["metric"]:14s} {r["point"]:+.4f} [{r["lo"]:+.4f},{r["hi"]:+.4f}] '
              f'p={r["p_boot"]:.4f} holm={r["p_holm"]:.4f} {"*" if r["survives_holm_005"] else ""}')
    print("DONE")


if __name__ == "__main__":
    main()
