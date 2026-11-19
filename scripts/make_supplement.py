"""Supplementary tables S3-S11 and Fig. S4, straight from logged files (no number typed by hand).

  python scripts/make_supplement.py --data "<data folder>" --out "<data folder>/analysis/supplement"

Reads analysis/v2 (pre-registered clustering, PRC), analysis/v3_merged (merged clustering, MC,
deviation 8), analysis/power_*.json, analysis/v3_ham_leak, ext_abhishek/ham_dup_pairs.csv,
predictions/, and labels/ + splits/ in this repository. Every table records its source files,
their SHA-256 prefixes and the git commit.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_outputs import GROUPS, LABELS, ci, write  # noqa: E402

TAGS = ("scale", "centaur", "agree", "scale_origlabels")
KEYS = [("raw:auroc", "AUROC", 3, False), ("raw:sens090", "Sens. @0.90 thr (%)", 1, True),
        ("raw:spec090", "Spec. @0.90 thr (%)", 1, True), ("raw:cal_slope", "Cal. slope", 3, False),
        ("raw:cal_intercept", "Cal. intercept", 3, False), ("raw:ece", "ECE", 3, False),
        ("raw:brier", "Brier", 3, False)]


def load(p):
    d = json.loads(Path(p).read_text())
    if not d.get("done"):
        raise SystemExit(f"{p} is not finished")
    return d


def diff(x, k, pct=False, d=3):
    v = x[k]
    f = (lambda z: f"{100 * z:+.1f}") if pct else (lambda z: f"{z:+.{d}f}")
    return f"{f(v['point'])} [{f(v['lo'])}, {f(v['hi'])}]" + (" *" if v["excludes_zero"] else "")


def group_rows(res, arm, label):
    rows = []
    for g in GROUPS:
        G = res["groups"][g]
        m = G["metrics"]
        r = {"Arm": arm, "Labels": label, "Group": g, "n": G["n"], "Malignant": G["positives"],
             "Prevalence": f"{G['prevalence']:.3f}"}
        r.update({name: ci(m, k, d, pct) for k, name, d, pct in KEYS if k in m})
        r["Flags"] = "; ".join(f for f, on in (("<50 positives", G["flag_unreliable_lt50_positives"]),
                                                ("AUROC<0.60", G["flag_calibration_uninformative_auroc_lt060"])) if on)
        rows.append(r)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    V2, MC, AN = a.data / "analysis" / "v2", a.data / "analysis" / "v3_merged", a.data / "analysis"
    out = a.out

    # S3 / S5: metrics by group, every labelling, both arms; PRC (S3, plus DDI) and MC (S5)
    for name, D, extra in (("S3_groups_PRC", V2, True), ("S5_groups_MC", MC, False)):
        rows, src = [], []
        for arm in "AB":
            for t in TAGS:
                p = D / f"results_arm{arm}_fitzpatrick17k_{t}.json"
                rows += group_rows(load(p), arm, f"Fitzpatrick17k, {LABELS[t]}")
                src.append(p)
            if extra:
                p = D / f"results_arm{arm}_ddi_tone.json"
                rows += group_rows(load(p), arm, "DDI")
                src.append(p)
        title = {"S3_groups_PRC": "Table S3. Metrics by Fitzpatrick group, pre-registered clustering (mean of 5 seeds)",
                 "S5_groups_MC": "Table S5. Metrics by Fitzpatrick group, merged duplicate clusters (deviation 8)"}[name]
        write(pd.DataFrame(rows), out / name, title, src, commit,
              "Raw scores; 95% cluster bootstrap intervals (2,000 resamples). Groups with <50 malignant flagged unreliable.")

    # S4 / S6: V-VI minus I-II differences (including 0.95 threshold), PRC and MC
    for name, D, extra in (("S4_differences_PRC", V2, True), ("S6_differences_MC", MC, False)):
        rows, src = [], []
        for arm in "AB":
            for t in TAGS + (("tone",) if extra else ()):
                p = D / (f"results_arm{arm}_ddi_tone.json" if t == "tone" else f"results_arm{arm}_fitzpatrick17k_{t}.json")
                x = load(p)["differences"]["V-VI minus I-II"]
                src.append(p)
                rows.append({"Arm": arm, "Labels": "DDI" if t == "tone" else f"Fitzpatrick17k, {LABELS[t]}",
                             "Sens. @0.90 (points)": diff(x, "raw:sens090", True),
                             "Spec. @0.90 (points)": diff(x, "raw:spec090", True),
                             "Sens. @0.95 (points)": diff(x, "raw:sens095", True),
                             "Spec. @0.95 (points)": diff(x, "raw:spec095", True),
                             "AUROC": diff(x, "raw:auroc"), "Cal. slope": diff(x, "raw:cal_slope"),
                             "Cal. intercept": diff(x, "raw:cal_intercept"), "ECE": diff(x, "raw:ece"),
                             "Slope after temperature": diff(x, "temperature:cal_slope"),
                             "ECE after isotonic": diff(x, "isotonic:ece")})
        title = {"S4_differences_PRC": "Table S4. V-VI minus I-II differences, pre-registered clustering",
                 "S6_differences_MC": "Table S6. V-VI minus I-II differences, merged duplicate clusters"}[name]
        write(pd.DataFrame(rows), out / name, title, src, commit,
              "* 95% interval excludes zero. Thresholds frozen on validation at sensitivity 0.90 (primary) and 0.95 (pre-registered sensitivity analysis).")

    # S7 / S8: H3 shifts with Holm, composition, prevalence decomposition
    rows7, rows8, src = [], [], []
    for clus, D in (("PRC", V2), ("MC", MC)):
        f = load(D / "h3_followup.json")
        src.append(D / "h3_followup.json")
        for r in f["holm"]:
            pct = r["metric"] == "sens090"
            k = (lambda z: f"{100 * z:+.1f}") if pct else (lambda z: f"{z:+.3f}")
            rows7.append({"Clustering": clus, "Arm": r["arm"], "Labelling vs Scale AI": LABELS[r["scheme"]],
                          "Metric": r["metric"], "Shift": f"{k(r['point'])} [{k(r['lo'])}, {k(r['hi'])}]",
                          "Bootstrap p": f"{r['p_boot']:.3f}", "Holm p": f"{r['p_holm']:.3f}",
                          "Survives Holm": "yes" if r["survives_holm_005"] else "no"})
        for s, comp in f["composition"].items():
            row = {"Clustering": clus, "Labelling": LABELS[s]}
            for g in GROUPS:
                row[f"{g} n / malignant / prev"] = f"{comp[g]['images']} / {comp[g]['malignant']} / {comp[g]['prevalence']:.3f}"
            row["logit-prevalence gap (V-VI minus I-II)"] = f"{f['logit_prevalence_gap'][s]:+.3f}"
            if s in f["logit_prevalence_shift"]:
                v = f["logit_prevalence_shift"][s]
                row["shift vs Scale AI"] = f"{v['point']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"
                for arm in "AB":
                    w = f["intercept_shift_minus_prevalence_shift"][arm][s]
                    row[f"Arm {arm} intercept shift minus prevalence shift"] = f"{w['point']:+.3f} [{w['lo']:+.3f}, {w['hi']:+.3f}]"
            rows8.append(row)
    write(pd.DataFrame(rows7), out / "S7_h3_shifts_holm", "Table S7. H3 paired shifts relative to Scale AI, Holm-adjusted across 24 shifts",
          src, commit, "Paired cluster bootstrap, 2,000 resamples (seed 20261120) on images common to all labellings. Sensitivity in points.")
    write(pd.DataFrame(rows8), out / "S8_composition_prevalence", "Table S8. Group composition, prevalence and the prevalence decomposition of intercept shifts",
          src, commit, "Common images after the conflicting-tone rule for each labelling.")

    # S9: threshold sweep
    rows, src = [], []
    for clus, D in (("PRC", V2), ("MC", MC)):
        f = load(D / "threshold_sweep.json")
        src.append(D / "threshold_sweep.json")
        for arm in "AB":
            for s, v in f["arms"][arm]["schemes"].items():
                for r in v["sweep"]:
                    rows.append({"Clustering": clus, "Arm": arm, "Labels": LABELS[s],
                                 "Overall sensitivity": f"{r['overall_sensitivity']:.2f}",
                                 "Gap (points)": f"{100 * r['gap']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"})
    write(pd.DataFrame(rows), out / "S9_threshold_sweep", "Table S9. V-VI minus I-II sensitivity gap across oracle operating points",
          src, commit, "Thresholds set on the test set per seed (oracle); 1,000-resample cluster bootstrap. Exploratory.")

    # S10: detectability simulation
    rows, src = [], []
    for clus, files in (("PRC", sorted(AN.glob("power_*.json"))), ("MC", sorted(MC.glob("power_*.json")))):
        for p in files:
            d = load(p)
            src.append(p)
            for gap, c in sorted(d["counts"].items(), key=lambda kv: float(kv[0])):
                exc, feas, n = (c[0], c[1], c[1]) if len(c) == 2 else c   # 2-element entries predate deviation 5
                frac = feas / n if n else float("nan")
                rows.append({"Clustering": clus, "File": p.stem.replace("power_", ""), "Gap d (points)": gap,
                             "Intervals excluding 0": exc, "Feasible": feas, "Run": n,
                             "Power": f"{exc / feas:.3f}" if feas and frac >= 0.95 else "not estimable",
                             "Smallest gap with 80% power": d.get("smallest_gap_with_80pct_power")})
    write(pd.DataFrame(rows), out / "S10_detectability", "Table S10. Detectability simulation counts", src, commit,
          "1,000 replicates x 1,000 inner bootstrap resamples; d = 0 gives the false-positive rate. Power not estimable below 95% feasibility (deviation 5).")

    # S11: HAM10000 duplicate pairs listed by Abhishek et al. and their placement
    txt = (a.data / "ext_abhishek" / "ham_dup_pairs.csv").read_text()
    pairs = re.findall(r"([0-9.]+),(ISIC_\d+)\.jpg,(ISIC_\d+)\.jpg", txt)
    sp = pd.read_csv(ROOT / "splits" / "ham10000_splits.csv")
    lab = pd.read_csv(ROOT / "labels" / "ham10000_labels.csv")
    spl, les, dx = dict(zip(sp.image_id, sp.split)), dict(zip(lab.image_id, lab.lesion_id)), dict(zip(lab.image_id, lab.diagnosis))
    rows = [{"Image 1": i, "Image 2": j, "Similarity": f"{float(m):.3f}", "Split 1": spl.get(i, "excluded"),
             "Split 2": spl.get(j, "excluded"), "Same lesion ID": les.get(i) == les.get(j),
             "Diagnosis": f"{dx.get(i)} / {dx.get(j)}"} for m, i, j in pairs]
    leak = a.data / "analysis" / "v3_ham_leak" / "results_armB_ham_internal_test_dedup.json"
    write(pd.DataFrame(rows), out / "S11_ham_duplicates", "Table S11. HAM10000 duplicate pairs (Abhishek et al.) and their placement in our splits",
          [a.data / "ext_abhishek" / "ham_dup_pairs.csv", ROOT / "splits" / "ham10000_splits.csv", leak], commit,
          "Internal-test metrics without the 6 test images that have a copy in training or validation: analysis/v3_ham_leak.")

    # Fig. S4: score distributions, Arm A, Fitzpatrick17k, Scale AI labels (PRC conflicting-tone rule)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pred = pd.read_csv(a.data / "predictions" / "armA_fitzpatrick17k.csv", dtype={"image_id": str})
    lab = pd.read_csv(ROOT / "labels" / "fitzpatrick17k_labels.csv", dtype={"image_id": str})
    cl = pd.read_csv(a.data / "dedupe_f17k" / "f17k_clusters.csv", dtype=str)
    df = lab.merge(pred, on="image_id").merge(cl, on="image_id", how="left")
    df["cluster_id"] = df["cluster_id"].fillna(df["image_id"])
    nt = df.dropna(subset=["tone_scale"]).groupby("cluster_id")["tone_scale"].nunique()
    df = df[~df.cluster_id.isin(set(nt[nt > 1].index))]
    P = df[[c for c in df.columns if c.startswith("prob_")]].to_numpy(float).clip(1e-6, 1 - 1e-6)
    df["score"] = np.log(P / (1 - P)).mean(1)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8), sharey=True)
    summ = []
    for ax, (y, name) in zip(axes, ((1, "Malignant"), (0, "Non-malignant"))):
        for g, c in (("I-II", "#1b4f72"), ("V-VI", "#b03a2e")):
            s = np.sort(df.loc[(df.tone_scale == g) & (df.malignant == y), "score"].to_numpy())
            ax.step(s, np.arange(1, len(s) + 1) / len(s), where="post", color=c, label=f"{g} (n={len(s)})")
            summ.append({"Outcome": name, "Group": g, "n": len(s), "Median seed-mean logit": f"{np.median(s):+.2f}"})
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Seed-mean score (logit)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    axes[0].set_ylabel("Cumulative fraction", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figS4_scores_armA_f17k.png", dpi=300)
    fig.savefig(out / "figS4_scores_armA_f17k.pdf")
    write(pd.DataFrame(summ), out / "figS4_scores_summary", "Fig. S4 summary. Score distributions by group, Arm A, Fitzpatrick17k (Scale AI)",
          [a.data / "predictions" / "armA_fitzpatrick17k.csv", ROOT / "labels" / "fitzpatrick17k_labels.csv",
           a.data / "dedupe_f17k" / "f17k_clusters.csv"], commit, "Empirical CDFs of the mean over 5 seeds of the logit score.")
    print("written to", out)


if __name__ == "__main__":
    main()
