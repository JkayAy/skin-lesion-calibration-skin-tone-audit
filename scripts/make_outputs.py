"""Tables and figures straight from logged results (analysis plan section 10).

  python scripts/make_outputs.py --data "<data folder>" --out "<data folder>/analysis/v2/outputs"

Reads analysis/v2/results_*.json (main analysis), analysis/power_*.json
(simulation), predictions/ and labels/ (reliability diagrams only). Every table
and figure records its source files, their SHA-256 and the git commit.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GROUPS = ("I-II", "III-IV", "V-VI")
LABELS = {"scale": "Scale AI", "centaur": "Centaur", "agree": "Agreement-only",
          "scale_origlabels": "Scale AI, original AK labelling", "tone": "DDI", "overall": "overall"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


def ci(m, k, d=3, pct=False):
    v = m[k]
    f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.{d}f}")
    return f"{f(v['point'])} [{f(v['lo'])}, {f(v['hi'])}]"


def write(df, path, title, sources, commit, note=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    lines = [f"# {title}", "", head, sep, *body, ""]
    if note:
        lines += [note, ""]
    lines += [f"Source: {', '.join(f'{Path(s).name} ({sha(s)})' for s in sources)}; code commit {commit}."]
    path.with_suffix(".md").write_text("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    R = a.data / "analysis" / "v2"
    res = {p.stem[len("results_"):]: json.loads(p.read_text()) for p in sorted(R.glob("results_*.json"))}
    if any(not v.get("done") for v in res.values()):
        raise SystemExit("an analysis is not finished")
    a.out.mkdir(parents=True, exist_ok=True)

    # Table 1: transfer, overall per arm and test set
    rows, src = [], []
    order = [("A", "pad_internal_test_overall", "PAD-UFES-20 internal test"),
             ("A", "fitzpatrick17k_scale", "Fitzpatrick17k"), ("A", "ddi_tone", "DDI"),
             ("B", "ham_internal_test_overall", "HAM10000 internal test"),
             ("B", "fitzpatrick17k_scale", "Fitzpatrick17k"), ("B", "ddi_tone", "DDI")]
    for arm, key, name in order:
        o = res[f"arm{arm}_{key}"]
        g = o["groups"]["overall"]
        m = g["metrics"]
        src.append(R / f"results_arm{arm}_{key}.json")
        rows.append({"Arm": arm, "Test set": name, "n": g["n"], "Malignant": g["positives"],
                     "Prevalence": f"{g['prevalence']:.3f}", "AUROC": ci(m, "raw:auroc"),
                     "Sensitivity @0.90 thr (%)": ci(m, "raw:sens090", pct=True),
                     "Specificity (%)": ci(m, "raw:spec090", pct=True),
                     "Cal. slope": ci(m, "raw:cal_slope", 2), "Cal. intercept": ci(m, "raw:cal_intercept", 2),
                     "ECE": ci(m, "raw:ece"), "Brier": ci(m, "raw:brier"),
                     "AUROC < 0.60 (calibration uninformative)": "yes" if g["flag_calibration_uninformative_auroc_lt060"] else "no"})
    write(pd.DataFrame(rows), a.out / "table1_transfer", "Table 1. Internal and external performance (raw scores; mean of 5 seeds)",
          src, commit, "Intervals: 2,000-resample cluster bootstrap, 95% percentile (patient for PAD-UFES-20, lesion for "
          "HAM10000, near-duplicate cluster for Fitzpatrick17k and DDI). Threshold frozen on validation at sensitivity 0.90. "
          "ECE percentile intervals can exclude the point estimate because ECE is biased upward under resampling.")

    # Table 2: per tone group, primary and replication, raw and recalibrated
    rows, src = [], []
    for arm in "AB":
        for key, name in (("fitzpatrick17k_scale", "Fitzpatrick17k (Scale AI)"), ("ddi_tone", "DDI")):
            o = res[f"arm{arm}_{key}"]
            src.append(R / f"results_arm{arm}_{key}.json")
            for g in GROUPS:
                gg = o["groups"][g]
                m = gg["metrics"]
                flag = []
                if gg["flag_unreliable_lt50_positives"]:
                    flag.append("<50 positives")
                if gg["flag_calibration_uninformative_auroc_lt060"]:
                    flag.append("AUROC<0.60")
                rows.append({"Arm": arm, "Test set": name, "Tone group": g, "n": gg["n"], "Malignant": gg["positives"],
                             "Prevalence": f"{gg['prevalence']:.3f}", "AUROC": ci(m, "raw:auroc"),
                             "Sensitivity (%)": ci(m, "raw:sens090", pct=True),
                             "Cal. slope": ci(m, "raw:cal_slope", 2), "Cal. intercept": ci(m, "raw:cal_intercept", 2),
                             "ECE": ci(m, "raw:ece"), "Slope after temperature": ci(m, "temperature:cal_slope", 2),
                             "ECE after isotonic": ci(m, "isotonic:ece"), "Flags": "; ".join(flag)})
    write(pd.DataFrame(rows), a.out / "table2_groups", "Table 2. Performance by Fitzpatrick group (mean of 5 seeds)", src, commit,
          "Groups with fewer than 50 malignant cases are flagged unreliable and no conclusion is drawn from them "
          "(analysis plan section 7). Recalibration maps fitted on validation data only.")

    # Table 3: H1/H2 differences and H3 label sensitivity
    rows, src = [], []
    keys = [("raw:sens090", "Sensitivity (points)", True), ("raw:cal_slope", "Cal. slope", False),
            ("raw:cal_intercept", "Cal. intercept", False), ("raw:ece", "ECE", False),
            ("temperature:cal_slope", "Slope after temperature", False), ("isotonic:ece", "ECE after isotonic", False)]
    for arm in "AB":
        for tag in ("scale", "centaur", "agree", "scale_origlabels"):
            k = f"arm{arm}_fitzpatrick17k_{tag}"
            o = res[k]
            src.append(R / f"results_{k}.json")
            d = o["differences"]["V-VI minus I-II"]
            row = {"Arm": arm, "Test set": "Fitzpatrick17k", "Tone labels": LABELS[tag],
                   "V-VI malignant": o["groups"]["V-VI"]["positives"], "I-II malignant": o["groups"]["I-II"]["positives"]}
            for kk, nm, pct in keys:
                v = d[kk]
                s = 100 if pct else 1
                row[nm] = f"{s * v['point']:+.{1 if pct else 3}f} [{s * v['lo']:+.{1 if pct else 3}f}, {s * v['hi']:+.{1 if pct else 3}f}]" + (" *" if v["excludes_zero"] else "")
            rows.append(row)
        o = res[f"arm{arm}_ddi_tone"]
        src.append(R / f"results_arm{arm}_ddi_tone.json")
        d = o["differences"]["V-VI minus I-II"]
        row = {"Arm": arm, "Test set": "DDI (replication; <50 positives per group)", "Tone labels": "DDI",
               "V-VI malignant": o["groups"]["V-VI"]["positives"], "I-II malignant": o["groups"]["I-II"]["positives"]}
        for kk, nm, pct in keys:
            v = d[kk]
            s = 100 if pct else 1
            row[nm] = f"{s * v['point']:+.{1 if pct else 3}f} [{s * v['lo']:+.{1 if pct else 3}f}, {s * v['hi']:+.{1 if pct else 3}f}]" + (" *" if v["excludes_zero"] else "")
        rows.append(row)
    write(pd.DataFrame(rows), a.out / "table3_differences",
          "Table 3. V-VI minus I-II differences (H1, H2) and label-source sensitivity (H3)", src, commit,
          "* 95% interval excludes zero. Primary: Arm A, Fitzpatrick17k, Scale AI. Unpaired cluster bootstrap within each group. "
          "Pre-registered relevance thresholds: 10 points for sensitivity, 0.2 for slope.")

    # Table 4: detectability simulation
    rows, src = [], []
    for p in sorted((a.data / "analysis").glob("power_*.json")):
        s = json.loads(p.read_text())
        src.append(p)
        pw = s["power"]
        rows.append({"Arm": s["arm"], "Test set": s["dataset"],
                     **{f"d={d}": ("not estimable" if pw[str(d)] is None else f"{100 * pw[str(d)]:.1f}%") for d in s["gaps"]},
                     "Smallest gap with 80% power": s.get("smallest_gap_with_80pct_power")})
    write(pd.DataFrame(rows), a.out / "table4_detectability",
          "Table 4. Simulated power to detect a V-VI minus I-II sensitivity gap of d points", src, commit,
          "1,000 replicates x 1,000 inner bootstrap; d = 0 is the false-positive rate (target 5%). Deviations 1 and 5, clarification 4.")

    # Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fz = {r["run_id"]: r for r in json.loads((a.data / "analysis" / "frozen_validation.json").read_text())["runs"]}
    for arm, ds, labf, tone, cl in (("A", "fitzpatrick17k", "fitzpatrick17k_labels", "tone_scale", "dedupe_f17k/f17k_clusters.csv"),
                                     ("A", "ddi", "ddi_labels", "tone_group", "dedupe_ddi/ddi_clusters.csv"),
                                     ("B", "fitzpatrick17k", "fitzpatrick17k_labels", "tone_scale", "dedupe_f17k/f17k_clusters.csv")):
        pred = pd.read_csv(a.data / "predictions" / f"arm{arm}_{ds}.csv", dtype={"image_id": str})
        lab = pd.read_csv(ROOT / "labels" / f"{labf}.csv", dtype={"image_id": str})
        c = pd.read_csv(a.data / cl, dtype=str)
        df = lab.merge(pred, on="image_id").merge(c, on="image_id", how="left")
        df["cluster_id"] = df["cluster_id"].fillna(df["image_id"])
        nt = df.dropna(subset=[tone]).groupby("cluster_id")[tone].nunique()
        df = df[~df.cluster_id.isin(set(nt[nt > 1].index))]
        runs = [col[5:] for col in pred.columns if col.startswith("prob_")]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
        for ax, ver in zip(axes, ("raw", "temperature")):
            ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--")
            for g, col in zip(GROUPS, ("#4C72B0", "#55A868", "#C44E52")):
                sub = df[df[tone] == g]
                y = sub.malignant.to_numpy(float)
                xs, ys = [], []
                for r in runs:
                    p = sub[f"prob_{r}"].to_numpy(float)
                    if ver == "temperature":
                        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
                        p = 1 / (1 + np.exp(-z / fz[r]["temperature"]))
                    b = np.clip((p * 15).astype(int), 0, 14)
                    cnt = np.bincount(b, minlength=15)
                    with np.errstate(invalid="ignore"):
                        xs.append(np.bincount(b, p, 15) / cnt)
                        ys.append(np.bincount(b, y, 15) / cnt)
                mx, my = np.nanmean(xs, 0), np.nanmean(ys, 0)
                ok = ~np.isnan(mx)
                ax.plot(mx[ok], my[ok], "o-", ms=3, color=col, label=f"{g} (n={len(sub)}, malignant {int(y.sum())})")
            ax.set_title(f"{'Raw' if ver == 'raw' else 'Temperature-scaled'}")
            ax.set_xlabel("Mean predicted probability (15 bins)")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("Observed fraction malignant")
        axes[1].legend(fontsize=8, loc="upper left")
        fig.suptitle(f"Reliability by Fitzpatrick group: Arm {arm}, {ds} (mean of 5 seeds)", fontsize=11)
        fig.text(0.01, 0.005, f"Runs {', '.join(runs)}; commit {commit}", fontsize=6, color="0.4")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(a.out / f"fig_reliability_arm{arm}_{ds}.png", dpi=200)
        plt.close(fig)

    # Forest plot: sensitivity gap across label sources and arms
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ylab, yv = [], 0
    for arm, col in (("A", "#4C72B0"), ("B", "#C44E52")):
        for tag in ("scale", "centaur", "agree", "scale_origlabels"):
            v = res[f"arm{arm}_fitzpatrick17k_{tag}"]["differences"]["V-VI minus I-II"]["raw:sens090"]
            ax.errorbar(100 * v["point"], yv, xerr=[[100 * (v["point"] - v["lo"])], [100 * (v["hi"] - v["point"])]],
                        fmt="o", color=col, capsize=3)
            ylab.append(f"Arm {arm}: {LABELS[tag]}")
            yv += 1
    ax.axvline(0, color="0.5", lw=1)
    for x in (-10, 10):
        ax.axvline(x, color="0.8", lw=1, ls=":")
    ax.set_yticks(range(len(ylab)))
    ax.set_yticklabels(ylab, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Sensitivity, V-VI minus I-II (percentage points, 95% CI)")
    ax.set_title("Fitzpatrick17k: sensitivity gap by tone-label source", fontsize=10)
    fig.text(0.01, 0.005, f"Dotted lines: 10-point relevance threshold. Commit {commit}", fontsize=6, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(a.out / "fig_forest_sensitivity_gap.png", dpi=200)
    plt.close(fig)
    print("written:", sorted(p.name for p in a.out.iterdir()))


if __name__ == "__main__":
    main()
