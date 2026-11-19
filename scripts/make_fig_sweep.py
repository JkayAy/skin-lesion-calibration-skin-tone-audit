"""Fig. 2: V-VI minus I-II sensitivity gap across operating points (threshold_sweep.json).

  python scripts/make_fig_sweep.py --sweep <F>/analysis/v2/threshold_sweep.json --out <F>/analysis/v2/outputs/fig2_sweep
Writes <out>.png (300 dpi) and <out>.pdf. Two panels (Arm A, Arm B); one line per skin-tone
labelling with its 95% bootstrap band; dashed line at 0; dotted band at +/-10 points (the
pre-registered threshold of practical interest); a marker at each arm's overall sensitivity at the
frozen validation threshold. The source file and its SHA-256 are written into the PDF metadata.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {"scale": "Scale AI", "centaur": "Centaur Labs", "agree": "Agreement-only"}
STYLE = {"scale": ("#1b4f72", "-", "o"), "centaur": ("#b9770e", "--", "s"), "agree": ("#196f3d", ":", "^")}
TITLES = {"A": "Arm A (trained on PAD-UFES-20)", "B": "Arm B (trained on HAM10000)"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    raw = a.sweep.read_bytes()
    d = json.loads(raw)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), sharey=True)
    for ax, arm in zip(axes, ("A", "B")):
        res = d["arms"][arm]
        ax.axhspan(-10, 10, color="0.93", zorder=0)
        ax.axhline(0, color="0.4", lw=0.8, ls="--", zorder=1)
        for s, (c, ls, mk) in STYLE.items():
            rows = res["schemes"][s]["sweep"]
            x = [100 * r["overall_sensitivity"] for r in rows]
            ax.plot(x, [100 * r["gap"] for r in rows], color=c, ls=ls, marker=mk, ms=3.5, lw=1.3, label=LABELS[s])
            ax.fill_between(x, [100 * r["lo"] for r in rows], [100 * r["hi"] for r in rows], color=c, alpha=0.15, lw=0)
        fz = 100 * res["frozen_threshold_overall_sensitivity"]
        ax.axvline(fz, color="0.2", lw=0.8, ls="-.")
        ax.text(fz + 0.6, 17, "frozen\nthreshold", fontsize=7, va="top")
        ax.set_title(TITLES[arm], fontsize=9)
        ax.set_xlabel("Overall sensitivity on Fitzpatrick17k (%)", fontsize=8)
        ax.set_xlim(48, 97)
        ax.set_ylim(-27, 21)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Sensitivity gap, V-VI minus I-II\n(percentage points)", fontsize=8)
    axes[1].legend(fontsize=7, loc="lower right", frameon=False)
    fig.tight_layout()
    meta = {"Title": "Fig 2 threshold sweep", "Subject": f"source {a.sweep.name} sha256 {hashlib.sha256(raw).hexdigest()}"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix(".png"), dpi=300)
    fig.savefig(a.out.with_suffix(".pdf"), metadata=meta)
    print("written", a.out.with_suffix(".png"), a.out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
