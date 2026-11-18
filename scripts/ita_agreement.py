"""Agreement between ITA groups and the human tone labels (deviation 6 gate),
and the labels file with a tone_ita column for scripts/analyse.py.

  python scripts/ita_agreement.py --labels labels/fitzpatrick17k_labels.csv --ita labels/ita_fitzpatrick17k.csv \
      --human-col tone_scale --out-labels labels/fitzpatrick17k_labels_ita.csv --out-json analysis/ita_agreement_f17k.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["I-II", "III-IV", "V-VI"]
GATE = 0.40          # linear-weighted kappa; below this ITA tone gaps are reported as uninformative


def kappa(a, b, weights=None):
    k = len(ORDER)
    m = np.zeros((k, k))
    for x, y in zip(a, b):
        m[ORDER.index(x), ORDER.index(y)] += 1
    n = m.sum()
    w = np.ones((k, k)) - np.eye(k) if weights is None else np.abs(np.subtract.outer(range(k), range(k))) / (k - 1)
    exp = np.outer(m.sum(1), m.sum(0)) / n
    return float(1 - (w * m).sum() / (w * exp).sum()), m


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("labels", "ita", "out-labels", "out-json"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--human-col", required=True)
    a = ap.parse_args(argv)
    lab = pd.read_csv(a.labels, dtype={"image_id": str})
    ita = pd.read_csv(a.ita, dtype={"image_id": str})[["image_id", "ita", "n_skin", "tone_ita"]]
    df = lab.merge(ita, on="image_id", how="left")
    assert len(df) == len(lab)
    df.to_csv(a.out_labels, index=False)
    both = df.dropna(subset=[a.human_col, "tone_ita"])
    both = both[both[a.human_col].isin(ORDER)]
    ku, m = kappa(both[a.human_col], both.tone_ita)
    kw, _ = kappa(both[a.human_col], both.tone_ita, weights="linear")
    out = {"human_col": a.human_col, "n_images": int(len(df)), "ita_excluded_too_few_skin_pixels": int(df.ita.isna().sum()),
           "n_compared": int(len(both)), "kappa_unweighted": ku, "kappa_linear_weighted": kw, "gate": GATE,
           "gate_passed": kw >= GATE, "exact_agreement": float(np.trace(m) / m.sum()),
           "confusion_rows_human_cols_ita": {ORDER[i]: {ORDER[j]: int(m[i, j]) for j in range(3)} for i in range(3)},
           "ita_group_counts": df.tone_ita.value_counts(dropna=False).to_dict()}
    out["ita_group_counts"] = {str(k): int(v) for k, v in out["ita_group_counts"].items()}
    a.out_json.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
