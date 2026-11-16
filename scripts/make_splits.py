"""Make grouped 70/15/15 splits for a training dataset.

Usage:
  python scripts/make_splits.py --labels labels/pad_labels.csv --group patient_id --nested lesion_id --out splits/pad_splits.csv
  (PAD lesion_id in the labels file is already patient_id + raw lesion_id.)
  python scripts/make_splits.py --labels labels/ham10000_labels.csv --group lesion_id --out splits/ham10000_splits.csv

External sets (DDI, Fitzpatrick17k) are test-only and never split.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4.provenance import log_step, sha256_file  # noqa: E402
from p4.splits import check_split, grouped_split  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--group", required=True)
    ap.add_argument("--nested", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    df = pd.read_csv(a.labels, dtype={a.group: str, **{c: str for c in a.nested}})
    out = grouped_split(df, a.group, seed=a.seed)
    check_split(out, a.group, a.nested)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)

    summary = out.groupby("split").agg(images=("image_id", "size"), groups=(a.group, "nunique"),
                                       malignant_images=("malignant", "sum"))
    log_step("make_splits", a.labels.stem, len(df), len(out),
             f"grouped by {a.group}, stratified 70/15/15, seed {a.seed}",
             inputs={"labels_sha256": sha256_file(a.labels)},
             extra={"summary": summary.reset_index().to_dict(orient="records")})
    print(summary)


if __name__ == "__main__":
    main()
