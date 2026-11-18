"""Write the internal-test labels file (split == test) for PAD-UFES-20 or HAM10000.

  python scripts/test_labels.py --labels labels/pad_labels.csv --splits splits/pad_splits.csv --out labels/pad_test.csv
"""

import argparse
from pathlib import Path

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    lab = pd.read_csv(a.labels, dtype=str)
    sp = pd.read_csv(a.splits, dtype=str)[["image_id", "split"]]
    t = lab.merge(sp, on="image_id", how="inner")
    t = t[t.split == "test"].drop(columns="split")
    t.to_csv(a.out, index=False)
    print(f"{len(t)} test images written to {a.out}")


if __name__ == "__main__":
    main()
