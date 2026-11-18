"""Build the image cache for a training dataset: one uint8 array (N,256,256,3)
plus an index CSV, in the order of the labels file. Images are decoded once.

  python scripts/build_cache.py --dataset pad_ufes_20 --archives "<folder>" \
      --labels labels/pad_labels.csv --out cache/pad_ufes_20

Used for the training sets (PAD-UFES-20, HAM10000). External test sets are
never cached on the training machine; predict_external.py reads them directly
on the author's machine (deviation 2).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4.images import CACHE_SIZE, iter_images, to_cache  # noqa: E402
from p4.provenance import log_step, sha256_file  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["pad_ufes_20", "ham10000"])
    ap.add_argument("--archives", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    lab = pd.read_csv(a.labels, dtype={"image_id": str})
    ids = list(lab["image_id"])
    pos = {k: i for i, k in enumerate(ids)}
    arr = np.zeros((len(ids), CACHE_SIZE, CACHE_SIZE, 3), np.uint8)
    seen = np.zeros(len(ids), bool)
    for iid, im in iter_images(a.dataset, a.archives, wanted=set(ids)):
        arr[pos[iid]] = to_cache(im)
        seen[pos[iid]] = True
    if not seen.all():
        missing = [ids[i] for i in np.flatnonzero(~seen)[:5]]
        raise SystemExit(f"{(~seen).sum()} labelled images not found in archives, e.g. {missing}")
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "images.npy", arr)
    lab[["image_id"]].to_csv(a.out / "index.csv", index=False)
    info = {"dataset": a.dataset, "n": len(ids), "shape": list(arr.shape),
            "preprocess": f"RGB, short side {CACHE_SIZE} bicubic, centre crop {CACHE_SIZE}",
            "labels_sha256": sha256_file(a.labels),
            "array_sha256": hashlib.sha256(arr.tobytes()).hexdigest()}
    (a.out / "cache_info.json").write_text(json.dumps(info, indent=2))
    log_step("build_cache", a.dataset, len(ids), len(ids), "decode once, fixed resize/crop", extra=info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
