"""Write a file manifest (path, SHA-256, size) for one dataset, plus its register entry.

Usage:
  python scripts/make_manifest.py --dataset ddi --root /data/ddi --out manifests/ddi.csv
  python scripts/make_manifest.py --dataset fitzpatrick17k --root /data/f17k --metadata fitzpatrick17k.csv

Data never enters the repo; only manifests do.
"""

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4.provenance import log_step, sha256_file  # noqa: E402
from p4.register import DATASETS  # noqa: E402

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--root", type=Path, help="folder of images (optional before images are downloaded)")
    ap.add_argument("--metadata", type=Path, nargs="*", default=[], help="metadata CSV(s) to hash")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    out = a.out or Path("manifests") / f"{a.dataset}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in a.metadata:
        rows.append({"kind": "metadata", "relpath": m.name, "sha256": sha256_file(m), "bytes": m.stat().st_size})
    if a.root:
        for p in sorted(a.root.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXT:
                rows.append({"kind": "image", "relpath": str(p.relative_to(a.root)),
                             "sha256": sha256_file(p), "bytes": p.stat().st_size})

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "relpath", "sha256", "bytes"])
        w.writeheader()
        w.writerows(rows)

    reg = dict(DATASETS[a.dataset], dataset=a.dataset,
               access_date=dt.date.today().isoformat(), manifest=str(out), n_files=len(rows))
    out.with_suffix(".register.json").write_text(json.dumps(reg, indent=2, sort_keys=True))
    log_step("make_manifest", a.dataset, 0, len(rows), "hash all source files before any use",
             inputs={"root": str(a.root) if a.root else None, "metadata": [str(m) for m in a.metadata]})
    print(f"{a.dataset}: {len(rows)} files -> {out}")


if __name__ == "__main__":
    main()
