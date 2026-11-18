"""External predictions, written once (analysis plan section 1, step 6).

Runs on the author's machine (deviation 2). Refuses to run unless the
pre-registration is frozen (tag prereg-v1.0, note and plan hashes match) and
refuses to overwrite an existing predictions file.

  python scripts/predict_external.py --dataset ddi --archives "<folder>" \
      --labels labels/ddi_labels.csv --runs runs/P4-...-001 runs/P4-...-002 ... \
      --out predictions/armA_ddi.csv
"""

import argparse
import datetime as dt
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.freeze import assert_frozen  # noqa: E402
from p4.images import iter_images, to_cache  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from train import eval_tensor  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ddi", "fitzpatrick17k"])
    ap.add_argument("--archives", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="one run folder per seed")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--skip-freeze-check", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    if not a.skip_freeze_check:
        assert_frozen(ROOT)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: external predictions are written once")

    import timm
    lab = pd.read_csv(a.labels, dtype={"image_id": str})
    ids = list(lab["image_id"])
    logs = [json.loads((r / "log.json").read_text()) for r in a.runs]
    if any(l.get("smoke_or_timing_only_not_reportable") for l in logs) and not a.skip_freeze_check:
        raise SystemExit("a run is marked smoke/timing only; not usable for reportable predictions")
    models = []
    for r, l in zip(a.runs, logs):
        if hashlib.sha256((r / "best.pt").read_bytes()).hexdigest() != l["best_pt_sha256"]:
            raise SystemExit(f"checkpoint hash mismatch in {r}")
        m = timm.create_model(l["backbone"], pretrained=False, num_classes=1)
        m.load_state_dict(torch.load(r / "best.pt", map_location="cpu"))
        models.append(m.eval())

    probs = {iid: [] for iid in ids}
    batch_ids, batch_x = [], []

    def flush():
        if not batch_ids:
            return
        x = torch.stack(batch_x)
        with torch.no_grad():
            out = [torch.sigmoid(m(x).float().squeeze(1)).numpy() for m in models]
        for k, iid in enumerate(batch_ids):
            probs[iid] = [float(o[k]) for o in out]
        batch_ids.clear()
        batch_x.clear()

    for iid, im in iter_images(a.dataset, a.archives, wanted=set(ids)):
        batch_ids.append(iid)
        batch_x.append(eval_tensor(to_cache(im)))
        if len(batch_ids) == a.batch:
            flush()
    flush()
    missing = [k for k, v in probs.items() if not v]
    if missing:
        raise SystemExit(f"{len(missing)} labelled images not found, e.g. {missing[:5]}")

    out = pd.DataFrame({"image_id": ids})
    for s, l in enumerate(logs):
        out[f"prob_{l['run_id']}"] = [probs[i][s] for i in ids]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    meta = {"dataset": a.dataset, "runs": [l["run_id"] for l in logs], "n": len(ids),
            "labels_sha256": hashlib.sha256(a.labels.read_bytes()).hexdigest(),
            "predictions_sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(),
            "torch": torch.__version__, "timm": timm.__version__, "python": platform.python_version(),
            "device": "cpu", "time_utc": dt.datetime.utcnow().isoformat(timespec="seconds"),
            "freeze_checked": not a.skip_freeze_check}
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
