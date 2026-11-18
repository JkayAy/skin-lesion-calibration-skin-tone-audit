"""External predictions with ONNX Runtime on CPU (deviation 3), written once.

Same inputs, preprocessing, freeze guard and output format as
predict_external.py, but runs the ONNX exports listed in onnx/manifest.json
(each checked against its stored SHA-256). Resumable: rows go to
<out>.partial.csv in chunks bounded by --max-seconds; rerun the same command
until it prints DONE. The final file is written once and never overwritten.

  python scripts/predict_external_onnx.py --dataset ddi --archives "<folder>" \
      --labels labels/ddi_labels.csv --onnx onnx --runs P4-20261118-006 ... \
      --out predictions/armA_ddi.csv --max-seconds 150
"""

import argparse
import datetime as dt
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.freeze import assert_frozen  # noqa: E402
from p4.images import INPUT_SIZE, MEAN, STD, iter_images, to_cache  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def eval_array(img):
    """Same as train.eval_tensor: centre crop 224 of the 256 cache image, ImageNet-normalised, CHW."""
    h, w = img.shape[:2]
    t, l = (h - INPUT_SIZE) // 2, (w - INPUT_SIZE) // 2
    x = img[t:t + INPUT_SIZE, l:l + INPUT_SIZE].astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ddi", "fitzpatrick17k", "pad_ufes_20", "ham10000"],
                    help="pad_ufes_20 / ham10000: internal test split only (labels file filtered to split == test)")
    ap.add_argument("--archives", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True, help="folder with the exports and manifest.json")
    ap.add_argument("--runs", nargs="+", required=True, help="run IDs, one per seed")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after this long (0 = no limit)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    t0 = time.time()

    assert_frozen(ROOT)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: external predictions are written once")
    import onnxruntime as ort

    man = json.loads((a.onnx / "manifest.json").read_text())
    by_id = {e["run_id"]: e for e in man["models"]}
    so = ort.SessionOptions()
    if a.threads:
        so.intra_op_num_threads = a.threads
    sessions = []
    for rid in a.runs:
        e = by_id.get(rid)
        if e is None or not e["parity_pass"]:
            raise SystemExit(f"{rid}: not in manifest or parity not passed")
        if sha(a.onnx / e["onnx"]) != e["onnx_sha256"]:
            raise SystemExit(f"{rid}: ONNX hash mismatch")
        sessions.append(ort.InferenceSession(str(a.onnx / e["onnx"]), so, providers=["CPUExecutionProvider"]))

    lab = pd.read_csv(a.labels, dtype={"image_id": str})
    ids = list(lab["image_id"])
    cols = [f"prob_{r}" for r in a.runs]
    part = a.out.with_name(a.out.stem + ".partial.csv")
    done = set()
    if part.exists():
        prev = pd.read_csv(part, dtype={"image_id": str})
        if list(prev.columns) != ["image_id"] + cols:
            raise SystemExit(f"{part} was written for different runs")
        done = set(prev.image_id)
    todo = set(ids) - done
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if not part.exists():
        part.write_text(",".join(["image_id"] + cols) + "\n")

    buf_ids, buf_x, n_new = [], [], 0

    def flush():
        nonlocal n_new
        if not buf_ids:
            return
        x = np.stack(buf_x).astype(np.float32)
        outs = [1 / (1 + np.exp(-s.run(None, {"input": x})[0].reshape(-1))) for s in sessions]
        with part.open("a") as f:
            for k, iid in enumerate(buf_ids):
                f.write(",".join([iid] + [repr(float(o[k])) for o in outs]) + "\n")
        n_new += len(buf_ids)
        buf_ids.clear()
        buf_x.clear()

    stopped = False
    if todo:
        for iid, im in iter_images(a.dataset, a.archives, wanted=todo):
            buf_ids.append(iid)
            buf_x.append(eval_array(to_cache(im)))
            if len(buf_ids) == a.batch:
                flush()
                if a.max_seconds and time.time() - t0 > a.max_seconds:
                    stopped = True
                    break
        flush()
    have = pd.read_csv(part, dtype={"image_id": str})
    if have.image_id.duplicated().any():
        raise SystemExit("duplicate rows in partial file")
    left = len(set(ids) - set(have.image_id))
    print(f"{a.dataset}: +{n_new} this chunk, {len(have)}/{len(ids)} done, {time.time() - t0:.0f}s", flush=True)
    if left:
        if not stopped:
            missing = sorted(set(ids) - set(have.image_id))[:5]
            raise SystemExit(f"{left} labelled images not found in archive, e.g. {missing}")
        print("CONTINUE")
        return

    out = have.set_index("image_id").loc[ids].reset_index()
    out.to_csv(a.out, index=False)
    meta = {"dataset": a.dataset, "runs": a.runs, "n": len(ids), "engine": "onnxruntime (deviation 3)",
            "labels_sha256": sha(a.labels), "predictions_sha256": sha(a.out),
            "onnx_sha256": {r: by_id[r]["onnx_sha256"] for r in a.runs},
            "onnxruntime": ort.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "device": "cpu", "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "freeze_checked": True}
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
