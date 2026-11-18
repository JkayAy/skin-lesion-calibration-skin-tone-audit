"""Export final checkpoints to ONNX for CPU inference on the author's machine
(deviation 3), with a parity check against PyTorch.

  python scripts/export_onnx.py --runs <run dirs...> --out onnx/

For each run: checks best.pt against the hash in log.json, refuses smoke runs,
exports opset 17 with a dynamic batch axis, then compares sigmoid outputs of
PyTorch and ONNX Runtime on fixed-seed inputs. Writes onnx/manifest.json with
hashes, versions and the parity result. Fails if any |dp| > tolerance.
"""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.images import INPUT_SIZE, MEAN, STD  # noqa: E402

TOL = 1e-4          # max absolute difference in predicted probability


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parity_inputs(n=48, seed=20261118):
    """Fixed-seed inputs in the model's input space: uniform-noise images,
    flat colours and smooth gradients, normalised like real images."""
    rng = np.random.default_rng(seed)
    u = rng.random((n // 3, INPUT_SIZE, INPUT_SIZE, 3), dtype=np.float32)
    flat = np.broadcast_to(rng.random((n // 3, 1, 1, 3), dtype=np.float32), u.shape).copy()
    g = np.linspace(0, 1, INPUT_SIZE, dtype=np.float32)
    grad = np.stack([np.stack([np.meshgrid(g, g)[i % 2] * w for w in rng.random(3)]).transpose(1, 2, 0)
                     for i in range(n - 2 * (n // 3))]).astype(np.float32)
    x = np.concatenate([u, flat, grad])
    return ((x - MEAN) / STD).transpose(0, 3, 1, 2).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    import onnx
    import onnxruntime as ort
    import timm

    torch.manual_seed(0)
    a.out.mkdir(parents=True, exist_ok=True)
    x = parity_inputs()
    entries = []
    for r in a.runs:
        log = json.loads((r / "log.json").read_text())
        if log.get("smoke_or_timing_only_not_reportable"):
            raise SystemExit(f"{r}: smoke/timing run, not exportable")
        if sha(r / "best.pt") != log["best_pt_sha256"]:
            raise SystemExit(f"{r}: checkpoint hash mismatch")
        m = timm.create_model(log["backbone"], pretrained=False, num_classes=1)
        m.load_state_dict(torch.load(r / "best.pt", map_location="cpu"))
        m.eval()
        dst = a.out / f"{log['run_id']}.onnx"
        if dst.exists():
            raise SystemExit(f"{dst} exists: exports are written once")
        torch.onnx.export(m, torch.from_numpy(x[:2]), dst, opset_version=17, dynamo=False,
                          input_names=["input"], output_names=["logit"],
                          dynamic_axes={"input": {0: "batch"}, "logit": {0: "batch"}})
        onnx.checker.check_model(str(dst))
        with torch.no_grad():
            pt = torch.sigmoid(m(torch.from_numpy(x)).squeeze(1)).numpy()
        sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
        ox = 1 / (1 + np.exp(-sess.run(None, {"input": x})[0].squeeze(1)))
        diff = float(np.abs(pt - ox).max())
        e = {"run_id": log["run_id"], "arm": log["arm"], "seed": log["seed"], "lr": log["lr"], "aug": log["aug"],
             "best_pt_sha256": log["best_pt_sha256"], "onnx": dst.name, "onnx_sha256": sha(dst),
             "parity_n": int(len(x)), "parity_max_abs_prob_diff": diff, "parity_pass": diff <= TOL,
             "prob_range_on_parity_inputs": [float(pt.min()), float(pt.max())]}
        print(json.dumps(e), flush=True)
        if not e["parity_pass"]:
            raise SystemExit(f"{log['run_id']}: parity failed ({diff:.2e} > {TOL})")
        entries.append(e)
    manifest = {"tolerance": TOL, "opset": 17, "torch": torch.__version__, "timm": timm.__version__,
                "onnx": onnx.__version__, "onnxruntime": ort.__version__, "python": platform.python_version(),
                "parity_inputs": "fixed seed 20261118: noise, flat colours, gradients, ImageNet-normalised",
                "models": entries}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
