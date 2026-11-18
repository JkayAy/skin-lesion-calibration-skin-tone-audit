"""End-to-end smoke test on synthetic images: cache -> train (tiny model, 1 epoch)
-> external predictions. No study data. Marked slow (needs torch and timm)."""

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
torch = pytest.importorskip("torch")
pytest.importorskip("timm")


def _png(seed, w, h):
    from PIL import Image
    rng = np.random.default_rng(seed)
    b = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(b, "PNG")
    return b.getvalue()


@pytest.mark.slow
def test_cache_train_predict(tmp_path):
    sys.path.insert(0, str(ROOT))
    from p4.images import CACHE_SIZE, iter_images, to_cache
    # synthetic "DDI-like" archive with odd sizes
    arch = tmp_path / "arch"
    arch.mkdir()
    ids = [f"{i:06d}.png" for i in range(40)]
    with zipfile.ZipFile(arch / "Files_files.zip", "w") as z:
        for i, n in enumerate(ids):
            z.writestr(n, _png(i, 300 + i, 260))
    got = dict(iter_images("ddi", arch))
    assert set(got) == set(ids)
    assert to_cache(got[ids[3]]).shape == (CACHE_SIZE, CACHE_SIZE, 3)

    # cache + splits for training
    cache = tmp_path / "cache"
    cache.mkdir()
    np.save(cache / "images.npy", np.stack([to_cache(got[n]) for n in ids]))
    pd.DataFrame({"image_id": ids}).to_csv(cache / "index.csv", index=False)
    y = np.arange(40) % 2
    split = ["train"] * 28 + ["val"] * 12
    pd.DataFrame({"image_id": ids, "malignant": y, "split": split}).to_csv(tmp_path / "splits.csv", index=False)

    runs = tmp_path / "runs"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train.py"), "--arm", "A", "--cache", str(cache),
                        "--splits", str(tmp_path / "splits.csv"), "--lr", "1e-4", "--aug", "strong", "--seed", "0",
                        "--out", str(runs), "--max-epochs", "1", "--backbone", "resnet10t"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rdir = next(runs.iterdir())
    log = json.loads((rdir / "log.json").read_text())
    assert log["smoke_or_timing_only_not_reportable"] is True
    assert (rdir / "val_predictions.csv").exists()

    # grid guard
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train.py"), "--arm", "A", "--cache", str(cache),
                        "--splits", str(tmp_path / "splits.csv"), "--lr", "5e-4", "--aug", "weak", "--seed", "0",
                        "--out", str(runs), "--max-epochs", "1", "--backbone", "resnet10t"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "fixed grid" in r.stderr + r.stdout

    # external predictions: blocked for smoke runs unless the hidden test flag is set
    lab = tmp_path / "ddi_labels.csv"
    pd.DataFrame({"image_id": ids, "malignant": y}).to_csv(lab, index=False)
    out = tmp_path / "pred.csv"
    cmd = [sys.executable, str(ROOT / "scripts/predict_external.py"), "--dataset", "ddi", "--archives", str(arch),
           "--labels", str(lab), "--runs", str(rdir), "--out", str(out), "--skip-freeze-check"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    pred = pd.read_csv(out, dtype={"image_id": str})
    assert len(pred) == 40 and pred.filter(like="prob_").notna().all().all()
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "written once" in r.stderr + r.stdout   # no overwrite
