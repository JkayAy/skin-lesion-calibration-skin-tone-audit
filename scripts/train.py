"""Train one model: one arm, one grid setting, one seed. Uses only the training
and validation splits; the internal test split and external sets are never read.

  python scripts/train.py --arm A --cache cache/pad_ufes_20 --splits splits/pad_splits.csv \
      --lr 1e-4 --aug weak --seed 0 --out runs

Writes runs/<run_id>/: best.pt (lowest validation loss), val_predictions.csv,
log.json (config, hashes, hardware, versions, per-epoch metrics, val AUROC).
"""

import argparse
import datetime as dt
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4.images import INPUT_SIZE, MEAN, STD  # noqa: E402
from p4.metrics import auroc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_id(out):
    day = dt.date.today().strftime("%Y%m%d")
    n = 1 + len(list(Path(out).glob(f"P4-{day}-*")))
    return f"P4-{day}-{n:03d}"


class Augment:
    def __init__(self, spec, size, rng):
        self.s, self.size, self.rng = spec, size, rng

    def __call__(self, img):                      # img: (H,W,3) uint8
        h, w = img.shape[:2]
        lo, hi = self.s["crop_scale"]
        area = self.rng.uniform(lo, hi) * h * w
        side = int(min(h, w, max(self.size, round(area ** 0.5))))
        t, l = self.rng.integers(0, h - side + 1), self.rng.integers(0, w - side + 1)
        x = torch.from_numpy(img[t:t + side, l:l + side].copy()).permute(2, 0, 1).float() / 255
        x = torch.nn.functional.interpolate(x[None], size=(self.size, self.size), mode="bilinear",
                                            align_corners=False, antialias=True)[0]
        if self.s["hflip"] and self.rng.random() < 0.5:
            x = x.flip(2)
        if self.s["vflip"] and self.rng.random() < 0.5:
            x = x.flip(1)
        if self.s["rot90"]:
            x = torch.rot90(x, int(self.rng.integers(0, 4)), (1, 2))
        b, c = self.s["brightness"], self.s["contrast"]
        if b:
            x = x * (1 + self.rng.uniform(-b, b))
        if c:
            m = x.mean()
            x = (x - m) * (1 + self.rng.uniform(-c, c)) + m
        return x.clamp(0, 1)


def to_input(x01):
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (x01 - mean) / std


def eval_tensor(img):
    h, w = img.shape[:2]
    t, l = (h - INPUT_SIZE) // 2, (w - INPUT_SIZE) // 2
    return to_input(torch.from_numpy(img[t:t + INPUT_SIZE, l:l + INPUT_SIZE].copy()).permute(2, 0, 1).float() / 255)


def predict(model, imgs, device, bs=64, amp=None):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            x = torch.stack([eval_tensor(im) for im in imgs[i:i + bs]]).to(device)
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                out.append(torch.sigmoid(model(x).float().squeeze(1)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A", "B"])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--aug", required=True, choices=["weak", "strong"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    ap.add_argument("--max-epochs", type=int, help="override for smoke tests only")
    ap.add_argument("--max-batches", type=int, help="override for timing tests only")
    ap.add_argument("--weights", type=Path, help="local pretrained weights file (else timm downloads)")
    ap.add_argument("--backbone", help="override for smoke tests only")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(a.config.read_text())
    if a.lr not in cfg["grid"]["lr"] or a.aug not in cfg["grid"]["aug"]:
        raise SystemExit("lr/aug must come from the fixed grid in configs/train.yaml")
    smoke = any(v is not None for v in (a.max_epochs, a.max_batches, a.backbone))
    set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = torch.bfloat16 if device.type == "cuda" and cfg["mixed_precision"] == "bf16" else None

    imgs = np.load(a.cache / "images.npy", mmap_mode="r")
    idx = pd.read_csv(a.cache / "index.csv", dtype={"image_id": str})
    sp = pd.read_csv(a.splits, dtype={"image_id": str})
    if "split" not in sp:
        raise SystemExit("splits file needs a split column")
    pos = {k: i for i, k in enumerate(idx["image_id"])}
    tr = sp[sp.split == "train"]
    va = sp[sp.split == "val"]
    tr_i = np.array([pos[k] for k in tr.image_id])
    va_i = np.array([pos[k] for k in va.image_id])
    ytr = tr.malignant.to_numpy().astype(np.float32)
    yva = va.malignant.to_numpy().astype(np.float32)

    import timm
    name = a.backbone or cfg["backbone"]
    kw = {}
    if a.weights:
        kw["pretrained_cfg_overlay"] = {"file": str(a.weights)}
    model = timm.create_model(name, pretrained=not smoke or a.weights is not None, num_classes=1, **kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=cfg["weight_decay"])
    max_ep = a.max_epochs or cfg["max_epochs"]
    steps_per_ep = int(np.ceil(len(tr_i) / cfg["batch_size"]))
    if a.max_batches:
        steps_per_ep = min(steps_per_ep, a.max_batches)
    total, warm = max_ep * steps_per_ep, cfg["warmup_epochs"] * steps_per_ep
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    aug = Augment(cfg["augment"][a.aug], cfg["input_size"], rng)
    lossf = torch.nn.BCEWithLogitsLoss()

    rid = run_id(a.out)
    rdir = a.out / rid
    rdir.mkdir(parents=True)
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() \
        or __import__("os").environ.get("P4_GIT_COMMIT", "")  # archive deployments carry the commit in the env
    log = {"run_id": rid, "arm": a.arm, "lr": a.lr, "aug": a.aug, "seed": a.seed, "backbone": name,
           "smoke_or_timing_only_not_reportable": smoke, "git_commit": git,
           "config_sha256": hashlib.sha256(a.config.read_bytes()).hexdigest(),
           "cache_info": json.loads((a.cache / "cache_info.json").read_text()) if (a.cache / "cache_info.json").exists() else None,
           "splits_sha256": hashlib.sha256(a.splits.read_bytes()).hexdigest(),
           "n_train": int(len(tr_i)), "n_val": int(len(va_i)), "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "cuda": torch.version.cuda, "torch": torch.__version__, "timm": timm.__version__,
           "python": platform.python_version(), "started_utc": dt.datetime.utcnow().isoformat(timespec="seconds"),
           "epochs": []}

    best, bad, t0 = np.inf, 0, time.time()
    for ep in range(max_ep):
        model.train()
        order = rng.permutation(len(tr_i))
        tl = []
        for b in range(steps_per_ep):
            sel = order[b * cfg["batch_size"]:(b + 1) * cfg["batch_size"]]
            if len(sel) == 0:
                break
            x = torch.stack([to_input(aug(imgs[tr_i[j]])) for j in sel]).to(device)
            y = torch.from_numpy(ytr[sel]).to(device)
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                loss = lossf(model(x).float().squeeze(1), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl.append(loss.item())
        pv = predict(model, [imgs[i] for i in va_i], device, amp=amp)
        pvc = np.clip(pv, 1e-6, 1 - 1e-6)
        vloss = float(-np.mean(yva * np.log(pvc) + (1 - yva) * np.log(1 - pvc)))
        rec = {"epoch": ep, "train_loss": float(np.mean(tl)), "val_loss": vloss, "val_auroc": auroc(yva, pv),
               "seconds": round(time.time() - t0, 1)}
        log["epochs"].append(rec)
        print(json.dumps(rec))
        if vloss < best:
            best, bad = vloss, 0
            torch.save(model.state_dict(), rdir / "best.pt")
            pd.DataFrame({"image_id": va.image_id, "malignant": yva.astype(int), "prob": pv}).to_csv(
                rdir / "val_predictions.csv", index=False)
            log["best_epoch"], log["val_auroc"], log["val_loss"] = ep, rec["val_auroc"], vloss
        else:
            bad += 1
            if bad >= cfg["early_stopping_patience"]:
                break
    log["finished_utc"] = dt.datetime.utcnow().isoformat(timespec="seconds")
    log["pilot_floor_passed"] = bool(log["val_auroc"] > cfg["pilot_auroc_floor"])
    log["best_pt_sha256"] = hashlib.sha256((rdir / "best.pt").read_bytes()).hexdigest()
    (rdir / "log.json").write_text(json.dumps(log, indent=2))
    print(f"{rid}: best epoch {log['best_epoch']}, val AUROC {log['val_auroc']:.4f}")


if __name__ == "__main__":
    main()
