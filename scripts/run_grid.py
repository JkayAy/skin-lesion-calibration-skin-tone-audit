"""Run the fixed training plan for one or both arms, resumably.

Per arm: the 6-setting grid with seed 0, selection on validation AUROC only
(analysis plan section 6), then seeds 1-4 with the selected setting.
Arm A first; if its best validation AUROC does not exceed the pilot floor
(note section 5) the driver stops before Arm B and writes PILOT_FAILED.

  python scripts/run_grid.py --arms A B --out /workspace/p4runs [--stop-pod]

State is kept in <out>/driver_state.json, so a rerun skips finished runs.
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"A": ("cache/pad", "splits/pad_splits.csv"),
        "B": ("cache/ham", "splits/ham10000_splits.csv")}


def load(p):
    return json.loads(p.read_text()) if p.exists() else {}


def train(arm, lr, aug, seed, a, state, sp):
    key = f"{arm}|{lr:g}|{aug}|{seed}"
    if key in state:
        return state[key]
    cache, splits = ARMS[arm]
    before = set(a.out.glob("P4-*"))
    cmd = [sys.executable, str(ROOT / "scripts/train.py"), "--arm", arm, "--cache", str(a.cache_root / cache.split("/")[1]),
           "--splits", str(ROOT / splits), "--lr", repr(lr), "--aug", aug, "--seed", str(seed), "--out", str(a.out)]
    print("RUN", key, flush=True)
    subprocess.run(cmd, check=True)
    rdir = sorted(set(a.out.glob("P4-*")) - before)[-1]
    log = json.loads((rdir / "log.json").read_text())
    assert not log.get("smoke_or_timing_only_not_reportable"), rdir
    state[key] = {"run_id": rdir.name, "val_auroc": log["val_auroc"], "best_epoch": log["best_epoch"]}
    sp.write_text(json.dumps(state, indent=2))
    return state[key]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["A", "B"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-root", type=Path, required=True, help="folder holding pad/ and ham/ caches")
    ap.add_argument("--stop-pod", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / "configs/train.yaml").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    sp = a.out / "driver_state.json"
    state = load(sp)
    (a.out / "pip_freeze.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                                        capture_output=True, text=True).stdout)
    summary = {}
    try:
        for arm in a.arms:
            grid = list(itertools.product(cfg["grid"]["lr"], cfg["grid"]["aug"]))
            res = [(lr, aug, train(arm, lr, aug, cfg["grid_seed"], a, state, sp)) for lr, aug in grid]
            lr, aug, best = max(res, key=lambda r: r[2]["val_auroc"])  # first in grid order wins ties
            sel = {"lr": lr, "aug": aug, "grid_run": best["run_id"], "grid_val_auroc": best["val_auroc"]}
            if arm == "A" and not best["val_auroc"] > cfg["pilot_auroc_floor"]:
                (a.out / "PILOT_FAILED").write_text(json.dumps(sel, indent=2))
                print("PILOT_FAILED", sel, flush=True)
                break
            finals = [best] + [train(arm, lr, aug, s, a, state, sp) for s in cfg["seeds"] if s != cfg["grid_seed"]]
            summary[arm] = {**sel, "final_runs": [f["run_id"] for f in finals],
                            "final_val_auroc": [f["val_auroc"] for f in finals]}
            (a.out / "selection.json").write_text(json.dumps(summary, indent=2))
            print("SELECTED", arm, json.dumps(summary[arm]), flush=True)
        (a.out / "DONE").write_text("ok\n")
    finally:
        if a.stop_pod and os.environ.get("RUNPOD_POD_ID"):
            subprocess.run(["runpodctl", "stop", "pod", os.environ["RUNPOD_POD_ID"]])


if __name__ == "__main__":
    main()
