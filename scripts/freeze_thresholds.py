"""Freeze operating thresholds and recalibration maps from validation data only
(analysis plan section 6). Run once, before any test-set metric is computed.

  python scripts/freeze_thresholds.py --runs <run dirs...> --out analysis/frozen_validation.json

Per run (one per seed): threshold at validation sensitivity 0.90 (primary) and
0.95 (sensitivity analysis); temperature T fitted by minimising validation NLL
on the logit; isotonic map fitted on validation (stored as breakpoints).
Refuses to overwrite an existing output.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.metrics import threshold_at_sensitivity  # noqa: E402

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_temperature(y, p):
    """T > 0 minimising binary NLL of sigmoid(logit(p) / T); golden-section search on log T."""
    z = logit(p)

    def nll(log_t):
        q = np.clip(1 / (1 + np.exp(-z / np.exp(log_t))), EPS, 1 - EPS)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    a, b = np.log(0.05), np.log(20.0)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(200):
        if nll(c) < nll(d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return float(np.exp((a + b) / 2))


def fit_isotonic(y, p):
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
    return {"x": [float(v) for v in iso.X_thresholds_], "y": [float(v) for v in iso.y_thresholds_]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: validation quantities are frozen once")
    res = []
    for r in a.runs:
        log = json.loads((r / "log.json").read_text())
        v = pd.read_csv(r / "val_predictions.csv")
        y, p = v.malignant.to_numpy().astype(int), v.prob.to_numpy().astype(float)
        res.append({"run_id": log["run_id"], "arm": log["arm"], "seed": log["seed"],
                    "val_predictions_sha256": hashlib.sha256((r / "val_predictions.csv").read_bytes()).hexdigest(),
                    "n_val": int(len(y)), "n_val_pos": int(y.sum()),
                    "thr_sens090": threshold_at_sensitivity(y, p, 0.90),
                    "thr_sens095": threshold_at_sensitivity(y, p, 0.95),
                    "temperature": fit_temperature(y, p),
                    "isotonic": fit_isotonic(y, p)})
        print(res[-1]["run_id"], round(res[-1]["thr_sens090"], 4), round(res[-1]["thr_sens095"], 4),
              round(res[-1]["temperature"], 3))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"source": "validation splits only (analysis plan section 6)", "runs": res}, indent=2))


if __name__ == "__main__":
    main()
