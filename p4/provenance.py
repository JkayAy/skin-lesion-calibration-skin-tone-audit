"""Append-only provenance log: every cleaning step, what it changed, and why."""

import datetime as _dt
import hashlib
import json
import os
import subprocess
from pathlib import Path

LOG_PATH = Path(os.environ.get("P4_PROVENANCE_LOG", "provenance_log.jsonl"))


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def log_step(step, dataset, rows_before, rows_after, reason, inputs=None, extra=None, path=None):
    """Record one cleaning or derivation step."""
    entry = {
        "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "step": step,
        "dataset": dataset,
        "rows_before": int(rows_before),
        "rows_after": int(rows_after),
        "reason": reason,
        "inputs": inputs or {},
        "git_commit": git_commit(),
    }
    if extra:
        entry.update(extra)
    target = Path(path) if path else LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry
