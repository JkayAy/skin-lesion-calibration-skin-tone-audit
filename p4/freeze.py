"""Freeze guard: external prediction is blocked until the pre-registration is frozen.

Frozen means (1) git tag `prereg-v1.0` exists and (2) the SHA-256 of the
pre-registration note matches the value stored in `prereg/NOTE_SHA256`.
"""

import subprocess
from pathlib import Path

from .provenance import sha256_file

TAG = "prereg-v1.0"
NOTE_PATH = Path("prereg/preregistration_note.md")
HASH_PATH = Path("prereg/NOTE_SHA256")


class NotFrozenError(RuntimeError):
    pass


def tag_exists(tag=TAG, repo="."):
    r = subprocess.run(["git", "-C", str(repo), "tag", "--list", tag], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == tag


def assert_frozen(repo=".", tag=TAG):
    repo = Path(repo)
    if not tag_exists(tag, repo):
        raise NotFrozenError(f"git tag {tag} not found: pre-registration not frozen")
    note, stored = repo / NOTE_PATH, repo / HASH_PATH
    if not note.exists() or not stored.exists():
        raise NotFrozenError("pre-registration note or stored hash missing")
    if sha256_file(note) != stored.read_text().strip():
        raise NotFrozenError("pre-registration note changed since freezing (hash mismatch)")
    return True
