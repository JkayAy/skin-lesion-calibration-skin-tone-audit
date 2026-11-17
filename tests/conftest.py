import os
from pathlib import Path

import pandas as pd
import pytest

# Point P4_META_DIR at the folder holding the three metadata CSVs.
META = Path(os.environ.get("P4_META_DIR", "data/metadata"))
FILES = {"ddi": "ddi_metadata.csv", "f17k": "fitzpatrick17k.csv", "pad": "metadata.csv"}


def _load(key):
    p = META / FILES[key]
    if not p.exists():
        pytest.skip(f"{p} not found (set P4_META_DIR)")
    return pd.read_csv(p)


@pytest.fixture(scope="session")
def ddi_raw():
    return _load("ddi")


@pytest.fixture(scope="session")
def f17k_raw():
    return _load("f17k")


@pytest.fixture(scope="session")
def pad_raw():
    return _load("pad")


@pytest.fixture(scope="session")
def ham_raw():
    p = META / "HAM10000_metadata.csv"
    if not p.exists():
        pytest.skip(f"{p} not found (set P4_META_DIR)")
    return pd.read_csv(p)
