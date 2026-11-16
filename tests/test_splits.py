import pandas as pd
import pytest

from p4 import labels as L
from p4.splits import check_split, grouped_split


def test_pad_split_no_leakage(pad_raw):
    lab = L.labels_pad(pad_raw)
    out = grouped_split(lab, "patient_id")
    assert check_split(out, "patient_id", ["lesion_id"])
    share = out.drop_duplicates("patient_id")["split"].value_counts(normalize=True)
    assert abs(share["train"] - 0.70) < 0.01
    assert abs(share["val"] - 0.15) < 0.01
    assert abs(share["test"] - 0.15) < 0.01


def test_pad_split_deterministic(pad_raw):
    lab = L.labels_pad(pad_raw)
    a = grouped_split(lab, "patient_id")["split"]
    b = grouped_split(lab, "patient_id")["split"]
    assert (a == b).all()


def test_pad_split_stratified(pad_raw):
    lab = L.labels_pad(pad_raw)
    out = grouped_split(lab, "patient_id")
    pos = out.groupby("patient_id").agg(y=("malignant", "max"), s=("split", "first"))
    rates = pos.groupby("s")["y"].mean()
    assert rates.max() - rates.min() < 0.03


def test_check_split_catches_leak():
    df = pd.DataFrame({"g": ["a", "a", "b"], "split": ["train", "test", "val"]})
    with pytest.raises(AssertionError):
        check_split(df, "g")


def test_synthetic_lesion_grouping():
    df = pd.DataFrame({
        "image_id": [f"i{k}" for k in range(400)],
        "lesion_id": [f"L{k // 2}" for k in range(400)],
        "malignant": [(k // 2) % 3 == 0 for k in range(400)],
    }).astype({"malignant": int})
    out = grouped_split(df, "lesion_id")
    assert check_split(out, "lesion_id")
