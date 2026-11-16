"""Grouped, stratified 70/15/15 splits (analysis plan section 4, confirmed 16 Nov 2026).

The grouping unit (patient for PAD-UFES-20, lesion for HAM10000) is split,
never the image. Stratification is on the group-level label: a group is
positive if any of its images is malignant.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

PROPORTIONS = (0.70, 0.15, 0.15)


def grouped_split(df, group_col, label_col="malignant", seed=20261116, proportions=PROPORTIONS):
    if abs(sum(proportions) - 1.0) > 1e-9:
        raise ValueError("proportions must sum to 1")
    p_train, p_val, p_test = proportions

    groups = df.groupby(group_col)[label_col].max().rename("y").reset_index()

    train_g, rest_g = train_test_split(
        groups, train_size=p_train, stratify=groups["y"], random_state=seed
    )
    val_share = p_val / (p_val + p_test)
    val_g, test_g = train_test_split(
        rest_g, train_size=val_share, stratify=rest_g["y"], random_state=seed
    )

    assign = pd.concat([
        train_g.assign(split="train"),
        val_g.assign(split="val"),
        test_g.assign(split="test"),
    ])[[group_col, "split"]]
    out = df.merge(assign, on=group_col, how="left", validate="many_to_one")
    check_split(out, group_col)
    return out


def check_split(df, group_col, nested_cols=()):
    """Raise if any group (or nested unit, e.g. lesion within patient) spans splits."""
    if df["split"].isna().any():
        raise AssertionError("some rows have no split")
    for col in (group_col, *nested_cols):
        n = df.groupby(col)["split"].nunique()
        leaked = n[n > 1]
        if len(leaked):
            raise AssertionError(f"{col} appears in more than one split: {list(leaked.index)[:10]}")
    return True
