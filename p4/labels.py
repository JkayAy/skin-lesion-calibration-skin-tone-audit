"""Label construction for Paper 4 (pre-registration note, section 0, 15 Nov 2026).

Binary target: malignant (1) versus non-malignant (0).
Tone groups: Fitzpatrick I-II, III-IV, V-VI. Unknown tone (-1 or missing) -> NA.
"""

from pathlib import Path

import pandas as pd

TONE_GROUPS = ("I-II", "III-IV", "V-VI")

# PAD-UFES-20: malignant = BCC, SCC, MEL. ACK non-malignant (primary);
# sensitivity analysis counts ACK as malignant.
PAD_MALIGNANT = {"BCC", "SCC", "MEL"}
PAD_MALIGNANT_ACK = PAD_MALIGNANT | {"ACK"}


def fst_to_group(value):
    """Map a Fitzpatrick type (1-6) to a three-level group; anything else -> NA."""
    try:
        v = int(float(value))
    except (TypeError, ValueError):
        return pd.NA
    if v in (1, 2):
        return "I-II"
    if v in (3, 4):
        return "III-IV"
    if v in (5, 6):
        return "V-VI"
    return pd.NA


def ddi_tone_to_group(value):
    """DDI skin_tone is already grouped: 12 = I-II, 34 = III-IV, 56 = V-VI."""
    return {12: "I-II", 34: "III-IV", 56: "V-VI"}.get(int(value), pd.NA)


def _to_bool(series):
    return series.astype(str).str.strip().str.lower().map({"true": True, "false": False})


def labels_ddi(df):
    out = pd.DataFrame({
        "image_id": df["DDI_file"].astype(str),
        "malignant": _to_bool(df["malignant"]).astype(int),
        "tone_group": df["skin_tone"].map(ddi_tone_to_group),
        "fst_raw": df["skin_tone"],
        "diagnosis": df["disease"],
    })
    if out["malignant"].isna().any():
        raise ValueError("DDI: unparseable malignant flag")
    return out


F17K_EXCLUSIONS = Path(__file__).resolve().parents[1] / "data_fixes" / "f17k_label_conflict_exclusions.csv"


def labels_fitzpatrick17k(df):
    """Primary (decided 17 Nov 2026): malignant = three_partition_label 'malignant'
    EXCEPT actinic keratosis, recoded non-malignant to match PAD-UFES-20 and DDI.
    `malignant_orig` keeps the dataset's own labelling (sensitivity analysis)."""
    orig = (df["three_partition_label"].str.strip() == "malignant")
    is_ak = df["label"].str.strip().str.lower() == "actinic keratosis"
    out = pd.DataFrame({
        "image_id": df["md5hash"].astype(str),
        "malignant": (orig & ~is_ak).astype(int),
        "malignant_orig": orig.astype(int),
        "tone_scale": df["fitzpatrick_scale"].map(fst_to_group),
        "tone_centaur": df["fitzpatrick_centaur"].map(fst_to_group),
        "fst_scale_raw": df["fitzpatrick_scale"],
        "fst_centaur_raw": df["fitzpatrick_centaur"],
        "diagnosis": df["label"],
        "qc": df["qc"],
        "url": df["url"],
    })
    # Primary tone label: Scale AI (decided 15 Nov 2026).
    out["tone_group"] = out["tone_scale"]
    # Agreement-only: both labelers give the same three-level group.
    agree = out["tone_scale"].notna() & (out["tone_scale"] == out["tone_centaur"])
    out["tone_agree"] = out["tone_scale"].where(agree, pd.NA)
    return out


def labels_pad(df, ack_malignant=False):
    """One row per image, with lesion and patient IDs kept for grouping."""
    malignant_set = PAD_MALIGNANT_ACK if ack_malignant else PAD_MALIGNANT
    diag = df["diagnostic"].astype(str).str.strip().str.upper()
    # lesion_id is NOT unique across patients in PAD-UFES-20 v1 (250 IDs are
    # reused by different patients, with different diagnoses; found 16 Nov 2026).
    # The lesion unit is therefore (patient_id, lesion_id).
    out = pd.DataFrame({
        "image_id": df["img_id"].astype(str),
        "patient_id": df["patient_id"].astype(str),
        "lesion_id": df["patient_id"].astype(str) + "_" + df["lesion_id"].astype(str),
        "lesion_id_raw": df["lesion_id"].astype(str),
        "diagnosis": diag,
        "malignant": diag.isin(malignant_set).astype(int),
        "tone_group": df["fitspatrick"].map(fst_to_group),
        "fst_raw": df["fitspatrick"],
        "biopsed": _to_bool(df["biopsed"]),
    })
    # A lesion must carry one diagnosis.
    n_diag = out.groupby("lesion_id")["diagnosis"].nunique()
    bad = n_diag[n_diag > 1]
    if len(bad):
        raise ValueError(f"PAD-UFES-20: lesions with conflicting diagnoses: {list(bad.index)[:10]}")
    return out


PAD_EXCLUSIONS = Path(__file__).resolve().parents[1] / "data_fixes" / "pad_identical_image_exclusions.csv"


def apply_pad_exclusions(lab, path=PAD_EXCLUSIONS):
    """Drop PAD-UFES-20 images that are identical copies filed under two lesion IDs
    (rule agreed 16 Nov 2026, before any model result): both copies go when the
    malignant labels conflict; otherwise the later filename goes. The same list
    applies to the ACK-as-malignant sensitivity analysis."""
    ex = pd.read_csv(path)
    missing = set(ex["image_id"]) - set(lab["image_id"])
    if missing:
        raise ValueError(f"exclusion list names unknown images: {sorted(missing)[:5]}")
    return lab[~lab["image_id"].isin(ex["image_id"])].reset_index(drop=True)


def apply_f17k_exclusions(lab, labelling="primary", path=F17K_EXCLUSIONS):
    """Drop Fitzpatrick17k near-duplicate clusters whose members carry conflicting
    malignant labels under the given labelling ('primary' or 'original_labels').
    Rule agreed 17 Nov 2026, before any model result."""
    ex = pd.read_csv(path)
    ex = ex[ex["labelling"] == labelling]
    if ex.empty:
        raise ValueError(f"unknown labelling {labelling!r}")
    return lab[~lab["image_id"].isin(ex["image_id"])].reset_index(drop=True)


def counts_by_group(df, tone_col="tone_group"):
    """Malignant and total counts per tone group (NA excluded)."""
    d = df[df[tone_col].notna()]
    g = d.groupby(tone_col)["malignant"].agg(["sum", "count"])
    g.columns = ["malignant", "total"]
    return g.reindex(list(TONE_GROUPS)).fillna(0).astype(int)


# HAM10000 (Arm B). Decided 17 Nov 2026, before any model result:
# malignant = mel, bcc; benign = nv, bkl, df, vasc; akiec (actinic keratosis
# merged with Bowen's disease, inseparable) is EXCLUDED in the primary
# analysis and counted malignant in a sensitivity analysis.
HAM_MALIGNANT = {"mel", "bcc"}
HAM_BENIGN = {"nv", "bkl", "df", "vasc"}
HAM_MERGES = Path(__file__).resolve().parents[1] / "data_fixes" / "ham_lesion_merges.csv"


def labels_ham(df, akiec="exclude", merges=HAM_MERGES):
    if akiec not in ("exclude", "malignant"):
        raise ValueError("akiec must be 'exclude' or 'malignant'")
    dx = df["dx"].astype(str).str.strip().str.lower()
    unknown = set(dx) - HAM_MALIGNANT - HAM_BENIGN - {"akiec"}
    if unknown:
        raise ValueError(f"HAM10000: unexpected dx values {sorted(unknown)}")
    mal = HAM_MALIGNANT | ({"akiec"} if akiec == "malignant" else set())
    out = pd.DataFrame({
        "image_id": df["image_id"].astype(str),
        "lesion_id_raw": df["lesion_id"].astype(str),
        "diagnosis": dx,
        "malignant": dx.isin(mal).astype(int),
        "dx_type": df["dx_type"],
    })
    m = pd.read_csv(merges).set_index("lesion_id")["merge_into"]
    out["lesion_id"] = out["lesion_id_raw"].map(lambda x: m.get(x, x))
    if akiec == "exclude":
        out = out[out["diagnosis"] != "akiec"].reset_index(drop=True)
    return out
