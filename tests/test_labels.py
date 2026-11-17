"""Labels must reproduce the case counts in pre-registration note section 4a exactly."""

from p4 import labels as L


def _mal(df, col="tone_group"):
    return tuple(L.counts_by_group(df, col)["malignant"])


def test_ddi_counts(ddi_raw):
    lab = L.labels_ddi(ddi_raw)
    assert len(lab) == 656
    assert _mal(lab) == (49, 74, 48)
    assert tuple(L.counts_by_group(lab)["total"]) == (208, 241, 207)


def test_f17k_scale_primary(f17k_raw):
    lab = L.labels_fitzpatrick17k(f17k_raw)
    assert len(lab) == 16577
    # Primary (17 Nov 2026): actinic keratosis recoded non-malignant.
    assert _mal(lab) == (1090, 706, 196)          # primary tone = Scale AI
    assert lab["malignant"].sum() == 2088
    # Dataset's own labelling, kept for the sensitivity analysis.
    orig = lab.assign(malignant=lab["malignant_orig"])
    assert _mal(orig, "tone_scale") == (1195, 757, 208)
    assert lab["malignant_orig"].sum() - lab["malignant"].sum() == 175  # AK images


def test_f17k_centaur_and_agreement(f17k_raw):
    lab = L.labels_fitzpatrick17k(f17k_raw)
    assert _mal(lab, "tone_centaur") == (1284, 526, 119)
    assert _mal(lab, "tone_agree") == (959, 369, 91)
    orig = lab.assign(malignant=lab["malignant_orig"])
    assert _mal(orig, "tone_centaur") == (1403, 569, 126)
    assert _mal(orig, "tone_agree") == (1052, 396, 98)


def test_f17k_unknown_tone(f17k_raw):
    lab = L.labels_fitzpatrick17k(f17k_raw)
    assert lab["tone_scale"].isna().sum() == 565
    assert lab["tone_centaur"].isna().sum() == 1073


def test_f17k_exact_agreement_rate(f17k_raw):
    # Six-level exact agreement where both labels known: 47.9% (matches Pennie preprint).
    d = f17k_raw[(f17k_raw.fitzpatrick_scale > 0) & (f17k_raw.fitzpatrick_centaur > 0)]
    rate = (d.fitzpatrick_scale == d.fitzpatrick_centaur).mean()
    assert round(rate * 100, 1) == 47.9


def test_pad_counts(pad_raw):
    lab = L.labels_pad(pad_raw)
    assert len(lab) == 2298
    assert lab["patient_id"].nunique() == 1373
    les = lab.drop_duplicates("lesion_id")          # lesion_id = patient_id + raw lesion_id
    assert len(les) == 1891
    assert les["malignant"].sum() == 833
    assert les["tone_group"].isna().sum() == 712
    assert les.loc[les["tone_group"].isna(), "malignant"].sum() == 0
    vvi = les[les["tone_group"] == "V-VI"]
    assert (len(vvi), vvi["malignant"].sum()) == (10, 4)


def test_pad_raw_lesion_id_reuse_documented(pad_raw):
    # The dataset's own lesion count (1,641) counts raw lesion IDs; 250 of them
    # are shared by two patients. Pinned so any new data version is noticed.
    assert pad_raw["lesion_id"].nunique() == 1641
    assert (pad_raw.groupby("lesion_id")["patient_id"].nunique() > 1).sum() == 250


def test_pad_ack_sensitivity_adds_only_ack(pad_raw):
    base = L.labels_pad(pad_raw)
    ack = L.labels_pad(pad_raw, ack_malignant=True)
    changed = base["malignant"] != ack["malignant"]
    assert set(base.loc[changed, "diagnosis"]) == {"ACK"}


def test_fst_mapping_edges():
    assert L.fst_to_group(-1) is L.pd.NA
    assert L.fst_to_group(None) is L.pd.NA
    assert L.fst_to_group("6.0") == "V-VI"
    assert L.fst_to_group(2) == "I-II"


def test_pad_exclusions_after_identical_copies(pad_raw):
    # Rule agreed 16 Nov 2026: 7 conflicting pairs -> both copies out (14),
    # 9 agreeing pairs -> later filename out (9). 23 images in total.
    base = L.labels_pad(pad_raw)
    lab = L.apply_pad_exclusions(base)
    assert len(base) - len(lab) == 23
    assert len(lab) == 2275
    assert lab["patient_id"].nunique() == 1373      # no patient lost entirely
    les = lab.drop_duplicates("lesion_id")
    assert (len(les), les["malignant"].sum()) == (1879, 826)


def test_pad_exclusion_file_shape():
    import pandas as pd
    ex = pd.read_csv(L.PAD_EXCLUSIONS)
    assert len(ex) == 23 and ex["image_id"].is_unique
    assert ex["reason"].str.contains("conflict").sum() == 14


def test_f17k_label_conflict_exclusions(f17k_raw):
    lab = L.labels_fitzpatrick17k(f17k_raw)
    prim = L.apply_f17k_exclusions(lab, "primary")
    orig = L.apply_f17k_exclusions(lab.assign(malignant=lab["malignant_orig"]), "original_labels")
    assert len(lab) - len(prim) == 4 and len(lab) - len(orig) == 6
    assert _mal(prim, "tone_scale") == (1088, 706, 196)


def test_ham_counts_primary(ham_raw):
    assert len(ham_raw) == 10015 and ham_raw["lesion_id"].nunique() == 7470
    lab = L.labels_ham(ham_raw)
    assert len(lab) == 10015 - 327                      # akiec excluded
    assert lab["malignant"].sum() == 1627               # mel + bcc images
    assert lab.loc[lab.malignant == 1, "lesion_id"].nunique() == 941
    assert lab["lesion_id"].nunique() == 7470 - 228 - 1  # akiec lesions out, one merge


def test_ham_akiec_sensitivity(ham_raw):
    lab = L.labels_ham(ham_raw, akiec="malignant")
    assert len(lab) == 10015 and lab["malignant"].sum() == 1627 + 327


def test_ham_merge_keeps_duplicate_together(ham_raw):
    from p4.splits import check_split, grouped_split
    lab = L.labels_ham(ham_raw)
    pair = lab[lab.image_id.isin(["ISIC_0025226", "ISIC_0030074"])]
    assert pair["lesion_id"].nunique() == 1
    out = grouped_split(lab, "lesion_id")
    assert check_split(out, "lesion_id")
    assert out[out.image_id.isin(["ISIC_0025226", "ISIC_0030074"])]["split"].nunique() == 1
