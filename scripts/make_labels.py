"""Build one labels file per dataset from its metadata CSV.

Usage:
  python scripts/make_labels.py --ddi ddi_metadata.csv --f17k fitzpatrick17k.csv --pad metadata.csv --out labels/
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p4 import labels as L  # noqa: E402
from p4.provenance import log_step, sha256_file  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ddi", type=Path)
    ap.add_argument("--f17k", type=Path)
    ap.add_argument("--pad", type=Path)
    ap.add_argument("--ham", type=Path)
    ap.add_argument("--out", type=Path, default=Path("labels"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    if a.ddi:
        raw = pd.read_csv(a.ddi)
        lab = L.labels_ddi(raw)
        lab.to_csv(a.out / "ddi_labels.csv", index=False)
        log_step("make_labels", "ddi", len(raw), len(lab), "malignant flag as supplied; skin_tone 12/34/56",
                 inputs={"metadata_sha256": sha256_file(a.ddi)})
        print("DDI\n", L.counts_by_group(lab))

    if a.f17k:
        raw = pd.read_csv(a.f17k)
        full = L.labels_fitzpatrick17k(raw)
        lab = L.apply_f17k_exclusions(full, "primary")
        lab.to_csv(a.out / "fitzpatrick17k_labels.csv", index=False)
        orig = L.apply_f17k_exclusions(full.assign(malignant=full["malignant_orig"]), "original_labels")
        orig.to_csv(a.out / "fitzpatrick17k_labels_original.csv", index=False)
        log_step("make_labels", "fitzpatrick17k", len(raw), len(lab),
                 "malignant = three_partition_label malignant minus actinic keratosis (primary); "
                 "4 label-conflict cluster images excluded; tone primary = Scale AI; -1 -> NA (kept for overall metrics)",
                 inputs={"metadata_sha256": sha256_file(a.f17k)},
                 extra={"tone_na_scale": int(lab["tone_scale"].isna().sum()),
                        "tone_na_centaur": int(lab["tone_centaur"].isna().sum())})
        for col in ("tone_scale", "tone_centaur", "tone_agree"):
            print(f"Fitzpatrick17k {col}\n", L.counts_by_group(lab, col))

    if a.pad:
        raw = pd.read_csv(a.pad)
        for ack, name in ((False, "pad_labels.csv"), (True, "pad_labels_ack_malignant.csv")):
            lab = L.apply_pad_exclusions(L.labels_pad(raw, ack_malignant=ack))
            lab.to_csv(a.out / name, index=False)
            log_step("make_labels", "pad_ufes_20", len(raw), len(lab),
                     f"23 identical-copy images excluded (data_fixes/); malignant = BCC/SCC/MEL{' + ACK (sensitivity analysis)' if ack else ''}",
                     inputs={"metadata_sha256": sha256_file(a.pad)})
        lesions = L.apply_pad_exclusions(L.labels_pad(raw)).drop_duplicates("lesion_id")
        print(f"PAD-UFES-20: {lesions['malignant'].sum()} malignant of {len(lesions)} lesions")


    if a.ham:
        raw = pd.read_csv(a.ham)
        for mode, name in (("exclude", "ham10000_labels.csv"), ("malignant", "ham10000_labels_akiec_malignant.csv")):
            lab = L.labels_ham(raw, akiec=mode)
            lab.to_csv(a.out / name, index=False)
            log_step("make_labels", "ham10000", len(raw), len(lab),
                     f"malignant = mel, bcc; akiec {mode}; lesion merge from data_fixes/ham_lesion_merges.csv",
                     inputs={"metadata_sha256": sha256_file(a.ham)})
        lab = L.labels_ham(raw)
        print(f"HAM10000: {lab['malignant'].sum()} malignant of {len(lab)} images, {lab['lesion_id'].nunique()} lesions")


if __name__ == "__main__":
    main()
