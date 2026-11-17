# Skin-lesion calibration and skin-tone audit (Paper 4)

Research code only. No model here is diagnostic, clinically validated or fit for patient use. Local validation on a deploying trust's own data would be required.

Code licence: Apache-2.0 (our code only). Datasets keep their own licences and are never committed or redistributed: HAM10000 (CC BY-NC 4.0), PAD-UFES-20 (CC BY 4.0), Fitzpatrick17k (CC BY-NC-SA 3.0), DDI (Stanford Research Use Agreement). Models trained or evaluated on these data are research-only.

## Layout
- `p4/` library: `register.py` (dataset register), `labels.py`, `splits.py`, `provenance.py`, `freeze.py`
- `scripts/` CLIs: `make_manifest.py`, `make_labels.py`, `make_splits.py`
- `tests/` must pass before the pre-registration freeze
- `prereg/` frozen note and its SHA-256 (added at freeze, tag `prereg-v1.0`)

## Run
```
pip install -r requirements.txt
# put ddi_metadata.csv, fitzpatrick17k.csv, metadata.csv (PAD-UFES-20) in data/metadata/
P4_META_DIR=data/metadata pytest -q
python scripts/make_manifest.py --dataset ddi --metadata data/metadata/ddi_metadata.csv
python scripts/make_labels.py --ddi data/metadata/ddi_metadata.csv --f17k data/metadata/fitzpatrick17k.csv --pad data/metadata/metadata.csv
python scripts/make_splits.py --labels labels/pad_labels.csv --group patient_id --nested lesion_id --out splits/pad_splits.csv
```
Every step appends to `provenance_log.jsonl`.

## Data note (16 Nov 2026)
PAD-UFES-20 v1 reuses 250 `lesion_id` values across different patients (different diagnoses). The lesion unit used here is `patient_id + lesion_id`: 1,891 lesions, 833 malignant. The dataset's own figure of 1,641 lesions counts raw IDs. Splits are by patient, so they are unaffected.

## Data note 2 (16 Nov 2026)
PAD-UFES-20 contains 16 pairs of identical images (15 byte-identical, 1 pixel-identical) filed for the same patient under two lesion IDs; 7 pairs disagree on malignant vs non-malignant. Rule fixed before any model result: both copies of conflicting pairs are excluded; for agreeing pairs the later filename is excluded. List: `data_fixes/pad_identical_image_exclusions.csv` (23 images). Result: 2,275 images, 1,879 lesions, 826 malignant. No identical or near-duplicate images were found between PAD-UFES-20 and DDI.

## Data note 3 (17 Nov 2026)
Fitzpatrick17k: all 16,577 images present, MD5 matches filenames. Fitzpatrick17k's three_partition_label counts actinic keratosis (175 images) as malignant; PAD-UFES-20 and DDI do not. Primary analysis recodes it non-malignant (`malignant`); the dataset's own labelling is kept as `malignant_orig` for a sensitivity analysis. Near-duplicate clusters with conflicting malignant labels are excluded (`data_fixes/f17k_label_conflict_exclusions.csv`: 4 images primary, 6 original). Leakage checks: PAD-UFES-20 vs Fitzpatrick17k 0 confirmed (61 candidates); DDI vs Fitzpatrick17k 0 confirmed (3 candidates).
