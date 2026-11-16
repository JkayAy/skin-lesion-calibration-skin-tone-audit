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
