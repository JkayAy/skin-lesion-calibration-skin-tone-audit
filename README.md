# How reliable are skin-tone fairness audits of skin lesion classifiers?

This repository holds the code for Paper 4: *How reliable are skin-tone fairness audits of skin lesion classifiers? Label source, operating point and detectability on external data* (manuscript in preparation for IEEE JBHI).

> **Research code only.** No model here is diagnostic, clinically validated or fit for patient use. Nothing in this repository is a statement about any product used in the NHS. Any comparable system would need regulatory approval and local validation on the deploying organisation's own data.

## Licences and data restrictions
**Code.** The code is released under Apache-2.0 (see `LICENSE`). This covers the code only.

**Datasets.** No dataset, label file, prediction file or model weight is committed to this repository or redistributed. Each dataset keeps its own licence, and you must obtain each one yourself under its own terms.

| Dataset | Role | Licence | Commercial use |
|---|---|---|---|
| PAD-UFES-20 v1 (Mendeley Data, doi 10.17632/zr7vgbcyr2.1) | Training, Arm A | CC BY 4.0 | Allowed by licence |
| HAM10000 v4 (Harvard Dataverse, doi 10.7910/DVN/DBW86T) | Training, Arm B | CC BY-NC 4.0 | **No** |
| Fitzpatrick17k (github.com/mattgroh/fitzpatrick17k; images by request form) | External test | CC BY-NC-SA 3.0 | **No** |
| DDI (Stanford AIMI) | External test | Stanford Research Use Agreement | **No** |

**Data-quality records.** `data_fixes/` holds short lists of excluded or merged image identifiers with their source labels; these rows stay under the source datasets' licences, not Apache-2.0 (see `data_fixes/README.md`).

**Third-party analysis files.** The duplicate clusters of Abhishek, Jain and Hamarneh (Sci. Data 12:196, 2025) are used in a sensitivity analysis. They come from github.com/kakumarabhishek/Corrected-Skin-Image-Datasets (Apache-2.0) and are downloaded by the user, not redistributed here.

**Consequence.** Every trained model and every external result is for research only.

## Reproducibility record
- **Pre-registration.** The protocol and analysis plan are in `prereg/`, frozen on 17 Nov 2026 (tag `prereg-v1.0`, with hashes in `prereg/*_SHA256`). Every later change is logged with its date, reason, timing relative to results, and the author's approval in `prereg/deviations.md` (deviations 1–3, 5, 6 and 8; clarification 4; additions 7 and 9).
- **Seeds.** Seeds are fixed: splits use 20261116; training uses seeds 0–4; the bootstraps use 20261119, 20261120 and 20261121; the simulation uses 20261118.
- **Run logs.** Each run logs its commit, configuration, hardware and library versions.
- **Write-once outputs.** Predictions and frozen thresholds are written once and checked by hash.
- **Tables and figures.** Every table and figure states its source files, their SHA-256 prefixes, and the commit that produced it.

## Pipeline
All commands assume `F` is the folder holding the data. The commands are:

```bash
# 0. Tests (no data needed for most; data-dependent tests skip unless P4_META_DIR is set)
python -m pytest -q -m "not slow"

# 1. Labels, splits, near-duplicate checks
python scripts/make_labels.py --ddi "$F/ddi_metadata.csv" --f17k "$F/fitzpatrick17k.csv" --pad "$F/metadata.csv"
python scripts/make_splits.py --labels labels/pad_labels.csv --group patient_id --nested lesion_id --out splits/pad_splits.csv
python scripts/make_splits.py --labels labels/ham10000_labels.csv --group lesion_id --out splits/ham10000_splits.csv

# 2. Training (GPU; Dockerfile.train), model selection on validation AUROC only, export to ONNX
python scripts/run_grid.py --arms A B --out runs
python scripts/export_onnx.py ...            # see script header

# 3. Frozen validation quantities (thresholds, temperature, isotonic) and external predictions (CPU)
python scripts/freeze_thresholds.py ...
python scripts/predict_external_onnx.py ...  # external images stay on the local machine

# 4. Pre-registered analyses, H3 shift test, detectability simulation (resumable)
bash scripts/run_analyses.sh "$F" 150          # re-run until ALL_DONE
python scripts/h3_shift.py ...
python scripts/simulate_power.py ...

# 5. Post hoc analyses (addition 7) and duplicate sensitivity analysis (deviation 8)
python scripts/h3_followup.py ...
python scripts/threshold_sweep.py ...
python scripts/merge_external_clusters.py ...
bash scripts/run_analyses_merged.sh "$F" 150

# 6. Paper outputs
python scripts/make_outputs.py --data "$F" --out "$F/analysis/v2/outputs"            # Tables II-IV, Fig. 1
python scripts/make_fig_sweep.py --sweep "$F/analysis/v2/threshold_sweep.json" --out "$F/analysis/v2/outputs/fig2_sweep_prc"  # Fig. 2
python scripts/make_supplement.py --data "$F" --out "$F/analysis/supplement"           # Tables S3-S11, Fig. S4
```

Full arguments for each step are given in the header of its script.

## Where each paper output comes from
| Paper item | Script | Source files |
|---|---|---|
| Table II (transfer) | `make_outputs.py` | `analysis/v2/results_*.json` |
| Tables III–IV, Fig. 2 | `h3_followup.py`, `simulate_power.py`, `make_fig_sweep.py` | `analysis/v2/h3_*.json`, `analysis/power_*.json`, `threshold_sweep.json` |
| Fig. 1, Figs S2–S3 | `make_outputs.py` | `predictions/`, `labels/` |
| Merged-cluster results | `run_analyses_merged.sh` | `analysis/v3_merged/` |
| Tables S3–S11, Fig. S4 | `make_supplement.py` | all of the above |

## Containers
**Analysis container (CPU).** It needs no network at run time and is suitable for a closed environment.

```bash
docker build -t p4-analysis .
docker run --rm --network none p4-analysis                                # unit tests
docker run --rm --network none -v "$F:/data" p4-analysis \
  python scripts/make_supplement.py --data /data --out /data/analysis/supplement
```

The image contains code and pinned dependencies only (`requirements-analysis.txt`, the exact versions that produced the reported numbers). Data are mounted read-write at run time and never copied into the image.

**Training container (GPU).**

```bash
docker build -f Dockerfile.train -t p4-train .
```

It pins `torch==2.8.0` and `timm==1.0.31`, as logged in every training run.

## Data notes
- **PAD-UFES-20.** 250 `lesion_id` values are reused across patients, so the lesion unit is `patient_id + lesion_id`. 16 pairs of identical images were found; 23 images were excluded by a rule fixed in advance (`data_fixes/pad_identical_image_exclusions.csv`). Final data: 2,275 images, 1,879 lesions, 826 malignant.
- **Fitzpatrick17k.** Actinic keratosis (175 images) is recoded as non-malignant for the primary analysis; the original labelling is a sensitivity analysis. 4 images in clusters with conflicting labels are excluded (`data_fixes/f17k_label_conflict_exclusions.csv`).
- **HAM10000.** One image filed under two lesion IDs is merged (`data_fixes/ham_lesion_merges.csv`). `akiec` is excluded from the primary Arm B analysis.
- **Duplicates.** The pre-registered near-duplicate rule missed most of the verified duplicates in Fitzpatrick17k and 19 pairs in HAM10000. Both are handled in deviation 8 and addition 9.

## Citation
To be added on acceptance.
