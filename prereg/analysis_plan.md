# Paper 4: Analysis plan (v1.0, FROZEN 17 Nov 2026)

Companion to the pre-registration note (v1.0). Frozen together with the note on 17 Nov 2026 on the author's instruction; SHA-256 in `prereg/PLAN_SHA256`, tag `prereg-v1.0`. Changes after freezing go in the deviations log (note section 11). Items marked CONFIRMED were approved by the author. Nothing here involves a model prediction on test data.

## 1. Order of operations and freeze guard
1. Manifests and labels (no model, no test predictions).
2. Splits and near-duplicate check.
3. Note and plan frozen (git tag `prereg-v1.0`, SHA-256 of note and plan stored in the repo). Done 17 Nov 2026.
4. Pilot on the PAD-UFES-20 validation split only (no test data; its thresholds are already fixed in this plan).
5. Training of final models (5 seeds).
6. External prediction, written once by `predict_external.py`, which refuses to run unless the tag exists and the stored note and plan hashes match (`p4/freeze.py`, tested). DDI and Fitzpatrick17k images are never used for tuning, thresholds or early stopping.
7. Analysis, then simulation check, then tables and figures straight from logged runs.
Any change after step 3 goes in the deviations log (note section 11) with date and reason.

## 2. Manifests and provenance (script: `make_manifest.py`)
Per dataset: file path, SHA-256, size, source URL or DOI, dataset version, licence, access date, commercial-use flag. Metadata CSVs hashed too. Output `manifests/<dataset>.csv` plus `provenance_log.jsonl` (every cleaning step: what changed, how many rows, why). Data never enters the repo; only manifests and the data-fix lists in `data_fixes/` do. Each run gets ID P4-YYYYMMDD-NNN, a config YAML, library versions (`pip freeze`), git commit, seed, and a container image digest.
- DDI: canonical metadata is the Redivis `ddi_metadata.csv`; the copy inside the image zip differs only in format (checked 16 Nov). Image zip SHA-256 08d6edc0e69b6dad...
- PAD-UFES-20: Mendeley download `zr7vgbcyr2-1.zip` (three inner image zips plus metadata.csv, identical to the attached metadata); 2,298 images, all matching the metadata (16 Nov).
- Fitzpatrick17k: `fitzpatrick17k.zip` from the authors' request form (1.42 GB); 16,577 JPEGs, one per CSV row, each file's MD5 equal to its filename, all readable (17 Nov).
- HAM10000: V4 (citation in note section 4); HAM10000_images_part_1.zip and part_2.zip, 10,015 JPEGs, all matching HAM10000_metadata and readable (17 Nov).

## 3. Labels (script: `make_labels.py`)
One labels file per dataset using the mapping in note section 0. Unit tests (27, all passing) reproduce these counts exactly:
- DDI malignant 49 / 74 / 48 (I-II / III-IV / V-VI).
- Fitzpatrick17k primary labelling (actinic keratosis non-malignant): Scale AI 1,090 / 706 / 196, Centaur 1,284 / 526 / 119, agreement-only 959 / 369 / 91. Original labelling (`malignant_orig`): 1,195 / 757 / 208; 1,403 / 569 / 126; 1,052 / 396 / 98.
- HAM10000 (Arm B, primary mapping): 9,688 images, 7,241 lesions, 1,627 malignant images (941 malignant lesions); akiec-as-malignant sensitivity: 10,015 images, 1,954 malignant.
- PAD-UFES-20: lesion = patient_id + lesion_id (250 raw lesion IDs reused across patients); after the identical-copy exclusions 2,275 images, 1,879 lesions, 826 malignant.
Fitzpatrick17k images with tone label -1 (565 Scale AI, 1,073 Centaur) are excluded from tone-group comparisons, kept in overall metrics, and their number reported.

Data rules CONFIRMED before any model result:
- PAD-UFES-20 identical copies (16 Nov): 16 identical pairs filed for one patient under two lesion IDs. Conflicting malignant labels (7 pairs): both copies excluded. Agreeing (9 pairs): later filename excluded. 23 images, `data_fixes/pad_identical_image_exclusions.csv`, applied by `apply_pad_exclusions` in every PAD analysis.
- Fitzpatrick17k actinic keratosis (17 Nov): the dataset's three_partition_label counts actinic keratosis (175 images) as malignant; PAD-UFES-20 and DDI do not. Primary analysis recodes it non-malignant; the original labelling is a sensitivity analysis.
- HAM10000 akiec (17 Nov): akiec merges actinic keratosis and Bowen's disease and cannot be separated; excluded from the primary Arm B analysis, counted malignant in a sensitivity analysis. Malignant = mel, bcc; benign = nv, bkl, df, vasc.
- HAM10000 lesion merge (17 Nov): HAM_0004919 merged into HAM_0000140 (same image under two lesion IDs), `data_fixes/ham_lesion_merges.csv`.
- Fitzpatrick17k label-conflict clusters (17 Nov): near-duplicate clusters whose members carry conflicting malignant labels are excluded from all metrics. 4 images (primary labelling), 6 images (original labelling); `data_fixes/f17k_label_conflict_exclusions.csv`, applied by `apply_f17k_exclusions`.

## 4. Splits (script: `make_splits.py`) CONFIRMED
- PAD-UFES-20 (after exclusions): group by patient_id, stratified by malignant, 70% train / 15% validation / 15% internal test, fixed seed 20261116. Assertions: no patient in two splits; all images of a lesion in one split. Result: 961 / 206 / 206 patients; 1,585 / 337 / 353 images.
- HAM10000 (Arm B): group by lesion_id after the merge, same proportions and assertions. Result: 5,068 / 1,086 / 1,087 lesions; 6,768 / 1,450 / 1,470 images. HAM10000 has no patient IDs, so lesions of one patient may fall in different splits (a stated limitation of Arm B).
- DDI and Fitzpatrick17k: test only, no splits. Operating point and recalibration always come from the in-domain PAD-UFES-20 (Arm A) or HAM10000 (Arm B) validation split.
- Internal test split is reported as in-domain performance only, never used for decisions.

## 5. Near-duplicate check (`p4/dedupe.py`) CONFIRMED thresholds, fixed before any model result
- Step 1: 64-bit pHash (imagehash 4.3.2); pairs with Hamming distance 8 or less are candidates.
- Step 2: confirmed when cosine similarity is 0.95 or more between embeddings from a frozen ImageNet ConvNeXt-Tiny (timm convnext_tiny.fb_in1k, not fine-tuned) exported to ONNX (SHA-256 81a6cd4ccad05c41...; matches PyTorch within 1e-6). Preprocessing: short side resized to 256 (bicubic), centre crop 224, ImageNet mean and standard deviation.
- Cross-dataset: any external image with a confirmed near-duplicate in the training set is removed from the external set; the number removed is reported per dataset and tone group.
- Within Fitzpatrick17k and DDI (no patient IDs): confirmed near-duplicates are merged into clusters (union-find), the resampling unit in the bootstrap (section 8). Residual same-patient dependence is a stated limitation.
- Conflicting-tone rule CONFIRMED (16 Nov): a cluster whose members carry different tone-group labels is excluded from tone-group comparisons for that labelling scheme, kept in overall metrics, and its count reported. Applied separately to each tone labelling.
- Images are processed on the author's machine; no study image is copied elsewhere.

Results (data cleaning, not model results; provenance JSON in each `dedupe_*` folder on the author's machine):
- Within DDI (16 Nov): 656 images, 5 candidates, 4 confirmed, 652 clusters; one pair (000297, 000546) has conflicting tone labels (2 images out of DDI tone comparisons).
- Within PAD-UFES-20 (16 Nov): 2,298 images, 52 candidates, 16 confirmed, all within one patient; handled by the identical-copy rule.
- Within Fitzpatrick17k (17 Nov): 16,577 images, 439 candidates, 192 confirmed, 16,387 clusters (largest 3). Conflicting-tone clusters: 47 (96 images) under Scale AI, 17 (35 images) under Centaur. Label-conflict clusters: see section 3.
- PAD-UFES-20 vs DDI: 2 candidates, 0 confirmed. PAD-UFES-20 vs Fitzpatrick17k: 61 candidates, 0 confirmed (highest cosine 0.77). DDI vs Fitzpatrick17k: 3 candidates, 0 confirmed. Arm A has no training-test leakage and the two test sets are independent.
- Within HAM10000 (17 Nov): 10,015 images, 5,810 candidates, 86 confirmed (85 within one lesion; 1 across lesions, merged), 9,938 clusters.
- PAD-UFES-20 vs HAM10000: 665 candidates, 0 confirmed. Fitzpatrick17k vs HAM10000: 580, 0. DDI vs HAM10000: 26, 0. All cross-dataset leakage checks complete and clean.

## 6. Model and training CONFIRMED
- One backbone for all arms: ConvNeXt-Tiny, ImageNet-pretrained, fine-tuned end to end. Fixed before the pilot.
- Tuning budget identical across arms: a small fixed grid (3 learning rates, 2 augmentation strengths) selected on validation AUROC only; early stopping on validation loss.
- 5 seeds per arm.
- Output: probability of malignancy. Operating threshold chosen on the validation split at sensitivity 0.90 (0.95 as sensitivity analysis), then frozen and applied unchanged to every external set.
- Pilot (validation only): AUROC must exceed 0.65 or the fallback in note section 5 applies.
- Recalibration (temperature scaling, isotonic) fitted on validation only; every result reported with and without.
- Images vary widely in size; one resize-and-crop pipeline is used for all datasets and stated in the paper.

## 7. Metrics
Per dataset and group (I-II, III-IV, V-VI by Scale AI labels; Centaur, agreement-only and ITA as H3 sensitivity analyses; original Fitzpatrick17k labelling as a further sensitivity analysis): AUROC; sensitivity and specificity at the frozen threshold; Brier score; calibration slope and intercept (logistic regression of outcome on the logit of the predicted probability); ECE with 15 bins; reliability diagram; prevalence and counts of positives and negatives. Subgroups with fewer than 50 positive cases are flagged unreliable and no conclusion is drawn. Calibration slope and intercept lead in text; ECE is reported with prevalence beside it.

## 8. Inference
- Seed handling: the primary estimate for each metric is the mean over the 5 seeds. The bootstrap resamples test cases once per replicate and applies the same resample to all 5 seeds. Seed-to-seed spread is reported separately.
- Bootstrap: 2,000 resamples, 95% percentile intervals. Resampling unit: patient (PAD-UFES-20 internal test); near-duplicate cluster (Fitzpatrick17k, DDI). Stated per table.
- Group differences (V-VI minus I-II): unpaired, so resample clusters within each group independently, recompute the metric in each, take the difference. H1 and H2 success is a 95% interval excluding zero. Paired bootstrap only where the same images appear in both conditions.
- Multiplicity CONFIRMED: H1 and H2 are the only primary comparisons, each tested at 5% on one primary test set (Fitzpatrick17k, Scale AI labels, primary labelling), with DDI as replication. No correction; stated in the paper; everything else exploratory.
- Minimum detectable gap per test set and group: the normal-approximation figures in note section 4a are replaced by the simulation in section 9.

## 9. Simulation check of detectability (script: `simulate_power.py`; runs only after external predictions exist)
1. Take the real frozen-threshold predictions and labels for the test set and tone groups.
2. For each injected gap d in {0, 5, 10, 15, 20} percentage points: among V-VI malignant cases currently classified positive, randomly select the number needed to lower V-VI sensitivity by d points and replace each selected score with a score drawn at random from benign cases in the same group. d is the added gap against the real I-II sensitivity.
3. Run the full section 8 bootstrap on the perturbed data.
4. Repeat 1,000 times. Power at d = fraction of replicates in which the 95% interval for the sensitivity difference excludes zero.
5. Report power curves per test set and the smallest d with power of at least 80%. At d = 0 the exclusion rate should be about 5%; a materially different rate is reported as a flaw in the interval method.
An inner 1,000-resample bootstrap may be used for the simulation only (pre-specified). Predictions only; the real test result is not touched. The calibration-slope version (controlled temperature change on V-VI logits) is done if time allows, otherwise stated as not done.

## 10. Reproducibility and audit
Containerised (Dockerfile pinned to library versions); one command re-runs each step from manifests; all figures and tables generated by scripts that print the run ID; audit log of every script invocation. Seed list recorded in the config. Model card and failure-mode table generated from logged runs.

## 11. Tests that must pass before freezing
- Label counts, including all exclusions and the actinic keratosis recode. DONE (27 tests pass).
- Split assertions. DONE.
- Freeze guard. DONE (`predict_external.py` itself still to write, after freezing).
- Dedupe thresholds and clustering on synthetic images. DONE.
- Dry run of `simulate_power.py` on synthetic data recovers injected gaps. To do (December; does not touch study data).

## 12. Open items
- None at freeze. Data preparation for both arms is complete.
