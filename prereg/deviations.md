# Paper 4: Deviations log

Companion to the frozen pre-registration (tag `prereg-v1.0`, commit c338085; note SHA-256 c6a98c4f..., plan SHA-256 c3a4d5c9...). The frozen files are not edited, so their hashes and the freeze guard stay valid; this file is section 11 of the note in practice. Entries are append-only: each gives the date, what changed, why, when it was found relative to any model result, and the author's approval. All deviations are reported in the paper.

## Deviation 1 (18 Nov 2026): simulation check of detectability redesigned

- Frozen text: analysis plan section 9 (and note section 6). Gaps are injected into one fixed set of real frozen-threshold predictions, repeated 1,000 times; at d = 0 the exclusion rate "should be about 5%".
- Problem: with one fixed sample, every replicate at d = 0 sees the same data, so the exclusion rate measures only whether that sample's chance difference looks significant across bootstrap seeds. It cannot estimate the false-positive rate, and power at d is conditional on the sample's chance gap. Found by the plan's own required dry run on synthetic data (analysis plan section 11): 60% exclusion at d = 0 on a sample with a chance 6-point gap.
- Change: each replicate builds a new test set in which the true gap is zero. Clusters (near-duplicate clusters; image-level where none) from the I-II and V-VI groups are pooled; each group is refilled by drawing clusters with replacement, keeping its observed number of clusters; the gap d is injected into the refilled V-VI group by the frozen rule (flip V-VI positives above threshold to benign scores from the same group); the full section 8 bootstrap is run. Gaps, replicate count (1,000), inner bootstrap (1,000, pre-specified), the 80% power criterion and the 5% target at d = 0 are unchanged. Implemented as `p4.power.power_curve_resampled` (commit 8bccd23).
- Dry-run result (synthetic data sized like Fitzpatrick17k V-VI, about 200 positives; 200 replicates, 300 inner resamples): exclusion 6% at d = 0, 30% at 5, 85% at 10, 100% at 15 and 20. Consistent with the normal-approximation minimum detectable gap of about 9 points (note section 4a).
- Timing: before any model was trained; no study data used.
- Approval: author, 18 Nov 2026 ("Yes").

## Deviation 2 (18 Nov 2026): where external predictions are computed

- Frozen text: none conflicts; the plan says images are processed on the author's machine and does not fix where training or external inference runs. Recorded because it affects the data-handling statement.
- Change: models are trained on a rented GPU (RunPod) using PAD-UFES-20 and HAM10000 only. External predictions for DDI and Fitzpatrick17k are computed on the author's own machine (CPU), so test images never leave it. This avoids any question under the DDI Stanford Research Use Agreement (personal, non-commercial research use) and the Fitzpatrick17k non-commercial licence.
- Effect on results: none expected; the same frozen checkpoint and preprocessing are used. Each run logs hardware and library versions (CPU inference may differ from GPU in the last floating-point digits; predictions are stored and analysed as computed).
- Timing: before any model was trained.
- Approval: author, 18 Nov 2026 ("Yes").

## Deviation 3 (18 Nov 2026): external inference engine (ONNX Runtime instead of PyTorch)

- Frozen text: none conflicts; the plan fixes the models, preprocessing and outputs, not the inference library. Recorded because it changes the software that produces the external predictions.
- Problem: the author's machine runs the inference in a sandboxed Linux environment where PyTorch cannot be installed (the CPU wheel index is blocked; the default wheel needs more disk than is free). ONNX Runtime 1.20.1 is already installed there.
- Change: the 10 final checkpoints (Arm A P4-20261118-006, 008-011; Arm B 016, 018-021) are exported to ONNX (opset 17) by `scripts/export_onnx.py` with torch 2.8.0 and timm 1.0.31, the training versions. External predictions are computed by `scripts/predict_external_onnx.py`, which keeps the freeze guard, the write-once rule, the same preprocessing (checked identical to `train.eval_tensor`: max difference 0.0) and the same output format, and checks every ONNX file against its stored SHA-256.
- Parity check (before any external image was read): for each model, PyTorch and ONNX Runtime sigmoid outputs compared on 48 fixed-seed synthetic inputs; tolerance 1e-4 in probability, fixed in advance. Result: all 10 pass; largest difference 2.4e-7. Limitation: the synthetic inputs give probabilities in a narrow low range (0.002-0.19), so parity on real images is assumed from float precision rather than measured.
- Effect on results: none expected beyond the last floating-point digits.
- Timing: after training and model selection on validation data; before any external prediction was made.
- Approval: author, 18 Nov 2026 ("yes").

## Clarification 4 (18 Nov 2026): seed handling in the simulation check

- Frozen text: analysis plan section 9 says "take the real frozen-threshold predictions" without saying how the 5 seeds enter; section 8 says each metric is the mean over 5 seeds with the same resample applied to all seeds.
- Choice: the simulation mirrors section 8. Each seed keeps its own frozen validation threshold (sensitivity 0.90); in every replicate the gap d is injected into the refilled V-VI group of each seed at that seed's threshold; the bootstrap averages sensitivity over seeds with one shared cluster resample. Everything else follows deviation 1. Implemented as `p4.power.power_curve_seeds`, with a vectorised sensitivity bootstrap (`p4.metrics.bootstrap_sensitivity_difference_fast`) tested to reproduce the reference bootstrap exactly (same RNG stream, identical replicates). Replicate r of gap d has its own RNG stream (seed 20261118, d, r), so chunked runs give the same answer. `bootstrap_group_difference` now also accepts one threshold per seed.
- Timing: after external predictions were written; before any test-set metric or real group difference was computed.
- Approval: author, 18 Nov 2026 ("Go with a").

## Deviation 5 (18 Nov 2026): infeasible gap injections in the simulation check

- Frozen text: analysis plan section 9, step 2: lower V-VI sensitivity by d points by flipping V-VI positives currently above threshold. The plan assumes enough detected V-VI positives exist.
- Problem: on DDI the PAD-UFES-20 validation threshold transfers poorly (Arm A sensitivity at the frozen threshold 0.27-0.36 across seeds, against 0.91-0.96 on the PAD-UFES-20 internal test; Arm B on DDI 0.53-0.78). With about 48 malignant cases per tone group, many replicates have too few detected V-VI positives in some seed to remove d points, and the frozen procedure cannot run. Found when the DDI Arm A simulation stopped at d = 5 (its d = 0 false-positive rate, 4.9%, completed). Only overall sensitivities were computed to diagnose this; no tone-group gap was computed.
- Change: a replicate in which the gap cannot be constructed for some seed is counted as infeasible and skipped. Each gap reports the feasible fraction and power among feasible replicates. If fewer than 95% of replicates are feasible at a gap, power at that gap is reported as not estimable for that test set and arm, and the smallest detectable gap uses estimable gaps only. Feasible replicates are computed exactly as before (same RNG streams), so results already obtained are unchanged: Arm A Fitzpatrick17k Scale AI finished with no infeasible replicate (power 4.6% / 48% / 97% / 100% / 100% at d = 0 / 5 / 10 / 15 / 20; smallest detectable gap 10 points).
- Also reported as a result: the operating-point transfer failure on DDI (pre-registered failure mode "operating point transfer failure").
- Timing: after external predictions; before any tone-group metric or real group difference was computed.
- Approval: author, 18 Nov 2026 ("Go with proposed recommendations").

## Deviation 6 (18 Nov 2026): rule for the automatic ITA skin-tone grouping (H3)

- Frozen text: note section 2 (H3) and analysis plan section 7 name "an automatically computed individual typology angle (ITA) from lesion-masked skin pixels" as a sensitivity analysis, never the primary grouping. No lesion masks exist and no annotator is used, so the masking rule was not specified.
- Rule (fixed before any ITA value was computed; `scripts/compute_ita.py`): fixed study preprocessing (short side 256, centre crop 256); candidate skin = border ring within 15% of the image size of any edge; skin pixels = candidates inside the Chai and Ngan (1999) YCbCr skin map (Cr 133-173, Cb 77-127; IEEE TCSVT 9(4):551-564, doi 10.1109/76.767122); CIELAB (sRGB, D65; checked against scikit-image within 0.005); per-pixel ITA = arctan((L* - 50) / b*) in degrees; image ITA = median; images with fewer than 500 skin pixels excluded and counted. Groups collapse the ITA bins used by Kinyanjui et al. (arXiv:1910.13268): I-II > 41; III-IV 10 to 41; V-VI <= 10. The Fitzpatrick mapping is an author choice, not a validated equivalence. Applied to Fitzpatrick17k and DDI.
- Gate (fixed in advance): agreement with the human tone labels (Scale AI for Fitzpatrick17k; DDI labels for DDI) is reported as linear-weighted and unweighted Cohen's kappa with the confusion matrix. If linear-weighted kappa is below 0.40, ITA-based tone gaps are reported as uninformative and only the agreement is discussed. The conflicting-tone rule and all other section 7-8 methods apply unchanged.
- Known limitations, stated in advance: backgrounds, clothing, lighting and white balance in clinical photographs; YCbCr skin maps were developed on face images.
- Timing: after the main analysis; before any ITA value was computed.
- Approval: author, 18 Nov 2026 ("Ok go ahead").
- Result (18 Nov 2026): gate failed on both test sets. Fitzpatrick17k vs Scale AI: linear-weighted kappa 0.303 (unweighted 0.254; 15,844 images compared; 204 excluded). DDI vs DDI labels: 0.228 (0.192; 653 compared; 3 excluded). ITA-based tone gaps are therefore reported as uninformative and were not computed.

## Addition 7 (18 Nov 2026): post hoc analyses requested by the internal hostile review

- Not a change to any pre-registered analysis or result; additional exploratory reporting, labelled post hoc in the paper.
- Why: the internal review (quality gate) raised four objections that existing outputs could not answer: H3 may reflect group composition rather than labelling (objection 1); intercept and ECE shifts may track prevalence (3); 24 H3 shifts without multiplicity control (4); sensitivity gaps measured at a poorly transferring threshold (5). The protocol also promised "results across the full threshold range", which had not been produced.
- Added (commits 63c6d1c, eb25b87):
  - `scripts/h3_followup.py`: group composition per skin-tone scheme; the V-VI minus I-II difference in logit prevalence, and the intercept shift minus the prevalence shift, paired on the h3_shift resamples; Holm adjustment across the 24 H3 shifts from two-sided bootstrap p-values on the saved replicates (minimum attainable p about 0.001 with 2,000 resamples, so the minimum Holm-adjusted p is about 0.024).
  - `scripts/threshold_sweep.py`: sensitivity gap at overall test-set sensitivities 0.50-0.95, with each seed's threshold set on the test set (an oracle operating point, used only to test whether the gap depends on the threshold); 1,000-resample cluster bootstrap, RNG stream (20261121, b).
- Timing: after all pre-registered results were known.
- Approval: author, 18 Nov 2026 ("Go" to the review work list).

## Deviation 8 (18 Nov 2026): Fitzpatrick17k duplicates missed by the pre-registered check

- Frozen text: note section 0 and analysis plan: near-duplicates are perceptual-hash Hamming distance <= 8 confirmed by embedding cosine >= 0.95; clusters are the bootstrap unit; the conflicting-tone and label-conflict rules act on these clusters.
- Problem: reading Abhishek, Jain and Hamarneh (Scientific Data 2025, arXiv 2401.14497) in full for the internal review showed 2,297 manually verified duplicate clusters (5,005 images) in Fitzpatrick17k, published at github.com/kakumarabhishek/Corrected-Skin-Image-Datasets (commit ac655ac, complete_clusters.txt, Apache-2.0). Only 156 of their 2,296 mappable multi-image clusters fall inside one of our clusters. Our rule, requiring both a close perceptual hash and very high embedding similarity, was much stricter than theirs. Consequences: Fitzpatrick17k intervals are likely too narrow, and the conflicting-tone and label-conflict rules were under-applied.
- Change (decided by the author before any re-run number existed): merge our clusters with theirs by union-find (`scripts/merge_external_clusters.py`), reapply the pre-registered label-conflict rule on the merged clusters (separately for the primary and original labelling), and re-run every Fitzpatrick17k analysis with the same scripts, seeds and settings (`scripts/run_analyses_merged.sh`, output analysis/v3_merged): the 8 group analyses, both H3 shift tests, the addition-7 follow-ups, the threshold sweep and the detectability simulation. DDI is unchanged (Abhishek et al. do not cover it).
- Reporting rule (author, 18 Nov 2026, before any re-run result): the pre-registered clustering stays primary; the merged clustering is a sensitivity analysis; a finding is stated in the paper only if it holds under both, otherwise it is reported as not robust.
- Timing: after all pre-registered results and the addition-7 analyses were known; before any merged-cluster result was computed.
- Approval: author, 18 Nov 2026 ("Claim only if both hold").
- Merge result: our 16,387 clusters plus the 2,297 external clusters gave 13,868 merged clusters; 5,007 images now sit in multi-image clusters (378 before); largest cluster 10 images. The label-conflict rule on the merged clusters removed 12 images (5 clusters) under the primary labelling and 44 images (20 clusters) under the original labelling. The conflicting-tone rule now removes 1,702 images (730 clusters) from Scale AI comparisons (96 before). Output: dedupe_f17k_merged/merge_report.json.
- Compute: Arm A and Arm B group analyses, both H3 tests, the follow-ups and the threshold sweep ran in the cloud workspace on predictions and label files only (no images), with numpy 2.2.6, pandas 2.3.3, scipy 1.15.3 and scikit-learn 1.7.2 to match the author's machine (Python 3.13 versus 3.10 there); the Arm A original-labelling analysis and both detectability simulations ran on the author's machine. All outputs copied to analysis/v3_merged.
- Result (19 Nov 2026), applying the reporting rule: see project doc paper4_robustness_merged_clusters_v0.1.md. The main conclusions hold under both clusterings. Not robust, and therefore not claimed: relevance of the Arm A frozen-threshold sensitivity gap (-9.0 versus -10.1 against the 10-point threshold); relevance of the Arm B agreement-only slope gap (+0.212 versus +0.196 against 0.2); and the Arm B agreement-only slope shift (interval excludes zero only under the pre-registered clustering). Merged-cluster intervals are about 20-30% wider.

## Addition 9 (19 Nov 2026): HAM10000 duplicates found by Abhishek et al.

- Check: Abhishek et al. list 20 HAM10000 duplicate pairs (similarity 0.94-0.99; their repository, DermaMNIST/HAM10000_DuplicateConfirmation/AnalysesOutputFiles). One is the pair we already merged (ISIC_0025226 / ISIC_0030074). The other 19 are filed under different lesion IDs and were missed by our pre-registered check; all are benign (nv or bkl) and every pair has the same diagnosis.
- Placement in our lesion-level split: 11 pairs within one partition; 4 train-test, 2 train-validation, 1 validation-train, 1 validation-test, 1 test-validation. So 6 internal-test images have a copy in training or validation, and 3 validation images have a copy in training.
- Effect: Arm B internal-test metrics recomputed without the 6 test images (1,464 images, 258 malignant; same scripts and seed): AUROC 0.926 [0.906, 0.943], sensitivity 0.895 [0.856, 0.929], slope 0.893, ECE 0.034, point estimates within 0.001 of the pre-registered values (sensitivity interval lower bound 0.856 versus 0.858). Training, model selection and thresholds were not redone; the 3 validation duplicates are benign and are reported as a limitation. External results are unaffected (cross-dataset checks found no duplicates).
- Files: analysis/v3_ham_leak/. Timing: after all results. Approval: covered by the author's "Go" (19 Nov 2026) to check this before drafting.
