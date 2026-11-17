# Paper 4: Pre-registration note (v1.0, FROZEN 17 Nov 2026)

Status: FROZEN. Freeze instructed by the author, Ayodele Kolawole, on 17 Nov 2026 ("Freeze"), ahead of the 30 Nov target. This file and `prereg/analysis_plan.md` are hashed in `prereg/NOTE_SHA256` and `prereg/PLAN_SHA256`; the commit is tagged `prereg-v1.0`. Any later change is recorded in section 11 (deviations log) with date and reason; this file is not edited after freezing except through that log in a new version. Items marked UNVERIFIED have not been checked against a primary source. The analysis plan (`claude/paper4_analysis_plan_DRAFT_v0.1.md`, v1.0; repo copy `prereg/analysis_plan.md`) is frozen together with this note.

Working title (kept as originally set): Skin-tone fairness and calibration in skin lesion classification
Submit by: 28 Feb 2027 (moves if the hostile-reviewer check is not passed; the reason is then recorded)

Housekeeping (from the project decisions of 6 Nov 2026): own repo, own folder, own run IDs (P4-YYYYMMDD-NNN), no code, checkpoints or results shared with other papers; this paper has its own chat. Repo: github.com/JkayAy/skin-lesion-calibration-skin-tone-audit (private, created 14 Nov 2026; commits 746d360 to a50aff0 on 16 Nov, 1648a18 to 9378403 on 17 Nov). Code licence: Apache-2.0 (decided 15 Nov 2026). It covers our own code only; it does not change the licences of the datasets, and no data or model weights trained on non-commercial data are redistributed.

Design constraint (author, 14 Nov 2026): this is an independent, fully automated study. No dermatologist, third-party annotator or paid coder is used, and no human adjudication or hand-coded sample is needed to pass review. Every label comes from a public dataset or is computed by a documented, reproducible script. "External test" means a public dataset from a different institution run through our own scripts; nobody else codes or labels anything. The limitation is stated in the paper.

## 0. Decisions taken

14 Nov 2026 (author said "go ahead", then "Yes" to the training-set change):
- Mitigation: dropped as a hypothesis. Group-agnostic recalibration (with and without) stays as a standard analysis. Per-group recalibration is one exploratory analysis only.
- Operating point: sensitivity 0.90 on validation is primary; 0.95 is a sensitivity analysis; results across the full threshold range are also shown. A design choice, not a clinical standard; no NHS pathway requirement verified.
- Primary arm: clinical-to-clinical, trained on PAD-UFES-20, tested externally on DDI and Fitzpatrick17k (section 5).

15 Nov 2026 (author said "yes" to my recommended defaults after the metadata counts, section 4a, and then approved my proposals for the two open items):
- Primary skin-tone label: Fitzpatrick17k Scale AI labels (fitzpatrick_scale). Centaur labels and the agreement-only subset are H3 sensitivity analyses. Chosen before any model result, because it gives the largest dark-tone malignant sample (208) and is fixed in advance.
- Groups compared: Fitzpatrick I-II versus V-VI; III-IV always reported. Power level 80%, two-sided 5%.
- Pilot AUROC floor: 0.65 on a PAD-UFES-20 validation split. A low floor, only to stop a near-chance model being used to interpret calibration; not a performance target.
- Label mapping, PAD-UFES-20: malignant = BCC, SCC, MEL. Actinic keratosis (ACK) is non-malignant, with a sensitivity analysis counting ACK as malignant. DDI: malignant flag as supplied. Fitzpatrick17k: three_partition_label "malignant" (includes cutaneous lymphomas, Kaposi sarcoma and other non-melanoma classes; stated as a limitation), amended 17 Nov 2026 to recode actinic keratosis as non-malignant (see below).
- Null-result rule (fixed now, before any run): a gap smaller than the minimum detectable gap for a test set cannot be excluded by that test set, and is reported as "not detectable", never as "no difference".
- Code licence: Apache-2.0.
- Smallest gap of practical interest (a design choice, not a clinical standard): 10 percentage points of sensitivity; 0.2 in calibration slope. A statistically detectable difference smaller than this is reported as detectable but of uncertain relevance.

16 Nov 2026 (author said "confirmed" to the analysis-plan proposals):
- Splits: 70% train / 15% validation / 15% internal test, grouped by patient_id (PAD-UFES-20) and lesion_id (HAM10000).
- Near-duplicate check thresholds: perceptual hash Hamming distance 8 or less, confirmed by embedding cosine similarity 0.95 or more.
- Backbone: ConvNeXt-Tiny (ImageNet-pretrained), one backbone for all arms, small fixed tuning grid selected on validation AUROC only.
- Multiplicity: no correction for H1 and H2 (two primary comparisons, each at 5% on one primary test set, DDI as replication). Stated openly in the paper.

16 Nov 2026, data correction found by the label tests (a fact fixed before freezing, not a decision):
- PAD-UFES-20 v1 reuses 250 lesion_id values across different patients, with different diagnoses (example: lesion 1003 is ACK for PAT_38 and NEV for PAT_1288). The lesion unit is therefore patient_id + lesion_id: 1,891 lesions (not 1,641), 833 malignant, Fitzpatrick type missing for 712 lesions (all non-malignant), 10 lesions at V-VI (4 malignant). Patient-level splits and image labels are unaffected.

16 Nov 2026 (author agreed to my recommendation, "yes i agree"):
- Conflicting-tone rule: a near-duplicate cluster whose members carry different tone-group labels is excluded from tone-group comparisons for that labelling scheme, kept in overall metrics, and its count reported (analysis plan section 5).
- DDI near-duplicate result (data cleaning, not a model result): 4 confirmed pairs among 656 images, all malignant; 652 clusters; one pair (000297, 000546) labelled I-II and III-IV, so 2 images leave the DDI tone-group comparisons. Effective DDI malignant counts by group are slightly below 49 / 74 / 48; exact figures come from the scripts.

16 Nov 2026 (author agreed to my recommendation, "Yes agree with recommendation"):
- PAD-UFES-20 identical-copy rule: 16 pairs of identical images are filed for the same patient under two lesion IDs (found by the near-duplicate check; none across patients). 7 pairs conflict on malignant versus non-malignant (for example PAT_202_307_424 is BCC and its identical copy PAT_202_308_721 is ACK): both copies excluded. 9 pairs agree: the later filename is excluded. 23 images in total, listed in `data_fixes/pad_identical_image_exclusions.csv`. After exclusion: 2,275 images, 1,879 lesions, 826 malignant; no patient lost. One possible explanation is a photograph showing two neighbouring lesions, each with its own record; the study cannot tell, so conflicting copies are removed rather than adjudicated. Reported in the paper as a data-quality finding.
- PAD-UFES-20 versus DDI: no confirmed near-duplicates (2 candidates, cosine 0.27). No training-test leakage between these two sets.

17 Nov 2026 (Fitzpatrick17k images downloaded via the authors' request form and checked; author said "Go with recommendations"):
- Images: all 16,577 present (fitzpatrick17k.zip, 1.42 GB), each file's MD5 equals its filename, all readable. Images stay on the author's machine.
- Actinic keratosis recode: Fitzpatrick17k's three_partition_label counts actinic keratosis (175 images; 105 / 51 / 12 in I-II / III-IV / V-VI by Scale AI) as malignant, whereas PAD-UFES-20 and DDI treat it as non-malignant. Primary analysis recodes it non-malignant so all three datasets share one definition. The dataset's own labelling is kept (`malignant_orig`) and reported as a sensitivity analysis, paired with the PAD-UFES-20 ACK-as-malignant analysis.
- Label-conflict clusters: near-duplicate clusters whose members carry conflicting malignant labels are excluded from all metrics (truth unknown), mirroring the PAD-UFES-20 rule: 4 images (2 clusters) under the primary labelling, 6 images (3 clusters) under the original labelling. Listed in `data_fixes/f17k_label_conflict_exclusions.csv`.
- Within-set near-duplicates: 439 candidates, 192 confirmed pairs, 16,387 clusters (largest 3 images). Under the conflicting-tone rule 47 clusters (96 images) leave the Scale AI tone comparisons and 17 clusters (35 images) the Centaur ones.
- Leakage: PAD-UFES-20 vs Fitzpatrick17k 61 candidates, 0 confirmed (highest cosine 0.77); DDI vs Fitzpatrick17k 3 candidates, 0 confirmed (cosine about 0.2). No training images in either test set; the two test sets are independent.

17 Nov 2026 (HAM10000 images downloaded and checked; author said "Go recommended"):
- Images: HAM10000_images_part_1.zip (5,000) and part_2.zip (5,015), 10,015 JPEGs, all matching HAM10000_metadata and readable; 7,470 lesions; no lesion with two diagnoses; dx_type histo 5,340, follow_up 3,704, consensus 902, confocal 69. Images stay on the author's machine.
- Label mapping (Arm B): malignant = mel, bcc; benign = nv, bkl, df, vasc. The akiec class merges actinic keratosis with Bowen's disease (squamous cell carcinoma in situ) and cannot be separated, so it is excluded from the primary Arm B analysis (327 images, 228 lesions) and counted malignant in a sensitivity analysis. Primary Arm B: 9,688 images, 7,241 lesions, 1,627 malignant images (941 malignant lesions).
- Lesion merge: ISIC_0025226 and ISIC_0030074 are the same image under two lesion IDs (HAM_0004919, HAM_0000140); merged so the lesion-level split keeps them together (`data_fixes/ham_lesion_merges.csv`). This applies the existing no-leakage rule.
- Near-duplicates within HAM10000: 5,810 candidates, 86 confirmed (85 within one lesion, 1 across lesions, handled by the merge); 9,938 clusters.
- Leakage: PAD-UFES-20 vs HAM10000 665 candidates, 0 confirmed (highest cosine 0.71); Fitzpatrick17k vs HAM10000 580, 0 confirmed (0.66); DDI vs HAM10000 26, 0 confirmed (0.42). All planned cross-dataset leakage checks are now complete and clean.

16 Nov 2026: HAM10000 version and citation confirmed from a screenshot of the dataset page sent by the author (section 4).

Open: none. All decision items and pre-freeze checks were closed before the freeze.

## 1. Novelty check (14 Nov 2026)

Closest work (read in full or from abstracts; everything else UNVERIFIED):
1. Dominique et al., MELBA 2025 (arXiv 2511.07700). Calibration added to fairness benchmarking for skin cancer. Datasets: ISIC 2020 (no skin-tone labels) and PROVE-AI (603 lesions; Fitzpatrick I 46, II 333, III 202, IV 22). Analysis restricted to Fitzpatrick I and II. Calibration statistics reported without confidence intervals. No power analysis. No recalibration tested. Models differ in architecture, so comparisons are confounded.
2. Shah et al. 2025 (arXiv 2509.11184). Effect of skin-tone label granularity on performance and fairness; DDI plus Fitzpatrick17k; AUC, balanced accuracy, ECE. Closest to H3: H3 must be clearly distinguished (two independent labelers plus automatic ITA, effect on the estimated gap with intervals and detectability, not only on the metric).
3. arXiv 2305.05101 (authors not read). Calibration and discrimination with phototype as protected attribute. Full text not read. UNVERIFIED beyond the abstract.
4. Daneshjou et al., Science Advances 2022. DDI dataset; models perform worse on dark skin tones.
5. Pennie, Research Square preprint rs-10670899 (13 Aug 2026, not peer reviewed; the author runs a dermatology AI company). Agreement between Fitzpatrick17k Scale AI and Centaur labels: exact agreement 47.9%, within-one-unit 91.0%, quadratic-weighted kappa 0.786. No model trained, no calibration analysis. Argues Type VI malignant counts (61 and 45) are too few to detect a five-point difference. Our own count reproduces the 47.9% agreement (pinned in `tests/test_labels.py`) and the 61 and 45 figures.

Also relevant to data quality: Abhishek et al., Scientific Data 2025 (arXiv 2401.14497), on duplicates and label problems in Fitzpatrick17k and HAM10000.

Gap (one sentence): no study found reports calibration by skin tone on independent external datasets that include dark skin tones, with bootstrap intervals, a stated minimum detectable gap that is checked by simulation, and a test of how skin-tone label choice changes the estimated gap.

Verdict: the gap is real but narrow. Calibration by skin tone alone is not novel. The contribution is the uncertainty and detectability framing, plus label sensitivity. Pennie covers label agreement but not model performance, so the angle is not taken, but it must be cited and the overlap stated.

## 2. Research question and hypotheses

Primary question: When skin lesion classifiers are tested on external datasets, how large are the gaps in sensitivity and calibration between light, medium and dark skin tones, how precisely can they be measured, and what is the smallest gap each test set can detect?

Hypotheses (associational wording only; the design cannot separate skin tone from training-set composition, domain shift or label quality):
- H1: On external test data, ECE and calibration slope differ between Fitzpatrick groups I-II and V-VI (Scale AI labels). Success: the 95% bootstrap interval for the difference excludes zero. Because prevalence differs by group (section 4a), calibration slope and intercept lead and ECE is reported with prevalence beside it. Differences smaller than 0.2 in slope are reported as detectable but of uncertain relevance.
- H2: Sensitivity at the validation-chosen operating point (0.90) differs between I-II and V-VI. Same success rule; differences under 10 points are reported as detectable but of uncertain relevance.
- H3 (label sensitivity, no new human labels): The estimated gap changes when the skin-tone grouping is defined differently. Alternatives, all from existing public labels or computed automatically: Centaur labels, agreement-only subset, collapsed versus six-level groups, and an automatically computed individual typology angle (ITA) from lesion-masked skin pixels. ITA is used only as a sensitivity analysis, never as the primary grouping. Success: stated shift in the gap with interval.
- Exploratory (not a hypothesis): per-group recalibration fitted on validation only, compared with group-agnostic recalibration.

Test-set roles: Fitzpatrick17k carries the power for H1 and H2 (lower-confidence labels). DDI is the biopsy-confirmed replication; it is expected to be underpowered and is reported openly, with its minimum detectable gap, whatever it shows.

If a subgroup has fewer than 50 positive cases it is flagged unreliable and no conclusion is drawn (evaluation protocol, section 7). DDI V-VI has 48 malignant images before deduplication, so DDI V-VI results are reported but flagged unreliable, consistent with DDI's replication role. The detectability analysis reports, per dataset and group, the minimum gap detectable at 80% power (section 4a).

## 3. NHS problem addressed

Full source notes: `claude/paper4_nhs_problem_sources_v0.1.md`.

Problem statement (draft): Urgent suspected skin cancer referrals in England have risen sharply: the crude referral rate rose from 371 to 1,345 per 100,000 between the years ending March 2010 and March 2023 (NDRS). NICE has recommended that an AI technology to assess and triage skin lesions on this pathway may be used in the NHS during a three-year evidence generation period, with healthcare professional review for people with black or brown skin, and has named accuracy in Fitzpatrick skin types 5 and 6 as an evidence gap. Trusts and developers therefore need to know how large a performance or calibration gap between lighter and darker skin tones public datasets can actually detect, and how much that estimate depends on the skin-tone labels used. The paper answers this for research classifiers on public data. It does not evaluate DERM or any NHS-deployed product, and nothing in it is a statement about a product's performance.

Sources:
- NICE HealthTech guidance 746 (formerly HTE24), published 1 May 2025, last updated 17 March 2026. Recommendations text read on 15 Nov 2026 from the text the author pasted from the NICE page. Statements used: recommendation 1.1, recommendation 1.2, the evidence gap on accuracy in Fitzpatrick types 5 and 6, and the statement that evidence is mostly for white skin.
- NHS England / National Disease Registration Service, "Urgent suspected cancer referrals: referral, conversion and detection rates by geography, April 2022 to March 2023": crude urgent suspected skin cancer referral rate in England 371 per 100,000 (year ending March 2010) to 1,345 per 100,000 (year ending March 2023). VERIFIED 16 Nov 2026 on the original digital.nhs.uk page.
- Wen et al., Lancet Digital Health 2021: UNVERIFIED (known through a newspaper report only).
Rule: no NHS statistic enters the paper from a secondary source.

## 4. Data and dataset register (checked 14 to 16 Nov 2026 against the pages named; images checked 16 Nov)

| Dataset | Source / version | Licence | Commercial use | Access | Role | Notes |
|---|---|---|---|---|---|---|
| HAM10000 | Harvard Dataverse (ViDIR Dataverse, Medical University of Vienna), doi 10.7910/DVN/DBW86T, Version 4.0 (confirmed 16 Nov 2026 from the dataset page). Data citation as shown on the page: Tschandl, Philipp, 2018, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions", https://doi.org/10.7910/DVN/DBW86T, Harvard Dataverse, V4, UNF:6:KCZFcBLiFE5ObWcTc2ZBOA== [fileUNF] | CC BY-NC 4.0. Verified 15 Nov 2026 from the full licence text the author copied from the Dataverse "Custom Dataset Terms" link; matches the dataset paper's table (Sci Data 2018) | No | Open after accepting terms | Fallback training / secondary arm (dermoscopy) | Images checked 17 Nov (section 0): 10,015 images, 7,470 lesions; one cross-lesion duplicate merged; akiec excluded from the primary Arm B analysis. Few darker-skin patients; skin tone not labelled. Conditions: attribution, indicate if modified, non-commercial only. Cite both the data citation above and the dataset paper |
| PAD-UFES-20 | Mendeley Data, doi 10.17632/zr7vgbcyr2.1 (v1); downloaded 16 Nov 2026 as zr7vgbcyr2-1.zip | CC BY 4.0, stated on the primary page | Yes by licence, but our models are limited by the other datasets | Open | Primary training set, clinical (section 5) | Dataset page: 1,373 patients, 1,641 lesions, 2,298 images. Our checks (16 Nov): all 2,298 images present and matching the metadata; 250 raw lesion IDs shared by two patients (lesion unit = patient_id + lesion_id); 16 identical image pairs within patients under two lesion IDs, 23 images excluded (section 0). After exclusion: 2,275 images, 1,879 lesions, 826 malignant; 712 lesions without Fitzpatrick type (all non-malignant); 10 lesions at V-VI |
| Fitzpatrick17k | github.com/mattgroh/fitzpatrick17k; annotations in fitzpatrick17k.csv (attached 15 Nov) | CC BY-NC-SA 3.0 Unported, stated on the GitHub page (verified 15 Nov); original images from Atlas Dermatologico and DermaAmin | No (NonCommercial); ShareAlike also applies to derived data, so we do not redistribute derived datasets | Annotations open; full image set obtained 17 Nov 2026 through the authors' request form (fitzpatrick17k.zip; every file's MD5 matches the CSV) | External test | 16,577 images, 114 conditions; no patient IDs; duplicates and label problems documented (Abhishek et al.); cleaned variant exists (Fitzpatrick17k-C, UNVERIFIED); diagnoses not biopsy-confirmed in general (UNVERIFIED), so results are lower-confidence. Attribution: cite the dataset paper and acknowledge Scale AI and Centaur Labs |
| DDI | Stanford AIMI, aimi.stanford.edu/datasets/ddi-diverse-dermatology-images; Redivis access approved 15 Nov 2026 (DDI only) | Stanford Research Use Agreement: personal, non-commercial research only | No | Registered; each individual user registers | External test | Images checked 16 Nov: 656 PNGs, all match the metadata, none corrupt, no exact duplicates, 4 confirmed near-duplicate pairs (section 0). Images stay on the author's machine. Biopsy-confirmed. AIMI acknowledgement statement required; cite DOI https://doi.org/10.71718/kqee-3z39 |
| DDI-2 | Stanford AIMI | Research use agreement, non-commercial | No | Not requested | Optional extra external set | 665 photos, 550 self-identified Asian patients, biopsy-proven; skin-tone distribution UNVERIFIED |

Commercial use: every model trained on or evaluated with these data is research-only unless a licence says otherwise. We do not redistribute any dataset or model weights trained on non-commercial data. The near-duplicate embedding backbone (timm convnext_tiny.fb_in1k, ImageNet only) is not trained on any study data.

Diagnosis labels: use the datasets' own labels. DDI and PAD-UFES-20 cancers are biopsy-confirmed, the strongest ground truth available without clinician input. Fitzpatrick17k results are labelled lower-confidence. No clinician review of any label.

Splits and leakage: see the analysis plan (sections 3 to 5).

### 4a. Case counts and detectability (from the metadata CSVs; reproduced by `tests/test_labels.py`; full tables in `claude/paper4_case_counts_and_detectability_v0.1.md`, whose PAD-UFES-20 figures are superseded by this section)

Malignant cases by tone group (I-II / III-IV / V-VI), before deduplication:
- DDI: 49 / 74 / 48 (of 208 / 241 / 207 images). After deduplication slightly fewer independent clusters (section 0).
- Fitzpatrick17k, primary labelling (actinic keratosis non-malignant), Scale AI tone labels (primary): 1,090 / 706 / 196; after the label-conflict exclusion 1,088 / 706 / 196. Centaur: 1,284 / 526 / 119. Agreement-only: 959 / 369 / 91. Original labelling (sensitivity analysis): Scale AI 1,195 / 757 / 208; Centaur 1,403 / 569 / 126; agreement-only 1,052 / 396 / 98. The conflicting-tone rule removes a few more images per scheme; exact final counts come from the scripts.
- PAD-UFES-20 (training, after exclusions): 826 malignant lesions of 1,879 (lesion = patient_id + lesion_id); 10 lesions at V-VI, 4 malignant.
Malignant prevalence differs by dataset (PAD about 44%, DDI about 26%, Fitzpatrick17k about 14%) and by group within Fitzpatrick17k (about 15% in I-II versus about 10% in V-VI).

Minimum detectable sensitivity gap (two-sided 5%, 80% power, normal approximation, assumed sensitivity 0.85 in I-II; an assumption, not a result): DDI alone about 24.5 points; Fitzpatrick17k Scale AI about 9 (9.1 with the primary labelling); Centaur about 11.7; agreement-only about 13.7 (recomputed 17 Nov). Optimistic floors: Fitzpatrick17k has no patient IDs, so effective sample size is smaller. The final analysis uses bootstrap intervals and the simulation check (analysis plan, section 9). The Centaur and agreement-only floors are above the 10-point gap of practical interest, so those analyses can only confirm larger gaps.

## 5. Design

Problem 1, modality confound: HAM10000 is dermoscopy; DDI, Fitzpatrick17k and PAD-UFES-20 are clinical photographs. Handled by making the clinical-to-clinical arm primary.

Problem 2, power: DDI alone cannot support H1 and H2 (minimum detectable gap about 24.5 points). Resolved by testing on Fitzpatrick17k as well. DDI stays as the biopsy-confirmed replication.

Arm A (clinical-to-clinical, primary; accepted by the author 14 Nov 2026):
- Train on PAD-UFES-20 with patient-level splits and biopsy-proven cancers.
- Test externally on DDI (biopsy-confirmed, small) and Fitzpatrick17k (large, noisier labels).
- Stated limitation: PAD-UFES-20 has 10 lesions at V-VI and is single-site smartphone data from Brazil. Any gap cannot be separated from training-set composition or domain shift, so wording stays associational.
- Pilot rule: a pilot on a PAD-UFES-20 validation split (never the external sets) must beat AUROC 0.65, else fall back to training on HAM10000 plus PAD-UFES-20 together and report the modality shift openly. External AUROC is reported as it falls; if it is below 0.60 on an external set, calibration results for that set are reported as uninformative. Both thresholds are fixed now.
Arm B (dermoscopy-to-clinical, secondary): train on HAM10000, test on the same external sets; report as modality-shifted and do not attribute gaps to skin tone alone.

Task: binary malignant versus benign, with the label mapping in section 0.

Baseline: ConvNeXt-Tiny, one architecture for all arms, at least 5 seeds, same tuning budget across arms. Success measure: the intervals and detectability statements in sections 2 and 6, not an AUROC target.

## 6. Metrics and analysis

Per evaluation protocol v1.0 and the analysis plan: AUROC, sensitivity and specificity at the validation-chosen operating point (0.90; 0.95 as a sensitivity analysis; full threshold range shown), reliability diagram (15 bins), ECE, Brier score, calibration slope and intercept, bootstrap with 2,000 resamples and 95% percentile intervals (patient-level or near-duplicate-cluster-level, stated per table), paired bootstrap only where the same images appear in both conditions, seed variation reported separately. Recalibration (temperature scaling, isotonic) fitted on validation only, reported with and without. Reporting: CLAIM and TRIPOD+AI (check current versions), plus subgroup size, positive counts and prevalence everywhere.

Simulation check of the detectability claim (analysis plan, section 9): inject known sensitivity gaps (0, 5, 10, 15, 20 points) into the V-VI group of each external set and run the full bootstrap pipeline 1,000 times per setting. Report power per gap and the smallest gap with at least 80% power; at a gap of zero the interval should exclude zero in about 5% of runs. Done on predictions only.

Primary comparisons are H1 and H2 only. Everything else is labelled exploratory.

## 7. Failure modes to log (seed of a hazard log)
Over-confident scores on dark skin; operating point transfer failure; skin-tone label error (the two Fitzpatrick17k labelers agree exactly on only 47.9% of images; DDI labels one duplicated image with two different tone groups); diagnosis label conflicts on identical images (7 pairs in PAD-UFES-20; 2 to 3 clusters in Fitzpatrick17k); inconsistent label definitions across datasets (actinic keratosis malignant in Fitzpatrick17k only; HAM10000 akiec mixes actinic keratosis with Bowen's disease), detected by comparing class mappings before evaluation; duplicate leakage between training and external sets; modality shift mistaken for tone effect; tone label required at inference; training set skewed to light tones; prevalence shift between sites mistaken for miscalibration; dataset ID errors (lesion IDs reused across patients) breaking the grouping unit, detected by pinned count tests.

## 8. Most likely hostile-reviewer objections (first pass)
1. Calibration by skin tone is already published (answer: section 1).
2. Modality shift confound (section 5).
3. Subgroups too small for any conclusion (answer: detectability analysis makes this the finding; null-result rule fixed in advance).
4. Noisy skin-tone and diagnosis labels, and no clinician validation (answer: H3; biopsy-confirmed DDI and PAD-UFES-20; conflicting identical copies removed by pre-set rules; one malignancy definition across datasets, with the original Fitzpatrick17k labelling as a sensitivity analysis; limitation stated).
5. Single-site external sets and a single-site training set.
6. Per-group recalibration needs a tone label at deployment (exploratory only).
7. Training set has almost no dark-skin lesions (stated openly, section 5).
8. The primary tone label was chosen for sample size (answer: fixed before any model result, alternatives reported).
9. Overlap with Shah et al. 2025 (answer: section 1).
10. Duplicates and missing patient IDs make intervals too narrow or leak test data into training (answer: near-duplicate checks within and across sets with fixed thresholds; all six cross-dataset checks clean; cluster bootstrap; conflicting-tone rule; DDI replication).
11. Two primary hypotheses tested without multiplicity correction (answer: stated openly; everything else exploratory).

## 9. Venue
Two candidates to be chosen after checking scope, indexing, fees, time to first decision and preprint policy from each journal's own pages. None recommended yet. The one open-access payment is reserved for Paper 3.

## 10. Timeline to protect 28 Feb 2027
- Done 17 Nov: HAM10000 images checked, akiec rule and lesion merge applied, all cross-dataset leakage checks clean (27 tests pass).
- Done 17 Nov: Fitzpatrick17k images checked and deduplicated; all Arm A leakage checks clean; actinic keratosis recode and label-conflict exclusions applied (24 tests pass).
- Done 16 Nov: repo scaffold and tests (23 pass), NDRS figure verified, HAM10000 version and citation confirmed, DDI and PAD-UFES-20 images checked and deduplicated, PAD vs DDI leakage check clean, PAD identical-copy exclusions applied.
- 17 Nov: frozen (tag `prereg-v1.0`), 13 days ahead of the 30 Nov target.
- Dec: pilot on the PAD-UFES-20 validation split only (allowed after freezing; it touches no test data), baseline training (see 02_compute_notes.md for GPU time).
- Jan: external evaluation, calibration and detectability analyses, simulation check, label sensitivity.
- First half of Feb: draft, tables and figures from logged runs, model card.
- 15-22 Feb: hostile-reviewer check (the quality gate).
- 28 Feb: submit only if it passes; otherwise move the date and record why.

## 11. Deviations log
(empty)
