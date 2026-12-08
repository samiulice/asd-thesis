# Conference paper verification · November 23, 2026

The real-data experiment supports internal fivefold validation. All ten clean models reproduced on the saved child folds. One secondary threshold procedure violated outer-fold isolation. The corrected operating points and the material discrepancies in the November 18 records are documented below.

## Evidence by stage

| Stage | Executed checks | Finding |
|---|---|---|
| 1–2. Metadata and eligibility | Replayed the metadata and cohort scripts, independently joined both label CSVs, and compared them byte for byte with the SHA256-verified official metadata archive. | The subject file contains 909 rows and 318 children. The session file contains 1,675 rows. Of 117 children with an 18-month subject record, 106 had a listed 18-month session. All 270 selected stems agree with child and visit. There were 20 ASD and 86 non-ASD outcomes. |
| 3–5. Visual archive, schema and labels | Rehashed the Parquet archive, replayed coverage, sample schema and frame-label audits, and repeated the Step 14 scan. | The official archive checksum matched. All 270 sessions had a match. Step 4 inspected one schema. The all-session scan found 1,556,468 frames. All 114,222 untracked frames had zeros for both behavior codes. OpenFace failure co-occurred with 25,445 positive face-looking codes and 28,505 positive vocalization codes. |
| 6. Annotation semantics | Reviewed the release, dataset paper and upstream code alongside the observed counts. | Behavior-specific observation and annotation coverage remain unresolved. The proposed three-state behavioral-absence evaluation could not be validated. |
| 7–8. Gaze and pilot | Rebuilt six gaze features from Parquet, replayed the visual pilot and independently reconstructed its held-out probabilities. | The rebuilt child CSV matched the original SHA256. The model used only the six 18-month gaze summaries. |
| 9–10. Audio | Replayed the full inventory and matched all four inventory/coverage CSVs. Replayed the 19-part Step 10 checksum and numerical validation. Independently decoded the selected arrays using NumPy and compared all recording- and child-level summaries. | All 19 official SHA256 values matched. Of 1,883 members, 270 matched predefined sessions. All 1,076,226,816 selected cells were finite. All eight summaries matched at both levels within 1e-12. The 42 additional filenames encoding age 18 stayed outside the paired comparison. |
| 11–12. Audio and multimodal models | Replayed both scripts. Independently fitted the base, early, masked and stacked classifiers. Checked IDs, fold membership, targets and inner predictions. | Every child was held out once. Inner validation children and outer test children were excluded from the inner fits. |
| 13–15. Quality and behavior estimates | Replayed the quality and behavior scans and the quality-conditioned fusion script. Independently reconstructed cross-fitted ridge estimates and all four fusion methods. | Each inner prediction table had 424 rows. Held-out expert annotations entered diagnostic columns. The downstream behavior stack used five meta-features, including two estimated encoded behavior rates. |
| 16. Perturbations | Replayed both regimes, four scenarios, five rates and all 20 seeds, then compared every output CSV. | All 7,209 model-condition rows, 801 mask-audit rows, 360 aggregated rows and nine clean-reference rows matched (numeric tolerance 1e-12). Multimodal comparisons used the same assessable children. Synthetic feature noise was paired with an artificial reduction in quality indicators. |
| 17. Uncertainty and thresholds | Replayed the 10,000-resample analysis and matched all eight CSVs. Independently recomputed pooled AP, AUROC and Brier for all ten models and the reference, both unaffected threshold rules for six models, and six corrected inner-quantile operating points. | A reproducible implementation error affected one cutoff rule. Bootstrap intervals condition on fitted scores and folds. Seed variability describes perturbations of the same children. |
| 18. Paper and figures | Regenerated the five publication figures in scratch space. Reconciled the paper with child predictions, paired comparisons, subgroup and robustness tables. | The revised manuscript reports internal validation and the corrected quantile procedure. Its robustness figure uses actual abstention counts. |

The largest absolute difference across the independently reconstructed clean and inner predictions and pooled metric triples was 1.32e-13. All 131 entries in historical artifact manifests matched. All 81 repository tests passed. The tests use fixtures and complement the real-data checks.

## What was trained, validated and tested

The five held-out sets contained 22, 21, 21, 21 and 21 children, with four positive cases each. The complementary training sets contained 84 or 85 children, with 16 positive cases each. Recording summaries were fixed within child. Imputation, scaling, regression and the auxiliary behavior estimators were fitted inside their training partitions. For stacking, four inner fits per modality per outer split generated out-of-fold inputs for meta-training. There was no separate untouched model-selection test set or external cohort.

In the historical Step 17 function `evaluate_nested_thresholds`, `np.quantile(p[tr], ...)` uses the global outer out-of-fold score vector. The models producing those training-row scores had trained on children in the current outer test fold. Six rows labeled `nested_train_prevalence_quantile` therefore fail the documented nesting requirement. The fixed and training-prevalence cutoffs use separate calculations. The defect does not change the held-out probabilities or their AP, AUROC or Brier.

The independent check pooled the four inner validation score sets within each outer training partition. It used the quantile at one minus that partition's prevalence and applied it to the untouched outer fold.

| Correctly nested score-quantile rule | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Gaze only | 65 | 21 | 17 | 3 |
| Audio only | 72 | 14 | 17 | 3 |
| Early fusion | 63 | 23 | 17 | 3 |
| Equal averaging | 67 | 19 | 18 | 2 |
| Visual and acoustic weighting | 68 | 18 | 17 | 3 |
| Visual tracking weighting | 68 | 18 | 17 | 3 |

## Corrections affecting interpretation

- Cohort prevalence was 0.1887. The fold-specific training-prevalence predictor had pooled AP 0.1873 and Brier 0.1531. Every fitted model had higher point Brier error. Visual weighting minus equal averaging yielded a Brier difference of −0.00014 (paired 95% interval −0.00092 to +0.00061). The comparison against concatenation alone cannot establish a benefit specific to weighting.
- The historical status gives 0.0056 for the bootstrap tail-area statistic comparing visual weighting with early fusion. The paired CSV gives 0.0070 for that contrast and 0.0822 for its squared-error Wilcoxon test. The paper reports the difference and conditional interval.
- The one-, two- and three-session subgroups had 3/9, 4/30 and 13/67 positive outcomes respectively. Their prevalences affect AP. The ratio of stored audio columns to tracked frames does not establish timestamp synchronization.
- Nine methods across 800 nonzero-rate perturbation settings give 7,200 model-condition summaries plus nine clean references. At joint removal rates of 10%, 20%, 30%, 40% and 50%, mean counts losing both modalities were 1.30, 3.75, 9.05, 15.90 and 24.65. The historical figure generator hard-codes 26.2 at 50%. The corrected paper figure reads means from the matched-regime summary table. Matched 30% audio removal is a counterexample to the original claim of a uniform AP gain.
- In the matched-degradation simulation, noise scales are fixed once using the entire clean outer training partition. The stack's inner models receive these already perturbed inputs, so the simulation scale includes features of inner validation children. The outer test children are excluded from scale estimation. This nuance applies to that simulated stacking condition.
- The original manuscript described a four-input behavior stack and 12 inner fits per modality per outer fold. The implementation uses five meta-features and four inner fits per modality per outer fold. The original full-release metadata totals and reasons proposed for missing session rows also required correction.
- The working Step 17 and Step 18 scripts and their historical results were preserved under repository change control. Regenerating the conference figures directly from the historical Step 18 generator restores the old annotation. For future analysis releases, correct these two sources and regenerate to a new versioned location.

## Reproduction

Run from the repository root with the project environment.

~~~powershell
.\.venv\Scripts\python.exe -B -u data/audits/conference_review_20261123/verify.py
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
~~~

Original scripts were also executed with fresh output paths. Steps 1–5 used `--output`, Step 7 used `--output` and `--report`, and Steps 8v2, 9, 11, 12, 15–18 used `--output-dir`. Step 9 used `--audio-dir data/raw/audio_features --preview-limit 100`. Steps 10 and 13 used `--output-dir` and `--audit-dir`. Step 14 used `--processed-dir`, `--results-dir` and `--audit-dir`. Input defaults otherwise resolved to the existing local data. The early Parquet commands used the existing upstream environment's site-packages via `PYTHONPATH`. Steps 13–14 have their own fallback to that environment's PyArrow. Reproduction on a fresh machine requires PyArrow in addition to the Step 11 modeling lockfile. No packages were installed during verification.

The checked release manifest has MD5 `122665aa1c55120cf28e006a699bb207`. The visual archive has SHA256 `10409771c2f50c5655a6fe3bd1bc4f6c2bea581c404eb1a055bd4fcd61e4433e`. The metadata archive has SHA256 `d6e9bf9b56a49679deb0d0fd029bc3c85191243e946f829502fb4f9b277c722d`. Sources were the [Zenodo release](https://zenodo.org/records/22261227), [dataset paper](https://arxiv.org/html/2610.04051v1), and [upstream implementation](https://github.com/sidrah-liaqat/asd-feat).
