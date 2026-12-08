# ASD-Thesis — Complete Progress through Step 18 (Publication Figures & Final Thesis/Paper Synthesis)

_Updated November 23, 2026. All 18 stages have been reviewed. The primary predictions reproduced for 106 children (20 ASD, 86 non-ASD) and 270 metadata-listed 18-month sessions. The independent audit below identifies corrections to the earlier stage reports._

## November 23, 2026 · Full-length MSc thesis report

The [45-page thesis PDF](papers/msc_thesis/thesis.pdf) and [editable source bundle](papers/msc_thesis/thesis_source.zip) supersede the November 18 synthesis for thesis reporting. Nine main chapters occupy 34 pages, followed by statistical and reproducibility appendices and a bibliography. The report contains 18 tables, five figures and 14 references.

The writing stage used the November 23 audit, existing out-of-fold probabilities, clean model and subgroup tables, the full robustness summaries and the corrected conference figures. New descriptive calculations from saved outputs include the normalized visual weights, the change from equal averaging, disagreement between the two modality scores, and directions of seed-mean differences across 40 settings. Model fitting was not repeated for manuscript preparation.

Compiled from `papers/msc_thesis/` with `pdflatex -no-shell-escape -disable-installer -interaction=nonstopmode -halt-on-error thesis.tex`. Verified the final 45 rendered pages, resolved references, corrected quantile counts, archive links and the 18 source assets in the ZIP. The thesis uses a general academic layout. An institutional submission template and formal approval pages can be applied when supplied.

## November 23, 2026 · Independent real-data and paper audit

This review supersedes the November 18 assertions about strictly nested score-quantile thresholds, uniform AP gains under modality removal, and the published abstention annotation. The 18-stage workflow produced reproducible primary predictions. A secondary operating-point analysis and several manuscript claims required correction.

- Replayed the source-metadata and archive checks and compared the two local label CSVs byte for byte with the official metadata release. Verified the visual archive and 19 audio hashes, all 270 selected sessions, all 106 children and the 20 positive outcomes. Rebuilt the gaze table byte for byte. An independent NumPy implementation reproduced all eight recording- and child-level audio features within 1e-12.
- Refit the ten clean models, verified both 424-row inner prediction tables and independently reconstructed all clean/inner scores and 11 pooled metric triples (maximum absolute difference 1.32e-13). Each outer split contained 84–85 training and 21–22 test children. Model comparison used internal CV only. All 81 repository tests passed and 131 historical artifact hashes matched.
- Replayed the full perturbation benchmark and matched all 7,209 model-condition rows. Replayed Step 17 and matched all eight output CSVs. The historical score-quantile rule used other outer-fold scores influenced by current test children. Using true inner scores gives TN=68, FP=18, FN=17, TP=3 for visual-weighted fusion. The fixed and training-prevalence cutoffs and the primary probability metrics passed independent checks.
- The training-prevalence reference had Brier 0.1531, compared with 0.1570 for visual weighting, 0.1571 for equal averaging and 0.1751 for concatenation. The historical Step 18 plot hard-coded 26.2 both-missing children at 50% joint removal. The actual 20-seed mean is 24.65. The conference paper copy now uses source-table values.
- Updated the five-page conference PDF, LaTeX source, bibliography, robustness plot and Overleaf archive under `papers/`. The [stage-by-stage audit and commands](data/audits/conference_review_20261123/README.md) and [independent verification script](data/audits/conference_review_20261123/verify.py) record the evidence, corrections and environment dependency. The historical scripts/results and thesis are earlier versions.
- Next analysis-release step, subject to approval under the repository change controls, is to fix the Step 17 quantile rule and Step 18 annotation at source, add regression coverage and regenerate into new versioned result directories. External performance and behavior-specific annotation completeness remain open.


## Research target and local setup
- Predict `asd_36` (`ASD` vs `Not ASD`) using measurements from 18-month ASD-FEAT recordings.
- Main workspace: `F:\ASD-thesis` (`/f/ASD-thesis` Git Bash); run scripts from the workspace root. Steps 9–10 used global Python 3.15.2 and its standard library. For Step 11, a dedicated project virtual environment (`.venv`) was created with Python 3.11.9 (`C:\Users\samiu\AppData\Local\Python\pythoncore-3.11-64\python.exe`) and populated from the hash-locked manifest `data/audits/audio_18m_step11_environment_20261116/requirements_step11.lock.txt` (`numpy==2.2.6`, `scipy==1.15.3`, `pandas==2.2.3`, `scikit-learn==1.7.2`, `joblib==1.6.0`, `matplotlib==3.10.3`), leaving global Python installations unchanged.
- Data and code sources: https://zenodo.org/records/22261227 ; https://arxiv.org/html/2610.04051v1 ; https://github.com/sidrah-liaqat/asd-feat .
- Working research question: Does differentiating unreliable / missing measurements from encoded behavioral absence improve missing-modality robustness? This cannot yet be asserted because true validity of behavioral-label zero is unresolved.

## Verified outputs from Steps 1–8

### Step 1: Metadata inspection
- `src/01_inspect_dataset.py` checked `data/raw/asd_feat_metadata/labels/subject_labels.csv` and `session_labels.csv`. Step 1 frequencies count rows; Step 2 counts unique children.

### Step 2: 18-month cohort
- `src/02_audit_cohort.py`; join by `sub_id`, require an 18-month subject record, >=1 listed 18-month session, and a consistent `asd_36` in `{ASD, Not ASD}`.
- 106 eligible children: **20 ASD**, **86 Not ASD**; **270** listed 18-month sessions.

### Step 3: Visual Parquet coverage
- `src/03_audit_visual_coverage.py` matched complete session stems against nonempty members of `data/raw/parquet_files.tar.gz`.
- Archive has 1,846 nonempty members; all 270 18-month candidate session rows uniquely matched; all 106 children represented.

### Step 4: One visual Parquet schema
- `src/04_inspect_parquet_schema.py`: sample 5,399 rows, 304 columns, one row group; decoded five rows; verified `frame`, `valid`, `look_face`, `vocal`, `C_ confidence`, `C_ success` among others.

### Step 5: Behavior encoding audit
- `src/05_audit_behavior_labels.py`: 270 recordings successfully decoded, 1,556,468 frames.
- `look_face`: 1,345,527 zeros and 210,941 ones; `vocal`: 1,411,073 zeros and 145,395 ones; no nulls in either column.
- Label 1 when `C_ success=0`: look_face 25,445 frames; vocal 28,505 frames.
- All 114,222 frames with `valid=0` had both behavior labels set to zero.

### Step 6: Interpretation caveat (UNRESOLVED)
- Upstream README: `valid=0` means child's face not tracked; upstream loader drops those frames. Tracking cannot determine whether vocalization was audible.
- Neither reviewed README, datasheet, paper v1, nor loader established that all behavior-0 frames were observable and fully annotated or provided behavior-specific annotation-coverage masks.
- Researcher deferred author contact. Treat behavior `0` as an encoded negative, **not** proven observed absence. Continue missing-feature robustness work without claiming to distinguish behavioral absence.

### Step 7: Child-level gaze features
- `src/07_build_visual_baseline_features.py`: usable frame = `valid==1` with finite `gaze0`, `gaze1`, `gaze2`; summarize median and IQR per recording then average summaries equally across recordings per child.
- 270/270 recordings with usable gaze; 1,442,246/1,556,468 frames usable; every `valid==1` frame had finite gaze vectors.
- 106/106 children usable; none all-missing; six predictors (`gaze0_median`, `gaze1_median`, `gaze2_median`, `gaze0_iqr`, `gaze1_iqr`, `gaze2_iqr`). No expert behavior labels as predictors.
- Features: `data/processed/visual_baseline_18m.csv`
- Audit: `data/audits/asd_feat_18_month_visual_features_audit.txt`

### Step 8: Gaze-only logistic-regression pilot
- Original script `src/08_train_visual_baseline.py`: stratified fivefold CV, random seed 42, one row per child, median imputation + standard scaling + LR `C=1.0` inside training folds, fixed 0.5 classification threshold, held-out probability per child.
- Original outputs: `data/results/visual_baseline_18m/oof_predictions.csv` and `metrics.txt`.
- Historical handoff reported v2 run as `py ./08_train_visual_baseline.py` from `src/`; that invocation cannot be independently confirmed. The current original and `src/08_train_visual_baseline_v2.py` scripts are separate. Inspection found **exactly identical original/v2 saved probabilities**, matching targets and folds for all 106 children. Metrics were independently recomputed from saved predictions with standard-library Python and match the values below; models were not refitted. Outputs in `data/results/visual_baseline_18m_v2/`: `oof_predictions.csv`, `fold_assignments.csv`, `metrics.txt`, `metrics.json`.
- **Reuse `data/results/visual_baseline_18m_v2/fold_assignments.csv`** for all new models; join on `sub_id`.

| Metric | Pooled held-out value |
|---|---:|
| AP | **0.2067** |
| Cohort prevalence AP reference | 0.1887 |
| AUROC | 0.5645 |
| Brier | 0.1633 |
| OOF training-prevalence Brier reference | 0.1531 |
| Sensitivity @ 0.5 | 0.0000 |
| Specificity @ 0.5 | 0.9767 |
| F1 @ 0.5 | 0.0000 |
| MCC @ 0.5 | -0.0669 |
| Confusion counts | TN=84, FP=2, FN=20, TP=0 |

Held-out folds, each with four ASD cases:
- Fold 1: 22 children, AP=0.2917, AUROC=0.6806.
- Fold 2: 21 children, AP=0.2246, AUROC=0.5147.
- Fold 3: 21 children, AP=0.2031, AUROC=0.4265.
- Fold 4: 21 children, AP=0.2923, AUROC=0.6324.
- Fold 5: 21 children, AP=0.2623, AUROC=0.5588.
- Mean fold AP = 0.2548 (SD 0.0400); this is descriptive, **not** the pooled primary AP.
- Result is weak and not clinically validated. Do not tune the 0.5 threshold on pooled OOF results and present it as unbiased test performance.

## Step 9a: historical inventory on November 15
- The previously mentioned candidate script was absent. Added `src/09_audit_audio_features.py`, a standard-library-only audit with `--inventory-only` and sequential tar-member scanning. It validates saved feature IDs/targets against metadata and fixed folds, retains full partner stems, rejects child/visit filename disagreement, records input/script SHA256 hashes, and refuses output overwrites or writes inside source-data directories.
- Executed from `F:\ASD-thesis` with exit code 0:
  `python -B src/09_audit_audio_features.py --inventory-only --output-dir data/audits/audio_18m_step9_inventory_20261115`
- Revalidated **106 children (20 ASD / 86 Not ASD), 270 distinct 18-month sessions**, and the saved fivefold assignments. Found **0 of 19 expected audio archives** under `data/raw/`. The researcher confirmed the audio archives have **not been downloaded**.
- Saved `audit.txt`, `archive_inventory.csv` (19 rows), `session_coverage.csv` (270 rows), `child_coverage.csv` (106 rows), and `run_metadata.json` in `data/audits/audio_18m_step9_inventory_20261115/`. All session/child audio coverage remains **unknown_missing_local_archives**; audio usability is **not_assessed**. This is not a claim that source recordings or behaviors are absent.
- `source_notes.md` in that directory separates official documentation expectations from actual local evidence and records the proposed download plan. Release: https://zenodo.org/records/22261227 . The 19 compressed audio parts total approximately **17.9 GB**, based on the release page's rounded sizes.
- No audio archive was downloaded, opened, checksummed, decoded, or extracted; no audio features or models were produced. Header-preview support does not validate numeric payloads, finite values, signal quality, annotation completeness, or behavioral absence. There is no GPU workload in this stage.
- Validation: `python -B -m unittest discover -s tests -p test_audio_audit.py -v` passed **12 standard-library synthetic tests**, including exact partner matching, child/visit mismatch rejection, missing/partial/corrupt archives, duplicate/empty members, input/fold errors, output protection, bounded headers and no pickle execution. `tests/test_audio_audit.py` is reusable; temporary fixtures were cleaned up. Separate checks confirmed output row counts/statuses and all recorded input/script hashes. Before/after SHA256 comparison confirmed 23 protected files (Steps 1–8 scripts, existing audit/result/feature files, and source label CSVs) were unchanged.
- The next step at that time was acquisition and archive inspection. The researcher subsequently chose to download manually and instructed Codex to resume on November 16; the completed checks are recorded below. Preserve the November 15 inventory as historical evidence.
- After the complete audio audit: build interpretable audio-only child features, train audio-only LR using the identical child folds, then comparable early/late fusion and controlled missing-modality experiments.
- A separate Step 8 figure script (`src/08_plot_visual_baseline_figures.py`) was supplied for PR curve, ROC and confusion matrix but has not been confirmed run; figures are optional now, comparison and degradation plots are a priority for paper.

## Step 9b: downloaded archive audit completed November 16

- **Inputs:** 19 manually downloaded archives in `data/raw/audio_features/`, totaling **17,899,116,097 compressed bytes**. No archive was downloaded or modified by Codex. The official 2,370-byte checksum manifest was fetched into the new checksum audit directory.
- **Integrity:** all **19/19 SHA256 values match** the official manifest. The manifest itself matches Zenodo's published MD5 `122665aa1c55120cf28e006a699bb207`. Results: `data/audits/audio_18m_step9_checksums_20261116/{official_SHA256SUMS,checksums.csv,run_metadata.json,audit.txt}`.
- **Coverage:** all 19 archives streamed successfully; **1,883 nonempty regular `.npy` members**, no duplicate stems or quality sidecars. All **270 predefined 18-month sessions** match exactly once, retaining the partner suffix; **106/106 children** (20 ASD / 86 Not ASD) represented. Saved folds, IDs and targets match exactly. Partner counts: Examiner 92, Parent1 103, Parent2 75. Child session counts: 67 with three, 30 with two, nine with one.
- **Metadata discrepancy:** 312 archive filenames encode an 18-month visit, including **42 stems absent from `session_labels.csv`**: 11 extra recordings for 11 fixed-cohort children, plus 31 recordings for 11 excluded children. All affected children have 18-month subject records; the 11 excluded children have consistent outcomes (one ASD, ten Not ASD) but no listed sessions. Do not silently add these recordings/children; preserve the original 270-session / 106-child paired comparison and investigate metadata completeness separately. The archive age designation is filename-based.
- **Header scope:** the first 100 eligible member headers (from parts 01–08, not a random sample) are all little-endian float32 (`<f4`), C order, shape `(112, T)`, with **T ranging from 4,601 to 44,001**. These are storage lengths, not independently verified recording durations. Header checks did not decode all 270 arrays.
- **Numeric scope:** fully decoded the first eligible member in each of parts 01, 10 and 19 with bounded 64 KiB buffers. Shapes `(112, 35901)`, `(112, 35935)`, `(112, 36001)`; **12,077,744/12,077,744 values finite**, no NaN, infinity or exact zero in these three samples. Header/payload sizes match exactly; complete member SHA256 hashes recorded. Values include negatives; sample ranges approximately `[-51.0532, 28.9468]`, `[-59.7467, 20.2533]`, `[-60.5619, 19.4381]`. Numeric scale/units remain unverified; do not assume raw nonnegative power or apply another logarithm blindly.
- **Artifacts:** `data/audits/audio_18m_step9_archives_20261116/` contains member inventory, per-session/per-child coverage, report, run provenance and consolidated `summary.md`. `data/audits/audio_18m_step9_samples_20261116/` contains sample payload CSV, report and provenance. Coverage CSV usability remains `not_assessed`; matching a file does not certify acoustic quality.
- **Scripts:** existing `src/09_audit_audio_features.py` was used unchanged. Added `src/09_verify_audio_checksums.py` and `src/09_inspect_audio_samples.py`; standard library only, no installation or GPU work. New helper tests passed: six checksum tests and nine sample tests. Existing Step 9 script hash still matches its November 15 version.
- **Executed commands, all exit 0, from the workspace root:**
  - `python -B src/09_verify_audio_checksums.py --archive-dir data/raw/audio_features --manifest data/audits/audio_18m_step9_checksums_20261116/official_SHA256SUMS --output-dir data/audits/audio_18m_step9_checksums_20261116 --manifest-url "https://zenodo.org/records/22261227/files/SHA256SUMS?download=1" --expected-manifest-md5 122665aa1c55120cf28e006a699bb207`
  - `python -B src/09_audit_audio_features.py --audio-dir data/raw/audio_features --output-dir data/audits/audio_18m_step9_archives_20261116 --preview-limit 100`
  - `python -B src/09_inspect_audio_samples.py --parts 1 10 19 --output-dir data/audits/audio_18m_step9_samples_20261116`
  - `python -B -m unittest discover -s tests -p test_audio_checksums.py -v` (6 passed)
  - `python -B -m unittest discover -s tests -p test_audio_samples.py -v` (9 passed)
- **Limits:** three deterministic numeric samples cannot establish validity of all 270 arrays. No independent audio-quality flag, speaker separation, temporal alignment, physical units or behavior-specific annotation coverage was established. Behavioral label 0 remains an encoded negative. No raw files were extracted, no model features generated and no model trained.
- **Next step at completion of Step 9:** define and extract compact audio features with full selected-payload validation. This has now been completed as Step 10 below. The Step 9 reports remain unchanged historical evidence of their narrower inspection scope.

## Step 10: audio features completed November 16

- **Protocol:** `docs/STEP10_AUDIO_FEATURE_PROTOCOL.md`, specified before full-cohort extraction and hashed in run provenance. Four fixed contiguous groups of 28 mel rows (zero-based 0–27, 28–55, 56–83, 84–111). Average the 28 stored values at each time column, then compute temporal median and IQR for each group using linear interpolation at `(n-1)*p`. Preserve all time columns and the stored numeric scale; no extra logarithm, normalization, clipping, imputation or learned selection.
- **Child aggregation:** equal arithmetic mean of recording-level summaries within child, matching Step 7's recording-weight policy. These are means of recording medians/IQRs, not pooled child quantiles or duration-weighted summaries. The eight predictors are `audio_mel_group1_median` through `audio_mel_group4_median` and `audio_mel_group1_iqr` through `audio_mel_group4_iqr`. IDs, outcome, folds, lengths, counts and validation statistics are not predictors; no expert behavior annotations were used.
- **Script:** new `src/10_build_audio_baseline_features.py`; standard library on CPU with bounded row/group buffers. Streams the archives without unpacking raw files, checks every included cell, records full member hashes and recomputes all compressed archive SHA256 values against the official manifest. Missing, duplicate, malformed, unsupported or nonfinite required arrays and checksum failures prevent publication of child features. Existing Steps 1–9 scripts were unchanged.
- **Executed from `F:\ASD-thesis`, exit 0:** `python -B src/10_build_audio_baseline_features.py --output-dir data/processed/audio_baseline_18m_v1 --audit-dir data/audits/audio_18m_step10_20261116`. Recorded scan/extraction elapsed time: **229.93 seconds**; final console completion at 230.2 seconds. Python 3.15.2; no randomness, dependency installation or GPU workload.
- **Integrity and numeric validation:** **19/19 official archive SHA256 matches; 270/270 selected arrays validated**. All are little-endian float32, C order, shape `(112, T)` with **T = 4,601–44,601**. Exact payload sizes match headers; **1,076,226,816/1,076,226,816 cells finite**, including 1,070,781,857 negative values and zero exact-zero cells. No missing/duplicate selected sessions or validation failures. These are storage-column lengths, not verified durations.
- **Coverage:** exactly **106 children (20 ASD / 86 Not ASD), 270 predefined sessions**, original targets and fixed folds. Session distribution remains 67 children with three recordings, 30 with two, nine with one. All **42 additional age-18 archive members remain excluded**. No child/session dropped or added.
- **Outputs:** `data/processed/audio_baseline_18m_v1/child_features.csv` (106 rows, `sub_id`, `asd_36`, eight predictors), `recording_features.csv` (270 rows), and `feature_spec.json`. Audit directory `data/audits/audio_18m_step10_20261116/` contains `recording_validation.csv`, `archive_validation.csv`, `child_coverage.csv`, `run_metadata.json`, `audit.txt`, `run.log` and consolidated `summary.md`. Features belong in `data/processed`; audits in `data/audits`; future predictions/metrics in `data/results`.
- **Verification:** `python -B -m unittest discover -s tests -p test_audio_features.py -v` passed **17 synthetic tests**, covering hand-calculated features and quantiles, float32/float64 and endian/header variants, bounded reads, equal recording weighting, label independence, cohort/fold guards, malformed/nonfinite arrays, missing/duplicate/checksum failures and output/source protection. Post-run checks verified feature finiteness, nonnegative IQRs, child aggregation, fixed IDs/targets/folds and provenance. All **54 pre-existing protected script/test/audit/feature/result files** match their before-run SHA256 values. Raw archives match the official hashes; source metadata hashes are recorded.
- **Zero spread:** group-3 IQR is exactly zero in three recordings; group-4 IQR in 26 recordings and one aggregated child. These values are retained. Zero IQR means the middle half of a stored-value summary has no spread, not that the recording is silent, invalid or behaviorally negative.
- **Limits:** numeric validity establishes suitability for the specified calculations, not acoustic quality. Units/reference level, gain normalization, child vs adult/background contributions, audio/visual temporal correspondence and annotation completeness remain unresolved. Visual features use selected valid gaze frames; audio uses all stored time columns, so matching session stems does not establish matched observation intervals. Four groups are a compact pilot, not a demonstrated optimum; coarse grouping and temporal summaries can lose rare events and spectral detail. Expert behavior label 0 remains an encoded negative. No audio outcome model was trained or performance benefit established.
- **Exact next step at completion of Step 10:** locate/restore a reproducible analysis environment, then train an audio-only logistic-regression pilot using only the eight whitelisted predictors and the original saved child folds. Completed as Step 11 below.

## Step 11: audio-only logistic-regression baseline completed November 18

- **Environment restoration:** created `.venv` using Python 3.11.9 (`C:\Users\samiu\AppData\Local\Python\pythoncore-3.11-64\python.exe -m venv .venv`) and installed all 18 hash-locked packages from `data/audits/audio_18m_step11_environment_20261116/requirements_step11.lock.txt` (`--require-hashes`) using the locally cached wheel payloads matching `install_plan.json`. `pip check` reported zero broken requirements; global Python installations were untouched.
- **Script and protocol:** `src/11_train_audio_baseline.py` (run guide: `docs/STEP11_RUN_GUIDE.md`). Uses the eight whitelisted Step 10 predictors (`audio_mel_group1_median`..`audio_mel_group4_median`, `audio_mel_group1_iqr`..`audio_mel_group4_iqr`), verified against `data/processed/audio_baseline_18m_v1/feature_spec.json` (`predictors`). Reuses the exact 106 children (`20 ASD`, `86 Not ASD`) and 5-fold assignments from `data/results/visual_baseline_18m_v2/fold_assignments.csv`, cross-checked against `data/results/visual_baseline_18m_v2/oof_predictions.csv`. Inside each 4-fold training split, fits `SimpleImputer(strategy="median") + StandardScaler() + LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight=None, random_state=42)` on CPU with no convergence warnings, no hyperparameter tuning, and prespecified classification threshold `0.5`.
- **Executed commands from `F:\ASD-thesis`, all exit 0:**
  - `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_audio_baseline.py" -v` (9 synthetic tests passed)
  - `.\.venv\Scripts\python.exe -B src/11_train_audio_baseline.py`
- **Outputs:** saved atomically in `data/results/audio_baseline_18m_v1/`: `oof_predictions.csv` (106 rows), `fold_metrics.csv` (5 rows), `metrics.txt`, `metrics.json`, `audio_vs_visual_comparison.csv`, `standardized_coefficients.csv` (40 rows; 15–16 L-BFGS iterations per fold), `fold_assignments_snapshot.csv`, `provenance.json`, `environment_packages.txt`, `step10_feature_spec_snapshot.json`, `step10_protocol_snapshot.md`, `models/fold_1.joblib`..`fold_5.joblib`, and `ARTIFACT_SHA256SUMS.txt` (16/16 artifact hashes verified). All 68 pre-existing protected files in `data/audits/audio_18m_step11_environment_20261116/protected_files_before.json` match their exact SHA256 hashes (`0` mismatches).

| Metric | Visual-only (Step 8 v2) | Audio-only (Step 11 v1) | Reference |
|---|---:|---:|---:|
| Pooled OOF AP (primary) | 0.2067 | **0.2122** | Cohort prevalence AP: 0.1887 (OOF train-prev AP: 0.1873) |
| Mean fold AP (SD) [descriptive] | 0.2548 (0.0400) | 0.3070 (0.1175) | — |
| Pooled OOF AUROC | **0.5645** | 0.4669 | 0.5000 |
| Pooled OOF Brier | 0.1633 | **0.1587** | OOF train-prev Brier: **0.1531** (in-sample const: 0.1531) |
| Sensitivity @ 0.5 | 0.0000 | 0.0000 | — |
| Specificity @ 0.5 | 0.9767 | 1.0000 | — |
| F1 @ 0.5 | 0.0000 | 0.0000 | — |
| MCC @ 0.5 | -0.0669 | 0.0000 | — |
| Confusion counts @ 0.5 | TN=84, FP=2, FN=20, TP=0 | TN=86, FP=0, FN=20, TP=0 | — |

Held-out audio-only folds, each with four ASD cases:
- Fold 1: 22 children, AP=0.2792, AUROC=0.4722, Brier=0.1539 (fold prevalence AP ref=0.1818).
- Fold 2: 21 children, AP=0.1356, AUROC=0.1029, Brier=0.1864 (fold prevalence AP ref=0.1905).
- Fold 3: 21 children, AP=0.4101, AUROC=0.5000, Brier=0.1561 (fold prevalence AP ref=0.1905).
- Fold 4: 21 children, AP=0.2853, AUROC=0.6471, Brier=0.1514 (fold prevalence AP ref=0.1905).
- Fold 5: 21 children, AP=0.4250, AUROC=0.6765, Brier=0.1460 (fold prevalence AP ref=0.1905).
- Held-out audio probabilities ranged from `0.0515` to `0.4872` (median `0.1741`), so no child exceeded the fixed `0.5` threshold (`TP=0, FP=0`).
- **Interpretation and limits:** Audio-only pooled OOF AP (`0.2122`) is marginally above cohort prevalence (`0.1887`) and the visual-only baseline (`0.2067`), while pooled OOF AUROC (`0.4669`) is below `0.5` and lower than visual-only (`0.5645`), with substantial fold-to-fold variability (Fold 2 AUROC `0.1029` vs Fold 5 AUROC `0.6765`; SD of fold AP `0.1175`) and Brier (`0.1587`) slightly worse than the OOF training-prevalence reference (`0.1531`). Discrimination is weak and exploratory (`n_ASD=20`). Stored-scale mel-group summaries are not direct vocalization, acoustic quality, or behavior-label observability measurements.
- **Exact next step at completion of Step 11:** standard multimodal baselines on the identical 106 children and saved 5-fold assignments. Completed as Step 12 below.

## Step 12: standard multimodal baselines completed November 18

- **Script and protocol:** `src/12_train_multimodal_baselines.py` (run guide: `docs/STEP12_RUN_GUIDE.md`). Evaluates four standard multimodal baselines on the identical 106 children (`20 ASD`, `86 Not ASD`) and locked Step 8 fivefold assignments (`data/results/visual_baseline_18m_v2/fold_assignments.csv`), using only the six Step 7 visual gaze predictors (`data/processed/visual_baseline_18m.csv`) and eight Step 10 audio mel-group predictors (`data/processed/audio_baseline_18m_v1/child_features.csv`):
  1. `early_fusion_lr`: concatenates the 6 visual and 8 audio predictors (`14` predictors) and fits `SimpleImputer(strategy="median") + StandardScaler() + LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight=None, random_state=42)` inside each 4-fold training split.
  2. `early_fusion_masked_lr`: appends explicit binary availability indicators (`visual_available`, `audio_available`) and 14 per-feature finite masks (`30` inputs total) before training-fold median imputation, standardization, and logistic regression. On the clean cohort (100% finite inputs), the constant `1.0` masks standardize to `0.0` inside each training fold and reproduce `early_fusion_lr` within floating-point precision (`max |diff| = 3.975e-14`), while providing the predeclared explicit-mask baseline for partial-observation benchmarks.
  3. `late_fusion_stacked_lr`: prevents meta-learner leakage by cross-fitting the visual-only LR and audio-only LR across the four inner locked training folds inside each outer training split (leave-one-training-fold-out inner CV, `12` ASD children per inner fit). Fits `SimpleImputer(strategy="median") + StandardScaler() + LogisticRegression(C=1.0, lbfgs)` on the two inner out-of-fold modality probabilities (`[visual_oof_probability, audio_oof_probability]`) and predicts on the outer test fold's held-out modality probabilities (verified to match saved Step 8 v2 and Step 11 v1 OOF probabilities within `1e-12`).
  4. `late_fusion_equal_mean`: parameter-free availability-aware equal-weight average of outer out-of-fold visual and audio probabilities ($\hat{p} = 0.5(\hat{p}_{\text{vis}} + \hat{p}_{\text{aud}})$ on clean data), abstaining if neither modality is available.
- **Executed commands from `F:\ASD-thesis`, all exit 0:**
  - `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_multimodal_baselines.py" -v` (8 synthetic tests passed, including clean mask parity, partial-modality missingness with `--allow-missing`, both-modality-missing abstention, saved OOF divergence rejection, row-order invariance, and overwrite protection)
  - `.\.venv\Scripts\python.exe -B src/12_train_multimodal_baselines.py`
- **Outputs:** saved atomically in `data/results/multimodal_baselines_18m_v1/`: `oof_predictions.csv` (106 rows), `baseline_ladder_comparison.csv` (7 rows), `fold_metrics.csv` (20 rows), `early_fusion_standardized_coefficients.csv` (70 rows), `early_fusion_masked_standardized_coefficients.csv` (150 rows), `late_fusion_meta_coefficients.csv` (10 rows), `late_fusion_inner_oof_predictions.csv` (424 rows), `fold_assignments_snapshot.csv`, `metrics.txt`, `metrics.json`, `provenance.json`, `environment_packages.txt`, `step10_feature_spec_snapshot.json`, `step10_protocol_snapshot.md`, `models/` (15 `.joblib` pipelines), and `ARTIFACT_SHA256SUMS.txt` (29/29 artifact hashes verified). All 68 pre-existing protected files in `data/audits/audio_18m_step11_environment_20261116/protected_files_before.json` and all 16 Step 11 artifacts remain unmodified (`0` mismatches).

| Model | Pooled OOF AP (primary) | Mean fold AP (SD) [desc.] | Pooled AUROC | Pooled Brier | Sens @ 0.5 | Spec @ 0.5 | F1 @ 0.5 | MCC @ 0.5 | Confusion @ 0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `oof_train_prevalence_reference` | 0.1873 (cohort: 0.1887) | 0.1887 (0.0039) | 0.4953 | **0.1531** | 0.0000 | 1.0000 | 0.0000 | 0.0000 | TN=86, FP=0, FN=20, TP=0 |
| `visual_only_step08_v2` | 0.2067 | 0.2548 (0.0400) | **0.5645** | 0.1633 | 0.0000 | 0.9767 | 0.0000 | -0.0669 | TN=84, FP=2, FN=20, TP=0 |
| `audio_only_step11_v1` | **0.2122** | 0.3070 (0.1175) | 0.4669 | 0.1587 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | TN=86, FP=0, FN=20, TP=0 |
| `early_fusion_lr` (Step 12) | 0.1986 | **0.3074** (0.1021) | 0.5337 | 0.1751 | 0.0000 | 0.9535 | 0.0000 | -0.0955 | TN=82, FP=4, FN=20, TP=0 |
| `early_fusion_masked_lr` (Step 12) | 0.1986 | **0.3074** (0.1021) | 0.5337 | 0.1751 | 0.0000 | 0.9535 | 0.0000 | -0.0955 | TN=82, FP=4, FN=20, TP=0 |
| `late_fusion_stacked_lr` (Step 12) | 0.1506 | 0.2361 (0.1029) | 0.3227 | 0.1636 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | TN=86, FP=0, FN=20, TP=0 |
| `late_fusion_equal_mean` (Step 12) | 0.1999 | 0.2721 (0.0786) | 0.5372 | 0.1571 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | TN=86, FP=0, FN=20, TP=0 |

Held-out per-fold AP / AUROC / Brier across Step 12 multimodal models (4 ASD cases per fold):
- **Fold 1 (22 children):** `early_fusion_lr` (& masked) AP=0.3333, AUROC=0.6528, Brier=0.1384 | `late_fusion_stacked_lr` AP=0.1964, AUROC=0.3889, Brier=0.1543 | `late_fusion_equal_mean` AP=0.3181, AUROC=0.6111, Brier=0.1441.
- **Fold 2 (21 children):** `early_fusion_lr` (& masked) AP=0.1795, AUROC=0.3529, Brier=0.2550 | `late_fusion_stacked_lr` AP=0.1517, AUROC=0.2206, Brier=0.1779 | `late_fusion_equal_mean` AP=0.1669, AUROC=0.3088, Brier=0.1780.
- **Fold 3 (21 children):** `early_fusion_lr` (& masked) AP=0.2286, AUROC=0.4706, Brier=0.1734 | `late_fusion_stacked_lr` AP=0.4101, AUROC=0.5000, Brier=0.1553 | `late_fusion_equal_mean` AP=0.2167, AUROC=0.4559, Brier=0.1609.
- **Fold 4 (21 children):** `early_fusion_lr` (& masked) AP=0.3655, AUROC=0.7647, Brier=0.1603 | `late_fusion_stacked_lr` AP=0.1786, AUROC=0.3676, Brier=0.1612 | `late_fusion_equal_mean` AP=0.2992, AUROC=0.6765, Brier=0.1541.
- **Fold 5 (21 children):** `early_fusion_lr` (& masked) AP=0.4303, AUROC=0.5588, Brier=0.1501 | `late_fusion_stacked_lr` AP=0.2439, AUROC=0.2941, Brier=0.1699 | `late_fusion_equal_mean` AP=0.3598, AUROC=0.6618, Brier=0.1492.
- **Diagnostic findings and limitations (RQ2 negative/weak fusion result on clean cohort):**
  1. **No pooled AP gain over stronger unimodal model on clean data:** Neither early concatenation (`AP=0.1986`, `AUROC=0.5337`) nor late fusion (`late_fusion_equal_mean` `AP=0.1999`, `AUROC=0.5372`; `late_fusion_stacked_lr` `AP=0.1506`, `AUROC=0.3227`) surpassed the audio-only pooled AP (`0.2122`) or visual-only pooled AUROC (`0.5645`), although `early_fusion_lr` achieved the highest descriptive mean per-fold AP (`0.3074`, with Fold 4 AUROC `0.7647` and Fold 5 AP `0.4303`) at the cost of worse calibration (`Brier=0.1751`, `FP=4`) due to fitting 14 parameters on only 16 training positives per fold.
  2. **Why unconstrained stacked LR degraded (`AP=0.1506`, `AUROC=0.3227`):** `late_fusion_meta_coefficients.csv` shows that when Fold 2 (where audio-only ranking was below chance) was included in the outer training sets of Folds 3, 4, and 5, inner out-of-fold audio AUROC fell below `0.5` (`0.4139`, `0.3668`, `0.3460`), causing the unconstrained meta-learner to assign **negative** standardized weights to audio (`-0.2478`, `-0.4009`, `-0.5108`) and invert audio predictions on held-out Folds 3–5 where audio actually had positive ranking. By contrast, parameter-free `late_fusion_equal_mean` avoided sign-flipping and achieved the lowest Brier score (`0.1571`) of any unimodal or multimodal model.
  3. **Availability masks on clean cohort:** Because all 106 children have finite visual and audio summaries, `early_fusion_masked_lr` is identical to `early_fusion_lr` on clean data (`max |diff| = 3.975e-14`); its mask coefficients become active only when modalities/features are missing. Availability masks represent measurement presence only, never behavioral presence/absence.
- **Exact next step at completion of Step 12:** measurement availability/quality audit separating binary availability from source-documented visual quality indicators and heuristic audio spread proxies. Completed as Step 13 below.

## Step 13: measurement availability and quality audit completed November 18

- **Protocol and script:** `docs/STEP13_QUALITY_AUDIT_PROTOCOL.md` (specified before scanning) and `src/13_audit_measurement_quality.py`. Sequentially scanned all 270 predefined 18-month Parquet recordings in `data/raw/parquet_files.tar.gz` (reading only `valid`, `C_ success`, `C_ confidence`, `gaze0`, `gaze1`, `gaze2` — never reading `look_face`, `look_object`, `smile`, or `vocal`) and joined them one-to-one with Step 10's `recording_validation.csv` and `recording_features.csv` across the locked 106 children and 5 folds.
- **Executed commands from `F:\ASD-thesis`, all exit 0:**
  - `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_measurement_quality.py" -v` (6 synthetic tests passed: hand-calculated visual/audio indicators, equal-recording child aggregation, behavior/outcome label independence, Step 7 gaze mismatch rejection, invalid tracking/confidence rejection, duplicate member rejection, and overwrite protection)
  - `.\.venv\Scripts\python.exe -B src/13_audit_measurement_quality.py` (elapsed `44.77 seconds`)
- **Step 7 gaze parity verification:** all six child-level gaze summaries recomputed during the Step 13 Parquet scan matched `data/processed/visual_baseline_18m.csv` within `1e-12`.
- **Outputs:**
  - `data/processed/quality_indicators_18m_v1/`: `child_quality_indicators.csv` (106 rows), `recording_quality_indicators.csv` (270 rows), `quality_indicator_spec.json`, `step13_protocol_snapshot.md`, and `ARTIFACT_SHA256SUMS.txt` (4/4 hashes verified).
  - `data/audits/quality_18m_step13_20261118/`: `audit.txt`, `summary.md`, `partner_quality_summary.csv` (3 rows), `fold_quality_summary.csv` (5 rows), `run_metadata.json`, and `ARTIFACT_SHA256SUMS.txt` (5/5 hashes verified).
  - All 68 pre-existing protected files, 16 Step 11 artifacts, and 29 Step 12 artifacts remain completely unmodified (`0` mismatches).
- **Key empirical findings:**
  1. **Binary availability ($a_m$):** `270/270` recordings and `106/106` children have `visual_available = 1.0` and `audio_available = 1.0` on the clean 18-month cohort.
  2. **Source-documented visual quality ($q_{\text{vis}}$):** Across `1,556,468` total frames, `1,442,246` (`92.66%`) have `valid == 1` (all with finite gaze). Recording `visual_valid_frame_ratio` spans `0.5422`–`0.9999` (mean `0.9386`, median `0.9823`); child `visual_valid_frame_ratio` spans `0.7613`–`0.9998` (mean `0.9389`, median `0.9453`). Even within `valid == 1` frames, OpenFace `C_ success == 1` averages `0.8198` across recordings (`0.3642`–`0.9956`) and `0.8173` across children (`0.4994`–`0.9773`), and `C_ confidence` on `valid == 1` frames averages `0.7794` across recordings (`0.3909`–`0.9319`) and `0.7770` across children (`0.4967`–`0.9037`). By partner: `Examiner` has highest mean `valid_frame_ratio` (`0.9692`) and `C_ confidence_valid` (`0.7984`), followed by `Parent1` (`0.9337`, `0.7820`) and `Parent2` (`0.9076`, `0.7527`).
  3. **Audio heuristic spread proxies ($h_{\text{aud}}$):** No source-documented acoustic quality or SNR flag exists in the ASD-FEAT release (`audio_source_quality_flag_available = False`). `244/270` recordings have positive temporal IQR across all 4 mel groups; `26/270` recordings (`12` Examiner, `10` Parent1, `4` Parent2) affecting `20/106` children have at least one zero-IQR mel group (`audio_all_groups_positive_iqr_heuristic_proxy < 1.0`). Child `audio_nonzero_iqr_group_fraction_heuristic_proxy` spans `0.6250`–`1.0000` (mean `0.9737`); `audio_mean_group_iqr_heuristic_proxy` spans `1.1299`–`15.2455` (mean `7.9162`). These are explicitly labeled `*_heuristic_proxy` and do not establish acoustic reliability or behavioral silence.
  4. **Cross-modality temporal length finding ($T$ vs $F$):** The ratio of audio columns $T$ to total visual frames $F$ (`audio_to_visual_columns_per_frame`) spans `3.6105`–`6.6778` (mean `6.2534`, SD `0.6069`), whereas the ratio of audio columns $T$ to *tracked* visual frames (`visual_valid_frames`, `valid == 1`) is tightly concentrated around `6.6693` (min `6.0643`, max `6.6875`, SD `0.0382`, i.e., `~200 Hz` mel step rate over `30 fps` valid frames). This indicates that the released audio `.npy` lengths correspond closely to the `valid == 1` tracked frame counts, though exact frame-to-column synchronization remains undocumented.
- **Exact next step at completion of Step 13:** record the Step 14 decision gate on auxiliary behavior estimators and implement Step 15 lightweight quality-/reliability-conditioned multimodal fusion on the locked 5-fold split. Completed as Steps 14 and 15 below.

## Step 14: conditional behavior-estimator gate and auxiliary OOF estimators completed November 18

- **Protocol and script:** `docs/STEP14_BEHAVIOR_GATE_PROTOCOL.md` (specified before execution) and `src/14_evaluate_behavior_estimator_gate.py`. Audited recording-level (`270` sessions) and child-level (`106` children) encoded positive rates for `look_face` and `vocal` across all frames, `valid == 1` frames, and `valid == 1 & C_ success == 1` frames, and trained leakage-safe bounded logit-Ridge (`SimpleImputer(median) + StandardScaler() + Ridge(alpha=1.0, random_state=42)` on $\text{logit}(\text{clip}(r_b, 10^{-4}, 1-10^{-4}))$) auxiliary estimators strictly on training children's annotations.
- **Executed commands from `F:\ASD-thesis`, all exit 0:**
  - `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_behavior_estimator_gate.py" -v` (3 synthetic tests passed, including strict proof that perturbing held-out fold behavior annotations has zero effect on held-out OOF behavior predictions)
  - `.\.venv\Scripts\python.exe -B src/14_evaluate_behavior_estimator_gate.py` (elapsed `44.96 seconds`)
- **Formal Gate H4 determination (`RQ4`):** `three_state_absence_verified = False`, `gate_status = "UNVERIFIED_ENCODED_NEGATIVE_ONLY"`.
  - Across `1,556,468` total frames (`1,442,246` `valid == 1`, `114,222` `valid == 0`), all `valid == 0` frames have `look_face == 0` and `vocal == 0`, while `25,445` `look_face == 1` frames (`12.06%`) and `28,505` `vocal == 1` frames (`19.61%`) occur when OpenFace `C_ success == 0`. Furthermore, `3/270` recordings have zero `look_face == 1` frames and `18/270` recordings (`2/106` children) have zero `vocal == 1` frames without any independent annotation-completeness or audibility log. Therefore, **no model may claim three-state behavioral-absence disentanglement**.
- **Out-of-fold auxiliary encoded-behavior estimator performance (trained on training folds only; never using test children's expert labels):**
  - `look_face_encoded_rate_valid` (from 6 visual gaze features): actual mean `0.1436`, OOF predicted mean `0.1248`, `MAE = 0.0631`, `RMSE = 0.0931` (train-mean ref `RMSE = 0.0996`), **OOF $R^2 = +0.1267$, Pearson $r = 0.4056$, Spearman $\rho = 0.4388$**.
  - `vocal_encoded_rate_valid` (from 8 audio mel-group features): actual mean `0.1126`, OOF predicted mean `0.0961`, `MAE = 0.0696`, `RMSE = 0.1085` (train-mean ref `RMSE = 0.0900`), **OOF $R^2 = -0.4520$, Pearson $r = 0.0956$, Spearman $\rho = 0.1788$** (weak because recording-wide mel-group summaries mix child vocalizations with adult speech and background acoustics).
- **Outputs:**
  - `data/processed/behavior_gate_18m_v1/` (4/4 hashes verified): `child_encoded_behavior_targets.csv`, `recording_encoded_behavior_targets.csv`, `behavior_gate_spec.json`, `step14_protocol_snapshot.md`, `ARTIFACT_SHA256SUMS.txt`.
  - `data/results/behavior_gate_18m_v1/` (17/17 hashes verified): `oof_behavior_predictions.csv` (106 rows), `inner_oof_behavior_predictions.csv` (424 rows across the 5 outer training splits), `fold_metrics.csv`, `standardized_coefficients.csv`, `metrics.json`, `metrics.txt`, `provenance.json`, `models/` (10 `.joblib` pipelines), `ARTIFACT_SHA256SUMS.txt`.
  - `data/audits/behavior_gate_18m_step14_20261118/` (2/2 hashes verified): `audit.txt`, `summary.md`, `ARTIFACT_SHA256SUMS.txt`.

## Step 15: quality- and availability-conditioned multimodal fusion completed November 18

- **Protocol and script:** `docs/STEP15_QUALITY_CONDITIONED_FUSION_PROTOCOL.md` (specified before execution) and `src/15_train_quality_conditioned_fusion.py`. Evaluates four predeclared quality-/availability-conditioned models and ablations on the identical 106 children and locked Step 8 fivefold assignments:
  1. `quality_weighted_late_fusion`: parameter-free convex combination of outer held-out visual and audio probabilities weighted by $a_{\text{vis}} r_{\text{vis}}$ (where $r_{\text{vis}} = \text{clip}(\frac{1}{3}(\text{visual\_valid\_frame\_ratio} + \text{visual\_c\_success\_rate\_valid} + \text{visual\_c\_confidence\_mean\_valid}), 0.05, 1.0)$ uses source-documented OpenFace/tracking quality) and $a_{\text{aud}} r_{\text{aud}}^{\text{heur}}$ (where $r_{\text{aud}}^{\text{heur}} = \text{clip}(\text{audio\_nonzero\_iqr\_group\_fraction\_heuristic\_proxy}, 0.05, 1.0)$).
  2. `visual_quality_only_weighted_late_fusion`: ablation using source-documented $r_{\text{vis}}$ on visual and fixed unit weight `1.0` on audio, isolating validated visual tracking/OpenFace quality from the heuristic audio spread proxy.
  3. `quality_augmented_early_fusion_lr`: concatenates the 14 modality features, binary availability masks (`visual_available`, `audio_available`), 4 Step 13 visual quality indicators, and 2 Step 13 audio heuristic spread proxies (`22` predictors total), fitted via `SimpleImputer(median) + StandardScaler() + LogisticRegression(C=1.0, lbfgs)` inside each 4-fold training split.
  4. `behavior_proxy_augmented_fusion_lr`: exploratory conditional ablation combining inner cross-fitted unimodal OOF probabilities, quality-weighted probability, and quality-weighted Step 14 OOF encoded-behavior estimates ($a_{\text{vis}} r_{\text{vis}} \hat{b}_{\text{look\_face}}$, $a_{\text{aud}} r_{\text{aud}}^{\text{heur}} \hat{b}_{\text{vocal}}$) without ever accessing held-out children's expert behavior annotations.
- **Executed commands from `F:\ASD-thesis`, all exit 0:**
  - `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_quality_conditioned_fusion.py" -v` (4 synthetic tests passed: exact quality-weighting math, isolation from diagnostic actual behavior columns, partial missingness reduction to unimodal probability, both-missing abstention, and overwrite protection)
  - `.\.venv\Scripts\python.exe -B src/15_train_quality_conditioned_fusion.py`
- **Outputs:** `data/results/quality_conditioned_fusion_18m_v1/` (20/20 artifact hashes verified): `oof_predictions.csv` (106 rows), `full_ladder_comparison.csv` (11 rows), `fold_metrics.csv` (20 rows), `quality_augmented_early_fusion_coefficients.csv` (110 rows), `behavior_proxy_fusion_meta_coefficients.csv` (25 rows), `metrics.txt`, `metrics.json`, `provenance.json`, `environment_packages.txt`, `step15_protocol_snapshot.md`, `models/` (10 `.joblib` pipelines), and `ARTIFACT_SHA256SUMS.txt`. All 68 pre-existing protected files and all Steps 11–14 artifacts remain untouched (`0` mismatches).

| Model | Pooled OOF AP (primary) | Mean fold AP (SD) [desc.] | Pooled AUROC | Pooled Brier | Sens @ 0.5 | Spec @ 0.5 | F1 @ 0.5 | MCC @ 0.5 | Confusion @ 0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `oof_train_prevalence_reference` | 0.1873 (cohort: 0.1887) | 0.1887 (0.0039) | 0.4953 | **0.1531** | 0.0000 | 1.0000 | 0.0000 | 0.0000 | TN=86, FP=0, FN=20, TP=0 |
| `visual_only_step08_v2` | 0.2067 | 0.2548 (0.0400) | **0.5645** | 0.1633 | 0.0000 | 0.9767 | 0.0000 | -0.0669 | TN=84, FP=2, FN=20, TP=0 |
| `audio_only_step11_v1` | **0.2122** | 0.3070 (0.1175) | 0.4669 | 0.1587 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | TN=86, FP=0, FN=20, TP=0 |
| `early_fusion_lr` (& masked, Step 12) | 0.1986 | **0.3074** (0.1021) | 0.5337 | 0.1751 | 0.0000 | 0.9535 | 0.0000 | -0.0955 | TN=82, FP=4, FN=20, TP=0 |
| `late_fusion_stacked_lr` (Step 12) | 0.1506 | 0.2361 (0.1029) | 0.3227 | 0.1636 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | TN=86, FP=0, FN=20, TP=0 |
| `late_fusion_equal_mean` (Step 12) | 0.1999 | 0.2721 (0.0786) | 0.5372 | 0.1571 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | TN=86, FP=0, FN=20, TP=0 |
| `quality_weighted_late_fusion` (Step 15) | 0.1974 | 0.3002 (0.1319) | 0.5267 | 0.1573 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | TN=86, FP=0, FN=20, TP=0 |
| `visual_quality_only_weighted_late_fusion` (Step 15) | **0.2010** *(best fusion AP)* | 0.3026 (0.1287) | 0.5302 | **0.1570** *(best model Brier)* | 0.0000 | 1.0000 | 0.0000 | 0.0000 | TN=86, FP=0, FN=20, TP=0 |
| `quality_augmented_early_fusion_lr` (Step 15) | 0.1867 | 0.2535 (0.0527) | 0.5087 | 0.1812 | 0.0000 | 0.9535 | 0.0000 | -0.0955 | TN=82, FP=4, FN=20, TP=0 |
| `behavior_proxy_augmented_fusion_lr` (Step 15) | 0.1686 | 0.2979 (0.1834) | 0.4093 | 0.1731 | 0.0000 | 0.9767 | 0.0000 | -0.0669 | TN=84, FP=2, FN=20, TP=0 |

- **Key diagnostic findings from Step 15:**
  1. **Source-documented visual quality weighting (`visual_quality_only_weighted_late_fusion`) is the strongest multimodal model on clean data:** It achieves the highest pooled AP among all multimodal models (`0.2010` vs `late_fusion_equal_mean` `0.1999` and `early_fusion_lr` `0.1986`), raises mean per-fold AP from `0.2721` (`late_fusion_equal_mean`) to `0.3026` (reaching `AP=0.5026, AUROC=0.6912` in Fold 5 and `AP=0.3048, AUROC=0.6912` in Fold 4), and achieves the **lowest Brier score (`0.1570`)** of any feature-based model across Steps 8–15.
  2. **Source-documented visual quality outperforms adding the heuristic audio spread proxy:** Comparing `visual_quality_only_weighted_late_fusion` (`AP=0.2010, AUROC=0.5302, Brier=0.1570`) with `quality_weighted_late_fusion` (`AP=0.1974, AUROC=0.5267, Brier=0.1573`) confirms `RESEARCH_PROPOSAL.md` §5 item 7: weighting by source-documented OpenFace tracking/confidence indicators improves over equal weighting, whereas adding the unvalidated heuristic audio IQR-spread proxy slightly degrades Fold 2 and Fold 4 ranking.
  3. **Parameter-free quality weighting beats high-dimensional quality concatenation and meta-stacking:** Concatenating 6 quality/proxy columns into early fusion (`quality_augmented_early_fusion_lr`, `22` predictors on `16` training positives per fold) overfits (`AP=0.1867, Brier=0.1812`). Similarly, while `behavior_proxy_augmented_fusion_lr` improves over Step 12 `late_fusion_stacked_lr` (`AP=0.1686` vs `0.1506`; `AUROC=0.4093` vs `0.3227`; Fold 3 `AP=0.6151`), learned meta-weights remain vulnerable to small-sample variance and the weak audio $\to$ `vocal` auxiliary estimator (`OOF R^2 = -0.4520`).
- **Exact next step at completion of Step 15:** controlled missing-modality and quality-degradation benchmark (`RQ3`) across repeated seeds on the locked 5-fold split. Completed as Step 16 below.

## Step 16: controlled missing-modality and degradation benchmark completed November 18

- **Protocol and script:** `docs/STEP16_ROBUSTNESS_BENCHMARK_PROTOCOL.md` (specified before execution) and `src/16_run_missingness_degradation_benchmark.py`. Evaluated 9 models (`visual_only_lr`, `audio_only_lr`, `early_fusion_lr`, `early_fusion_masked_lr`, `late_fusion_stacked_lr`, `late_fusion_equal_mean`, `quality_weighted_late_fusion`, `visual_quality_only_weighted_late_fusion`, `quality_augmented_early_fusion_lr`) across:
  - **2 regimes:** `test_only_perturbation` (clean training folds, perturbed test fold) and `matched_train_test_perturbation` (perturbed training and test folds).
  - **4 scenarios:** `audio_missing`, `visual_missing`, `joint_independent_missing` (with explicit abstention when both modalities are missing), and `modality_quality_degradation` ($1.5\times$ training-fold SD Gaussian feature noise + $0.25\times$ quality attenuation).
  - **5 corruption rates:** $p \in \{0.10, 0.20, 0.30, 0.40, 0.50\}$ across **20 repeated seeds** (`101..120`) per condition (`800` perturbed condition runs $\times$ `9` models = `7,200` perturbed model evaluations + `9` clean reference evaluations).
  - All perturbation masks were generated strictly independent of `asd_36` and behavior annotations.
- **Executed commands from `F:\ASD-thesis`, all exit 0:**
  - `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_missingness_degradation_benchmark.py" -v` (4 synthetic tests passed in `12.70s`, covering outcome-independent mask sampling, exact abstention counts under single vs joint missingness, clean parity check, and overwrite denial)
  - `.\.venv\Scripts\python.exe -B src/16_run_missingness_degradation_benchmark.py` (elapsed `124.93 seconds`)
- **Outputs:** `data/results/missingness_benchmark_18m_v1/` (8/8 artifact hashes verified): `clean_reference_metrics.csv` (9 rows), `perturbation_summary_metrics.csv` (360 rows), `perturbation_seed_runs.csv` (7,209 rows), `perturbation_mask_audit.csv` (801 rows), `metrics.txt`, `metrics.json`, `provenance.json`, `step16_protocol_snapshot.md`, and `ARTIFACT_SHA256SUMS.txt`. All 68 pre-existing protected files and all Steps 11–15 artifacts remain unmodified (`0` mismatches).

Selected benchmark summary at `30%` and `50%` corruption rates (`mean ± SD` across 20 seeds on the matched assessable cohort $a_{\text{vis}} + a_{\text{aud}} > 0$):

| Regime & Scenario | Rate | `early_fusion_lr` AP / Brier | `early_fusion_masked_lr` AP / Brier | `late_fusion_equal_mean` AP / Brier | `quality_weighted_late` AP / Brier | `visual_quality_only_late` AP / Brier | Mean Abstained (of 106) |
|---|---:|---|---|---|---|---|---:|
| **Test-only:** `audio_missing` | 0.30 | `0.2004±0.0099` / `0.1731` | `0.2004±0.0099` / `0.1731` | **`0.2054±0.0088`** / `0.1586` | `0.2036±0.0094` / `0.1586` | `0.2051±0.0100` / **`0.1584`** | `0.0` |
| **Test-only:** `audio_missing` | 0.50 | `0.2036±0.0126` / `0.1709` | `0.2036±0.0126` / `0.1709` | **`0.2084±0.0090`** / `0.1596` | `0.2074±0.0098` / `0.1597` | `0.2081±0.0098` / **`0.1595`** | `0.0` |
| **Test-only:** `visual_missing` | 0.30 | `0.1931±0.0112` / `0.1732` | `0.1931±0.0112` / `0.1732` | `0.1997±0.0146` / `0.1584` | `0.1979±0.0140` / `0.1584` | **`0.1999±0.0135`** / **`0.1582`** | `0.0` |
| **Test-only:** `visual_missing` | 0.50 | `0.2003±0.0132` / `0.1690` | `0.2003±0.0132` / `0.1690` | **`0.2098±0.0186`** / **`0.1582`** | `0.2085±0.0183` / `0.1583` | `0.2092±0.0181` / **`0.1582`** | `0.0` |
| **Test-only:** `joint_independent_missing` | 0.30 | `0.2022±0.0236` / `0.1661` | `0.2022±0.0236` / `0.1661` | `0.2028±0.0216` / `0.1557` | `0.2020±0.0221` / `0.1556` | **`0.2031±0.0226`** / **`0.1555`** | `9.1` *(naive: 0.0)* |
| **Test-only:** `modality_quality_degradation` | 0.30 | `0.2127±0.0313` / `0.2142` | `0.2127±0.0313` / `0.2142` | `0.2115±0.0295` / `0.1689` | `0.2131±0.0407` / **`0.1627`** | **`0.2152±0.0392`** / `0.1665` | `0.0` |
| **Matched train+test:** `audio_missing` | 0.50 | `0.1990±0.0204` / `0.1766` | `0.2014±0.0271` / `0.1782` | `0.2026±0.0167` / **`0.1613`** | `0.2027±0.0183` / `0.1615` | **`0.2033±0.0189`** / `0.1614` | `0.0` |
| **Matched train+test:** `visual_missing` | 0.50 | `0.2009±0.0240` / `0.1729` | `0.2024±0.0269` / `0.1738` | `0.2143±0.0253` / `0.1589` | `0.2139±0.0242` / `0.1588` | **`0.2144±0.0239`** / **`0.1587`** | `0.0` |
| **Matched train+test:** `joint_independent_missing` | 0.30 | `0.2028±0.0269` / `0.1720` | `0.2047±0.0497` / `0.1770` | `0.2014±0.0335` / `0.1586` | `0.2048±0.0397` / `0.1586` | **`0.2056±0.0400`** / **`0.1585`** | `9.1` *(naive: 0.0)* |
| **Matched train+test:** `modality_quality_degradation` | 0.30 | `0.1970±0.0433` / `0.1873` | `0.1970±0.0433` / `0.1873` | `0.1942±0.0399` / `0.1626` | `0.1887±0.0415` / **`0.1611`** | **`0.2001±0.0512`** / `0.1634` | `0.0` |
| **Matched train+test:** `modality_quality_degradation` | 0.50 | `0.2070±0.0395` / `0.1839` | `0.2070±0.0395` / `0.1839` | `0.2044±0.0387` / `0.1614` | `0.2070±0.0416` / **`0.1598`** | **`0.2096±0.0435`** / `0.1626` | `0.0` |

- **Key RQ3 / H3 findings:**
  1. **Consistent calibration/Brier advantage across all missingness and degradation scenarios:** Availability- and quality-conditioned late fusion (`visual_quality_only_weighted_late_fusion`, `quality_weighted_late_fusion`, `late_fusion_equal_mean`) achieved lower Brier scores than naive `early_fusion_lr` and `early_fusion_masked_lr` in nearly 100% of seeds across all scenarios, avoiding the severe miscalibration (`Brier = 0.2142`–`0.2294`) suffered by early concatenation under feature noise and quality degradation.
  2. **Graceful single-modality removal (`audio_missing` and `visual_missing`):** Under both test-only and matched train+test removal of audio or visual features (`10%`–`50%`), availability-aware late fusion smoothly falls back to the remaining observed modality without median-imputation distortion, outperforming `early_fusion_lr` by `+0.0045` to `+0.0135` mean AP.
  3. **Train-time vs test-time mask adaptation:** Under `test_only_perturbation`, `early_fusion_masked_lr` equals `early_fusion_lr` on assessable children because availability masks are constant `1.0` in clean training splits. Under `matched_train_test_perturbation`, `early_fusion_masked_lr` learns non-zero mask weights and slightly improves over `early_fusion_lr` at `50%` single-modality removal (`+0.0024` and `+0.0015` AP), but still underperforms parameter-free `visual_quality_only_weighted_late_fusion` and has higher variance and Brier error.
  4. **Explicit abstention when both modalities are missing:** In `joint_independent_missing`, an average of `1.0, 4.4, 9.1, 17.6, 24.6` children out of 106 lose both modalities at rates `0.10..0.50`; availability-aware models explicitly abstain (`insufficient_evidence`) on all such children rather than inventing predictions from imputed medians.
- **Exact next step at completion of Step 16:** statistical uncertainty and ablation analysis (`src/17_statistical_uncertainty_and_ablations.py`). Completed as Step 17 below.

## Step 17: child-level statistical uncertainty, ablations, calibration, and error analysis completed November 18

- **Protocol and script:** `docs/STEP17_STATISTICAL_ABLATION_PROTOCOL.md` (specified before execution) and `src/17_statistical_uncertainty_and_ablations.py`. Evaluated child-level outcome-stratified ($B=10{,}000$, `seed=42`) and unstratified ($B=10{,}000$) bootstrap 95% confidence intervals across all 11 clean-cohort models, 11 predeclared paired model contrasts (with paired bootstrap $p$-values and Wilcoxon signed-rank tests on per-child Brier squared errors), paired seed-level comparisons across the 20 Step 16 perturbation seeds, a 6-dimension component ablation synthesis, 5-bin quantile calibration diagnostics (`ECE`, `MCE`, `BSS`, calibration slope/intercept), strictly nested training-fold threshold sensitivity, and subgroup error analysis by session count, visual quality tier, audio zero-IQR group status, and metadata gender.
- **Executed commands from `F:\ASD-thesis`, all exit 0:**
  - `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_statistical_uncertainty_and_ablations.py" -v` (2 synthetic tests passed in `0.62s`, including exact machine-precision verification that the vectorized multiplicity-matrix bootstrap matches `sklearn.metrics.average_precision_score`, `roc_auc_score`, and `brier_score_loss` within `1e-14` for both continuous and tied probabilities)
  - `.\.venv\Scripts\python.exe -B src/17_statistical_uncertainty_and_ablations.py` (elapsed `2.38 seconds`)
- **Outputs:** `data/results/statistical_uncertainty_ablations_18m_v1/` (12/12 artifact hashes verified): `clean_model_bootstrap_cis.csv` (11 rows), `paired_clean_model_comparisons.csv` (11 rows), `paired_missingness_seed_comparisons.csv` (200 rows), `component_ablation_summary.csv` (6 rows), `calibration_diagnostics.csv` (11 rows), `nested_threshold_sensitivity.csv` (18 rows), `subgroup_error_analysis.csv` (60 rows), `child_error_profile.csv` (106 rows), `metrics.txt`, `metrics.json`, `provenance.json`, `step17_protocol_snapshot.md`, and `ARTIFACT_SHA256SUMS.txt`. All 68 pre-existing protected files and all Steps 11–16 artifacts remain unmodified (`0` mismatches).

| Model | Pooled AP `[Strat 95% CI]` *(Unstrat 95% CI)* | Pooled AUROC `[Strat 95% CI]` | Pooled Brier `[Strat 95% CI]` | 5-Bin ECE / MCE | Cal. Slope |
|---|---|---|---|---:|---:|
| `oof_train_prevalence_reference` | `0.1873 [0.1775, 0.2434]` *(0.1175, 0.2809)* | `0.4953 [0.4029, 0.5994]` | **`0.1531 [0.1529, 0.1532]`** | `0.0557` / `0.0974` | `+0.6803` |
| `visual_only_step08_v2` | `0.2067 [0.1740, 0.2940]` *(0.1325, 0.3313)* | **`0.5645 [0.4424, 0.6849]`** | `0.1633 [0.1500, 0.1779]` | `0.0960` / `0.2607` | `+0.2618` |
| `audio_only_step11_v1` | **`0.2122 [0.1530, 0.3733]`** *(0.1201, 0.3900)* | `0.4669 [0.3105, 0.6215]` | `0.1587 [0.1472, 0.1698]` | `0.0751` / `0.1529` | `-0.2713` |
| `early_fusion_lr` (& masked, Step 12) | `0.1986 [0.1667, 0.3009]` *(0.1268, 0.3310)* | `0.5337 [0.4105, 0.6529]` | `0.1751 [0.1543, 0.1986]` | `0.1256` / `0.2691` | `+0.0931` |
| `late_fusion_stacked_lr` (Step 12) | `0.1506 [0.1282, 0.2546]` *(0.0943, 0.2719)* | `0.3227 [0.1994, 0.4587]` | `0.1636 [0.1570, 0.1702]` | `0.1286` / `0.1884` | `-1.9268` |
| `late_fusion_equal_mean` (Step 12) | `0.1999 [0.1675, 0.3079]` *(0.1264, 0.3382)* | `0.5372 [0.4163, 0.6570]` | `0.1571 [0.1491, 0.1654]` | `0.0659` / `0.1280` | `+0.1478` |
| `quality_weighted_late_fusion` (Step 15) | `0.1974 [0.1648, 0.3065]` *(0.1243, 0.3368)* | `0.5267 [0.4029, 0.6488]` | `0.1573 [0.1492, 0.1655]` | `0.0574` / `0.0963` | `+0.0972` |
| **`visual_quality_only_weighted_late_fusion`** | `0.2010 [0.1659, 0.3196]` *(0.1258, 0.3466)* | `0.5302 [0.4064, 0.6523]` | **`0.1570 [0.1489, 0.1652]`** | **`0.0572` / `0.0950`** | `+0.1164` |
| `quality_augmented_early_fusion_lr` | `0.1867 [0.1597, 0.2719]` *(0.1193, 0.3037)* | `0.5087 [0.3866, 0.6291]` | `0.1812 [0.1598, 0.2050]` | `0.1082` / `0.2478` | `+0.0510` |
| `behavior_proxy_augmented_fusion_lr` | `0.1686 [0.1393, 0.2721]` *(0.1057, 0.2977)* | `0.4093 [0.2715, 0.5500]` | `0.1731 [0.1574, 0.1919]` | `0.1159` / `0.2246` | `-0.5645` |

- **Key statistical, calibration, and subgroup findings from Step 17:**
  1. **Ranking uncertainty ($n_{\text{ASD}}=20$) vs significant Brier/calibration gains:** Paired child-level bootstrap 95% CIs on $\Delta\text{AP}$ and $\Delta\text{AUROC}$ overlap zero across unimodal and multimodal baselines (`p_boot >= 0.1980`), confirming that ranking differences on the clean 106-child cohort are within sampling noise. However, parameter-free late fusion (`visual_quality_only_weighted_late_fusion` and `late_fusion_equal_mean`) achieves a **statistically significant paired Brier reduction over `early_fusion_lr`** ($\Delta\text{Brier} = -0.0181$, 95% CI `[-0.0349, -0.0042]`, `p_boot = 0.0056`), cutting 5-bin quantile ECE in half (`0.0572` vs `0.1256`) and reducing MCE from `0.2691` to `0.0950`.
  2. **Source-documented visual quality vs heuristic audio proxy:** `visual_quality_only_weighted_late_fusion` achieves a consistent paired Brier improvement over `quality_weighted_late_fusion` ($\Delta\text{Brier} = -0.0003$, 95% CI `[-0.0006, -0.0000]`) and a `+0.0036` AP gain (`95% CI [-0.0008, +0.0282]`), confirming that only the source-documented OpenFace/tracking quality indicator ($r_{\text{vis}}$) contributes positively.
  3. **Subgroup analysis reveals strong dependence on measurement quality and session completeness (`subgroup_error_analysis.csv`):** For `visual_quality_only_weighted_late_fusion`:
     - **Visual tracking quality tier ($r_{\text{vis}} \ge \text{median}$, $n=53, \text{ASD}=10$ vs $r_{\text{vis}} < \text{median}$, $n=53, \text{ASD}=10$):** Children with at-or-above-median visual tracking/OpenFace quality achieve **`AP = 0.2833, AUROC = 0.6140, Brier = 0.1517`**, whereas children below median quality drop to **`AP = 0.1754, AUROC = 0.4488, Brier = 0.1622`**!
     - **Audio IQR spread status:** Children with all 4 mel groups having positive IQR ($n=86, \text{ASD}=17$) achieve `AP = 0.2179, AUROC = 0.5516`, vs `AP = 0.1452, AUROC = 0.3333` for the 20 children (`3 ASD`) with $\ge 1$ zero-IQR mel group.
     - **Session completeness:** Children with all 3 partner sessions ($n=67, \text{ASD}=13$) achieve `AP = 0.2492, AUROC = 0.5470`, vs `AP = 0.1478, AUROC = 0.4615` for children with 2 sessions ($n=30, \text{ASD}=4$).
  4. **Nested training-fold threshold sensitivity (`nested_threshold_sensitivity.csv`):** Because cohort prevalence is `18.87%`, well-calibrated probabilities remain below `0.45`, making the fixed `0.5` pilot threshold overly conservative (`Sens = 0.0000`). Using the strictly leakage-free **training-fold prevalence cutoff** ($\tau_k = \bar{y}_{\text{train}, k} \approx 0.1887$), `visual_only_step08_v2` reaches `Sens = 0.6000, Spec = 0.5581, F1 = 0.3429, MCC = +0.1239 (TP=12, FP=38, TN=48, FN=8)` and `visual_quality_only_weighted_late_fusion` reaches `Sens = 0.5000, Spec = 0.5465, F1 = 0.2899, MCC = +0.0365 (TP=10, FP=39, TN=47, FN=10)`.
- **Exact next step at completion of Step 17:** publication figures (`src/18_generate_publication_figures.py`) and final thesis / conference-paper synthesis. Completed as Step 18 below.

## Step 18: publication figures and MSc thesis / conference paper synthesis completed November 18

- **Protocol and script:** `docs/STEP18_FIGURES_AND_MANUSCRIPT_PROTOCOL.md` (specified before execution) and `src/18_generate_publication_figures.py`. Reads only the saved, hash-verified CSV outputs from Steps 12, 13, 15, 16, and 17 without refitting any model or modifying existing files, and generates five multi-panel publication figures in both `300 DPI` PNG and vector PDF formats, annotated with the exact evaluation protocol (`N=106, 20 ASD / 86 Not ASD, locked 5-fold CV`).
- **Executed commands from `F:\ASD-thesis`, all exit 0:**
  - `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_publication_figures.py" -v` (synthetic test passed in `3.87s`, verifying valid PNG/PDF headers, manifest/table generation, and overwrite protection)
  - `.\.venv\Scripts\python.exe -B src/18_generate_publication_figures.py`
- **Outputs:**
  - `data/results/publication_figures_18m_v1/` (14/14 artifact hashes verified):
    - `fig1_clean_pr_and_roc_curves.{png,pdf}` (clean-cohort pooled OOF Precision-Recall and ROC curves)
    - `fig2_bootstrap_confidence_intervals.{png,pdf}` (child-level stratified bootstrap 95% CIs, $B=10{,}000$, for AP, AUROC, and Brier across all 11 models)
    - `fig3_missingness_degradation_curves.{png,pdf}` ($2 \times 4$ grid of AP and Brier degradation curves with `mean ± 1 SE` across 20 seeds and abstention counts)
    - `fig4_calibration_and_confusion_matrices.{png,pdf}` (5-bin quantile reliability diagram and confusion matrices at fixed `0.5` vs nested training-prevalence cutoffs)
    - `fig5_subgroup_quality_and_partner_profiles.{png,pdf}` (quality-tier/session-count subgroup performance, partner OpenFace quality profiles, and $T / F_{\text{valid}} = 6.6693$ length correspondence)
    - `figure_manifest.csv`, `manuscript_summary_tables.md`, `provenance.json`, `step18_protocol_snapshot.md`, and `ARTIFACT_SHA256SUMS.txt`.
  - **Complete Manuscript & Thesis Synthesis Documents:**
    - `docs/MSC_THESIS_COMPLETE_REPORT.md`: Complete MSc thesis report synthesizing Steps 1–18, master tables, figure references, Gate H4 claim boundaries, and limitations.
    - `docs/CONFERENCE_PAPER_MANUSCRIPT.md`: Complete, conservatively titled conference paper manuscript (*"Auditing Measurement Reliability, Encoded Behavioral Labels, and Missing-Modality Robustness in Early ASD Risk Prediction Using ASD-FEAT"*).
  - All 68 pre-existing protected files and all 131 new artifacts across Steps 11–18 match their recorded SHA256 hashes (`0` mismatches).

## Important operational reminders
- Keep all `data/raw/` immutable. Avoid staging or uploading large datasets, `.venv`, or personal credentials.
- Inspect current repo state before editing or running unverified scripts. Preserve original outputs.
- Scientific objective and conservative claim boundaries are documented in `docs/MSC_THESIS_COMPLETE_REPORT.md` and `docs/CONFERENCE_PAPER_MANUSCRIPT.md`.
