# ASD-FEAT Step 12 — Standard multimodal baselines (run guide & protocol)

**Scope:** Fixed 106-child cohort (`20 ASD` / `86 Not ASD`), 18-month visual gaze summaries (Step 7, six predictors) and 18-month audio mel-group summaries (Step 10, eight predictors) predicting `asd_36` on the locked Step 8 fivefold cross-validation split.

## Grounded preceding work

- **Step 8 (visual-only LR v2):** Six gaze predictors (`gaze0_median`..`gaze2_median`, `gaze0_iqr`..`gaze2_iqr`) in `data/processed/visual_baseline_18m.csv`; pooled OOF AP `0.2067`, AUROC `0.5645`, Brier `0.1633`. Saved child folds in `data/results/visual_baseline_18m_v2/fold_assignments.csv`.
- **Step 10 (audio features v1):** Eight mel-group predictors (`audio_mel_group1_median`..`audio_mel_group4_median`, `audio_mel_group1_iqr`..`audio_mel_group4_iqr`) in `data/processed/audio_baseline_18m_v1/child_features.csv`, specified in `docs/STEP10_AUDIO_FEATURE_PROTOCOL.md` and `feature_spec.json`.
- **Step 11 (audio-only LR v1):** Pooled OOF AP `0.2122`, AUROC `0.4669`, Brier `0.1587` in `data/results/audio_baseline_18m_v1/`.

## Standard multimodal baseline ladder evaluated in Step 12

All four models share the identical 106 children, locked fivefold assignments, prespecified `0.5` classification threshold, and training-only preprocessing (`SimpleImputer(strategy="median") + StandardScaler() + LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight=None, random_state=42)`):

1. **`early_fusion_lr` (Early Concatenation + LR):**
   Concatenates the six visual and eight audio predictors (`14` predictors total) and fits the pipeline inside each four-fold training split.
2. **`early_fusion_masked_lr` (Explicit Availability / Missingness-Mask Baseline):**
   Appends explicit binary modality-availability indicators (`visual_available`, `audio_available`) and per-feature finite indicators (`<feature>_observed` for all 14 features; `30` inputs total) before training-fold median imputation, standardization, and logistic regression. On the clean 18-month cohort where all 106 children have finite visual and audio summaries, the availability masks are constant (`1.0`), standardize to `0.0` inside each training fold, and yield exact numerical parity with `early_fusion_lr` while providing the predeclared explicit-mask baseline for partial-observation experiments.
3. **`late_fusion_stacked_lr` (Nested Cross-Fitted Stacking Meta-Learner LR):**
   Prevents meta-learner leakage by cross-fitting the visual-only LR and audio-only LR across the four inner locked training folds inside each outer training split (leave-one-training-fold-out inner CV, `12` ASD cases per inner fit). Fits `SimpleImputer(strategy="median") + StandardScaler() + LogisticRegression(C=1.0, lbfgs)` on the two inner out-of-fold modality probabilities (`[visual_oof_probability, audio_oof_probability]`) and predicts on the outer test fold's held-out modality probabilities.
4. **`late_fusion_equal_mean` (Availability-Aware Equal-Weight Late Fusion):**
   Combines outer out-of-fold visual and audio probabilities via equal-weight averaging over available modalities ($\hat{p} = (a_{\text{vis}}\hat{p}_{\text{vis}} + a_{\text{aud}}\hat{p}_{\text{aud}})/(a_{\text{vis}} + a_{\text{aud}})$), requiring zero meta-parameters and abstaining safely if neither modality is available.

## Execution commands (from repo root `F:\ASD-thesis`)

```powershell
# Run synthetic unit test suite (8 tests covering clean parity, missingness, abstention, and leakage guards)
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_multimodal_baselines.py" -v

# Execute Step 12 multimodal baselines on actual cohort and export auditable artifacts
.\.venv\Scripts\python.exe -B src/12_train_multimodal_baselines.py
```

## Expected inputs

```text
data/processed/visual_baseline_18m.csv
data/processed/audio_baseline_18m_v1/child_features.csv
data/processed/audio_baseline_18m_v1/feature_spec.json
data/results/visual_baseline_18m_v2/fold_assignments.csv
data/results/visual_baseline_18m_v2/oof_predictions.csv
data/results/audio_baseline_18m_v1/oof_predictions.csv
docs/STEP10_AUDIO_FEATURE_PROTOCOL.md
```

The script aborts if child IDs, outcomes, or folds disagree across any input table, if refitted outer unimodal predictions diverge from the saved Step 8 v2 or Step 11 v1 OOF probabilities, if nonfinite values appear on the clean cohort, or if the output directory already exists.

## Outputs (`data/results/multimodal_baselines_18m_v1/`, atomic publish)

```text
data/results/multimodal_baselines_18m_v1/
  oof_predictions.csv
  baseline_ladder_comparison.csv
  fold_metrics.csv
  early_fusion_standardized_coefficients.csv
  early_fusion_masked_standardized_coefficients.csv
  late_fusion_meta_coefficients.csv
  late_fusion_inner_oof_predictions.csv
  fold_assignments_snapshot.csv
  metrics.txt
  metrics.json
  provenance.json
  environment_packages.txt
  step10_feature_spec_snapshot.json
  step10_protocol_snapshot.md
  ARTIFACT_SHA256SUMS.txt
  models/
    early_fusion_lr_fold_1.joblib ... fold_5.joblib
    early_fusion_masked_lr_fold_1.joblib ... fold_5.joblib
    late_fusion_stacked_lr_fold_1.joblib ... fold_5.joblib
```
