# Step 17 statistical uncertainty, ablation, calibration, and error analysis protocol v1

Specified November 18, 2026 after completing Steps 8–16 on the locked 106-child (`20 ASD`, `86 Not ASD`) fivefold cross-validation cohort.

## 1. Scientific purpose and scope

`EXPERIMENT_PLAN.md` (Step 17), `RESEARCH_PROPOSAL.md` (§8), and `AGENTS.md` (Rules 8–10) require a comprehensive statistical uncertainty, ablation, calibration, and subgroup error analysis across the clean-cohort ladder (Steps 8, 11, 12, 15) and the 20-seed missing-modality / degradation benchmark (Step 16):

1. **Child-level resampling (`RESEARCH_PROPOSAL.md` §8):** All bootstrap confidence intervals and paired hypothesis tests resample at the **child level** ($N = 106$), never at the frame or recording level.
2. **Positive-case scarcity sensitivity ($n_{\text{ASD}} = 20$):** Report both **outcome-stratified** child-level bootstrap 95% confidence intervals ($B = 10{,}000$ resamples fixing 20 ASD and 86 Not ASD per draw so baseline AP prevalence is invariant at `20/106 = 0.1887`) and **unstratified** child-level bootstrap 95% confidence intervals ($B = 10{,}000$ resamples allowing prevalence to vary across draws) to show interval sensitivity.
3. **No test-tuned threshold leakage (`AGENTS.md` Rules 8–9):** In addition to the prespecified `0.5` pilot threshold, evaluate strictly **nested training-fold threshold selection** (choosing $\tau_k^*$ on inner cross-fitted OOF predictions inside each outer training split and applying $\tau_k^*$ to outer fold $k$) to explain why `0.5` yields zero sensitivity (`TP = 0`) when class prevalence is `18.87%` and how training-only threshold selection behaves.

## 2. Analyses and outputs

### 2.1 Child-level bootstrap confidence intervals (`clean_model_bootstrap_cis.csv`)
For all 11 clean-cohort models (`oof_train_prevalence_reference`, `visual_only_step08_v2`, `audio_only_step11_v1`, `early_fusion_lr_step12_v1`, `early_fusion_masked_lr_step12_v1`, `late_fusion_stacked_lr_step12_v1`, `late_fusion_equal_mean_step12_v1`, `quality_weighted_late_fusion`, `visual_quality_only_weighted_late_fusion`, `quality_augmented_early_fusion_lr`, `behavior_proxy_augmented_fusion_lr`), compute with $B = 10{,}000$ resamples (`seed = 42`):
- Point estimate, stratified bootstrap mean, SD, and 95% percentile CI (`[2.5%, 97.5%]`) for pooled OOF `AP`, `AUROC`, and `Brier`.
- Unstratified bootstrap 95% percentile CI for `AP`, `AUROC`, and `Brier`.

### 2.2 Paired model comparisons on clean and perturbed cohorts
- **`paired_clean_model_comparisons.csv`:** Paired stratified bootstrap ($B = 10{,}000$) for 11 predeclared model contrasts ($\Delta\text{AP}$, $\Delta\text{AUROC}$, $\Delta\text{Brier}$, 95% CIs of differences, two-sided bootstrap $p$-values, and paired Wilcoxon signed-rank $p$-values on child-level squared Brier errors $(y_i - \hat{p}_i)^2$).
- **`paired_missingness_seed_comparisons.csv`:** Across the 20 matched seeds in Step 16 (`test_only_perturbation` and `matched_train_test_perturbation`, rates `0.10..0.50`), compute paired mean differences, 95% CIs, win counts, and Wilcoxon signed-rank $p$-values comparing `visual_quality_only_weighted_late_fusion`, `quality_weighted_late_fusion`, `late_fusion_equal_mean`, and `early_fusion_masked_lr` against naive `early_fusion_lr`.

### 2.3 Six-dimension ablation synthesis (`component_ablation_summary.csv`)
1. **Modality ablation:** Visual-only vs Audio-only vs Multimodal fusion.
2. **Fusion scheme ablation:** Early concatenation (`14` params) vs Nested stacked late fusion (`2` meta-params) vs Equal-weight late fusion (`0` meta-params).
3. **Explicit availability-mask ablation:** `early_fusion_masked_lr` vs `early_fusion_lr` under clean, test-only missingness, and matched train+test missingness.
4. **Quality/reliability representation ablation:** Equal weights (`1.0, 1.0`) vs Source-documented visual quality only ($r_{\text{vis}}, 1.0$) vs Combined visual + heuristic audio proxy ($r_{\text{vis}}, r_{\text{aud}}^{\text{heur}}$) vs Concatenated quality features (`quality_augmented_early_fusion_lr`).
5. **Auxiliary encoded-behavior estimator ablation:** `behavior_proxy_augmented_fusion_lr` vs `late_fusion_stacked_lr` and `visual_quality_only_weighted_late_fusion`.
6. **Three-state presence/absence/unknown representation gate:** `UNVERIFIED_ENCODED_NEGATIVE_ONLY` (not claimed).

### 2.4 Calibration and nested threshold diagnostics
- **`calibration_diagnostics.csv`:** Brier score, Brier Skill Score (`BSS` vs `oof_train_prevalence_reference`), 5-bin quantile Expected Calibration Error (`ECE`), Maximum Calibration Error (`MCE`), logistic calibration intercept and slope, and probability range.
- **`nested_threshold_sensitivity.csv`:** Compares fixed `0.5` threshold against strictly nested training-fold Youden-$J$ and training-fold prevalence (`~0.188`) thresholds applied out-of-fold (`Sensitivity`, `Specificity`, `F1`, `MCC`, `TP`, `FP`, `TN`, `FN`).

### 2.5 Subgroup and child-level error analysis
- **`subgroup_error_analysis.csv`:** Stratified OOF metrics (`n_children`, `n_asd`, `ap`, `auroc`, `brier`, `mae_prob`) by session count (`1`, `2`, `3` recordings), visual quality tier (below vs above median $r_{\text{vis}}$), audio zero-IQR group status (`any_zero_iqr` vs `all_positive_iqr`), and metadata gender (`Male`, `Female`).
- **`child_error_profile.csv`:** Per-child held-out predictions, residuals, Brier losses, and rank positions across models (`106` rows).
