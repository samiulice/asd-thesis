# MSc Thesis Complete Synthesis Report (Steps 1–18)

The [full-length thesis report](../papers/msc_thesis/thesis.pdf) incorporates the November 23 validation corrections. The November 18 synthesis below is retained as a historical record.

**Finalized Conservative Thesis Title:**  
*Reliability- and Availability-Aware Multimodal Learning and Missing-Modality Benchmarking for Early Autism Spectrum Disorder Risk Prediction Using 18-Month ASD-FEAT Observations*  
*(Working Proposal Title Retained for Provenance: Behavior-Preserving Reliability-Aware Multimodal Learning for Robust Early Autism Spectrum Disorder Risk Prediction Using ASD-FEAT)*

**Date:** November 18, 2026  
**Workspace:** `F:\ASD-thesis`  
**Cohort & Holdout Design:** `106` eligible children (`20 ASD`, `86 Not ASD` at 36 months), `270` metadata-listed 18-month sessions across `3` interaction partners (`Examiner`: 92, `Parent1`: 103, `Parent2`: 75), evaluated via locked stratified 5-fold child-level cross-validation (`seed = 42`, `4 ASD` children per held-out fold).

---

## 1. Executive Summary and Scientific Claim Boundaries

This MSc thesis investigated whether lightweight multimodal machine learning on 18-month behavioral recording features from the public **ASD-FEAT** release ([Zenodo 10.5281/zenodo.22261227](https://zenodo.org/records/22261227)) can predict 36-month autism spectrum disorder outcome (`asd_36`: `ASD` vs `Not ASD`) while distinguishing **measurement availability**, **signal tracking/quality indicators**, and **encoded behavioral annotations**.

### Core Empirical Conclusions (RQ1–RQ4)

1. **Unimodal & Standard Multimodal Clean-Cohort Signal (RQ1 & RQ2 — Steps 7–12):**
   - Compact 18-month child-level visual gaze summaries (`6` predictors: `gaze0..2` median/IQR over `valid == 1` frames) and stored-scale audio mel-spectrogram group summaries (`8` predictors: `audio_mel_group1..4` median/IQR) carry weak, exploratory out-of-fold discrimination on the 106-child cohort:
     - `visual_only_step08_v2`: pooled OOF `AP = 0.2067` (stratified 95% bootstrap CI `[0.1740, 0.2940]`; cohort prevalence reference `0.1887`), `AUROC = 0.5645 [0.4424, 0.6849]`, `Brier = 0.1633 [0.1500, 0.1779]`.
     - `audio_only_step11_v1`: pooled OOF `AP = 0.2122 [0.1530, 0.3733]`, `AUROC = 0.4669 [0.3105, 0.6215]`, `Brier = 0.1587 [0.1472, 0.1698]`.
   - Standard multimodal baselines (`Step 12`) do not surpass the stronger unimodal point AP on clean data (`early_fusion_lr` `AP = 0.1986`, `AUROC = 0.5337`, `Brier = 0.1751`; `late_fusion_equal_mean` `AP = 0.1999`, `AUROC = 0.5372`, `Brier = 0.1571`). Unconstrained nested stacking (`late_fusion_stacked_lr` `AP = 0.1506`, `AUROC = 0.3227`) degrades substantially because below-chance inner audio ranking in Fold 2 induces negative meta-weights on audio in outer Folds 3–5.

2. **Measurement Availability, Source-Documented Quality, and Label Semantics Audit (RQ4 Gate H4 — Steps 5, 6, 13, 14):**
   - **Formal Gate H4 Determination (`three_state_absence_verified = False`):** Across all `1,556,468` visual frames in the 270 sessions, all `114,222` untracked frames (`valid == 0`) are coded `0` for both `look_face` and `vocal`, while `25,445` `look_face == 1` frames (`12.06%`) and `28,505` `vocal == 1` frames (`19.61%`) occur when OpenFace `C_ success == 0`. Furthermore, `3/270` recordings (`look_face`) and `18/270` recordings / `2/106` children (`vocal`) have zero positive frames without any independent annotation-completeness or audibility log. Consequently, binary label `0` is an **encoded negative**, not a verified behavioral absence, and three-state behavioral-absence disentanglement claims are formally rejected.
   - **Visual Source-Documented Quality vs Audio Heuristic Proxies (`Step 13`):** Visual Parquet tables provide three bounded $[0, 1]$ tracking/OpenFace indicators (`visual_valid_frame_ratio` child mean `0.9389`, `visual_c_success_rate_valid` mean `0.8173`, `visual_c_confidence_mean_valid` mean `0.7770`), whereas the audio release provides no source acoustic quality flag (`audio_source_quality_flag_available = False`) and exposes only heuristic spread proxies (`26/270` recordings across `20/106` children have $\ge 1$ zero-IQR mel group).
   - **Cross-Modality Temporal Length Discovery (`Step 13`):** While the ratio of audio mel columns $T$ to *total* visual frames $F$ varies widely (`3.6105`–`6.6778`, `SD = 0.6069`), the ratio of audio columns $T$ to *tracked* visual frames (`valid == 1`) is tightly concentrated at `median = 6.6693` (`SD = 0.0382`, matching a `200 Hz` mel step rate over `30 fps` `valid == 1` frames).
   - **Metadata Discrepancy (`Step 9b`):** The 19 checksum-verified audio archives contain `42` additional age-18 `.npy` members absent from `session_labels.csv` (`11` extra recordings for `11` fixed-cohort children and `31` recordings for `11` excluded children); these were kept strictly excluded to preserve the predefined 270-session / 106-child paired comparison.

3. **Quality-Conditioned Fusion & Controlled Missing-Modality Robustness (RQ3 & H3 — Steps 15–17):**
   - Weighting late fusion by source-documented visual tracking/OpenFace quality ($r_{\text{vis}}$) with unit audio weight (`visual_quality_only_weighted_late_fusion`, `Step 15`) achieves the **highest multimodal clean-cohort AP (`0.2010`, mean fold AP `0.3026`)** and the **lowest Brier score (`0.1570`), lowest 5-bin ECE (`0.0572`), and lowest MCE (`0.0950`)** of any feature-based model across Steps 8–15, outperforming both equal weighting (`AP = 0.1999, Brier = 0.1571`) and the addition of the heuristic audio spread proxy (`quality_weighted_late_fusion` `AP = 0.1974, Brier = 0.1573`, paired $\Delta\text{Brier} = -0.0003$, 95% CI `[-0.0006, -0.0000]`).
   - Paired child-level bootstrap testing ($B = 10{,}000$, `Step 17`) confirms a **statistically significant Brier reduction** for `visual_quality_only_weighted_late_fusion` over `early_fusion_lr` ($\Delta\text{Brier} = -0.0181$, 95% CI `[-0.0349, -0.0042]`, `p_boot = 0.0056`), while $\Delta\text{AP}$ CIs overlap zero given $n_{\text{ASD}} = 20$.
   - Across the 20-seed missing-modality and degradation benchmark (`Step 16`: `7,209` total model runs across `2` regimes, `4` scenarios, and `5` corruption rates `0.10..0.50`), availability- and quality-conditioned late fusion explicitly abstains when both modalities are missing (`1.0` to `24.6` children on average in `joint_independent_missing`), avoids the severe miscalibration (`Brier = 0.2142`–`0.2294`) of `early_fusion_lr` under feature noise/degradation, and improves mean AP by `+0.0045` to `+0.0135` under 30%–50% single-modality removal.
   - **Subgroup Quality Stratification (`Step 17`):** For `visual_quality_only_weighted_late_fusion`, children at or above median visual tracking quality ($r_{\text{vis}} \ge \text{median}, n=53, \text{ASD}=10$) achieve **`AP = 0.2833, AUROC = 0.6140, Brier = 0.1517`**, whereas children below median quality ($n=53, \text{ASD}=10$) drop to **`AP = 0.1754, AUROC = 0.4488, Brier = 0.1622`**.

---

## 2. Staged Experimental Architecture and Reproducibility Map

| Stage | Script | Protocol / Guide | Primary Output Directory | Key Verified Result |
|---|---|---|---|---|
| **Steps 1–7** | `src/01_*.py`..`07_*.py` | `EXPERIMENT_PLAN.md` | `data/processed/visual_baseline_18m.csv` | `106` children (`20 ASD`, `86 Not ASD`), `270` sessions, `6` gaze features |
| **Step 8** | `src/08_train_visual_baseline_v2.py` | `PROJECT_STATUS.md` | `data/results/visual_baseline_18m_v2/` | Locked 5 folds; `AP=0.2067`, `AUROC=0.5645`, `Brier=0.1633` |
| **Step 9** | `src/09_*.py` | `EXPERIMENT_PLAN.md` | `data/audits/audio_18m_step9_*_20261116/` | `19/19` archive SHA256 matches; `270` unique session matches; `42` extra age-18 stems identified |
| **Step 10** | `src/10_build_audio_baseline_features.py` | `docs/STEP10_AUDIO_FEATURE_PROTOCOL.md` | `data/processed/audio_baseline_18m_v1/` | `1,076,226,816` finite float32 cells validated; `8` mel-group features |
| **Step 11** | `src/11_train_audio_baseline.py` | `docs/STEP11_RUN_GUIDE.md` | `data/results/audio_baseline_18m_v1/` | Audio-only LR: `AP=0.2122`, `AUROC=0.4669`, `Brier=0.1587` |
| **Step 12** | `src/12_train_multimodal_baselines.py` | `docs/STEP12_RUN_GUIDE.md` | `data/results/multimodal_baselines_18m_v1/` | Early (`AP=0.1986`), Masked (`AP=0.1986`), Stacked (`AP=0.1506`), Equal-Late (`AP=0.1999`, `Brier=0.1571`) |
| **Step 13** | `src/13_audit_measurement_quality.py` | `docs/STEP13_QUALITY_AUDIT_PROTOCOL.md` | `data/processed/quality_indicators_18m_v1/` | Visual `valid`/`C_success`/`C_confidence` vs audio heuristic proxies; $T/F_{\text{valid}} = 6.6693$ |
| **Step 14** | `src/14_evaluate_behavior_estimator_gate.py` | `docs/STEP14_BEHAVIOR_GATE_PROTOCOL.md` | `data/results/behavior_gate_18m_v1/` | Gate H4 closed (`three_state_absence_verified=False`); OOF `look_face` $r=0.4056$, `vocal` $r=0.0956$ |
| **Step 15** | `src/15_train_quality_conditioned_fusion.py` | `docs/STEP15_QUALITY_CONDITIONED_FUSION_PROTOCOL.md` | `data/results/quality_conditioned_fusion_18m_v1/` | `visual_quality_only_weighted_late_fusion`: `AP=0.2010`, `Brier=0.1570` (best multimodal AP & Brier) |
| **Step 16** | `src/16_run_missingness_degradation_benchmark.py` | `docs/STEP16_ROBUSTNESS_BENCHMARK_PROTOCOL.md` | `data/results/missingness_benchmark_18m_v1/` | `7,209` runs (2 regimes $\times$ 4 scenarios $\times$ 5 rates $\times$ 20 seeds) |
| **Step 17** | `src/17_statistical_uncertainty_and_ablations.py` | `docs/STEP17_STATISTICAL_ABLATION_PROTOCOL.md` | `data/results/statistical_uncertainty_ablations_18m_v1/` | $B=10{,}000$ child-level bootstrap CIs, paired tests, 6 ablations, calibration & subgroup profiles |
| **Step 18** | `src/18_generate_publication_figures.py` | `docs/STEP18_FIGURES_AND_MANUSCRIPT_PROTOCOL.md` | `data/results/publication_figures_18m_v1/` | `5` multi-panel figures (`PNG` + `PDF`) and manuscript tables |

---

## 3. Master Results Tables

### 3.1 Clean-Cohort Baseline and Quality-Conditioned Ladder ($N = 106$, `20 ASD`, `86 Not ASD`)

| Model | Pooled AP `[Strat 95% CI]` | Mean Fold AP (SD) | Pooled AUROC `[Strat 95% CI]` | Pooled Brier `[Strat 95% CI]` | 5-Bin ECE / MCE | Cal. Slope |
|---|---:|---:|---:|---:|---:|---:|
| `oof_train_prevalence_reference` | `0.1873 [0.1775, 0.2434]` | `0.1887 (0.0039)` | `0.4953 [0.4029, 0.5994]` | **`0.1531 [0.1529, 0.1532]`** | `0.0557` / `0.0974` | `+0.6803` |
| `visual_only_step08_v2` | `0.2067 [0.1740, 0.2940]` | `0.2548 (0.0400)` | **`0.5645 [0.4424, 0.6849]`** | `0.1633 [0.1500, 0.1779]` | `0.0960` / `0.2607` | `+0.2618` |
| `audio_only_step11_v1` | **`0.2122 [0.1530, 0.3733]`** | `0.3070 (0.1175)` | `0.4669 [0.3105, 0.6215]` | `0.1587 [0.1472, 0.1698]` | `0.0751` / `0.1529` | `-0.2713` |
| `early_fusion_lr` (Step 12) | `0.1986 [0.1667, 0.3009]` | **`0.3074 (0.1021)`** | `0.5337 [0.4105, 0.6529]` | `0.1751 [0.1543, 0.1986]` | `0.1256` / `0.2691` | `+0.0931` |
| `early_fusion_masked_lr` (Step 12) | `0.1986 [0.1667, 0.3009]` | **`0.3074 (0.1021)`** | `0.5337 [0.4105, 0.6529]` | `0.1751 [0.1543, 0.1986]` | `0.1256` / `0.2691` | `+0.0931` |
| `late_fusion_stacked_lr` (Step 12) | `0.1506 [0.1282, 0.2546]` | `0.2361 (0.1029)` | `0.3227 [0.1994, 0.4587]` | `0.1636 [0.1570, 0.1702]` | `0.1286` / `0.1884` | `-1.9268` |
| `late_fusion_equal_mean` (Step 12) | `0.1999 [0.1675, 0.3079]` | `0.2721 (0.0786)` | `0.5372 [0.4163, 0.6570]` | `0.1571 [0.1491, 0.1654]` | `0.0659` / `0.1280` | `+0.1478` |
| `quality_weighted_late_fusion` (Step 15) | `0.1974 [0.1648, 0.3065]` | `0.3002 (0.1319)` | `0.5267 [0.4029, 0.6488]` | `0.1573 [0.1492, 0.1655]` | `0.0574` / `0.0963` | `+0.0972` |
| **`visual_quality_only_weighted_late_fusion` (Step 15)** | **`0.2010 [0.1659, 0.3196]`** | `0.3026 (0.1287)` | `0.5302 [0.4064, 0.6523]` | **`0.1570 [0.1489, 0.1652]`** | **`0.0572` / `0.0950`** | `+0.1164` |
| `quality_augmented_early_fusion_lr` (Step 15) | `0.1867 [0.1597, 0.2719]` | `0.2535 (0.0527)` | `0.5087 [0.3866, 0.6291]` | `0.1812 [0.1598, 0.2050]` | `0.1082` / `0.2478` | `+0.0510` |
| `behavior_proxy_augmented_fusion_lr` (Step 15) | `0.1686 [0.1393, 0.2721]` | `0.2979 (0.1834)` | `0.4093 [0.2715, 0.5500]` | `0.1731 [0.1574, 0.1919]` | `0.1159` / `0.2246` | `-0.5645` |

### 3.2 Subgroup Error and Quality Stratification (`visual_quality_only_weighted_late_fusion`)

| Subgroup Dimension | Subgroup Level | Children ($n$) | ASD ($n_{\text{ASD}}$) | Prevalence | Pooled AP | Pooled AUROC | Pooled Brier | Mean Abs. Prob. Error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **All Children** | Full cohort | 106 | 20 | 0.1887 | `0.2010` | `0.5302` | `0.1570` | `0.3029` |
| **Visual Quality Tier ($r_{\text{vis}}$)** | **At or above median ($r_{\text{vis}} \ge 0.8529$)** | **53** | **10** | **0.1887** | **`0.2833`** | **`0.6140`** | **`0.1517`** | **`0.2981`** |
| **Visual Quality Tier ($r_{\text{vis}}$)** | Below median ($r_{\text{vis}} < 0.8529$) | 53 | 10 | 0.1887 | `0.1754` | `0.4488` | `0.1622` | `0.3077` |
| **Audio Spread Proxy** | **All 4 mel groups positive IQR** | **86** | **17** | **0.1977** | **`0.2179`** | **`0.5516`** | `0.1613` | `0.3069` |
| **Audio Spread Proxy** | Any zero-IQR mel group | 20 | 3 | 0.1500 | `0.1452` | `0.3333` | `0.1386` | `0.2856` |
| **Session Completeness** | **3 partner sessions** | **67** | **13** | **0.1940** | **`0.2492`** | **`0.5470`** | `0.1589` | `0.3046` |
| **Session Completeness** | 2 partner sessions | 30 | 4 | 0.1333 | `0.1478` | `0.4615` | `0.1236` | `0.2757` |
| **Session Completeness** | 1 partner session | 9 | 3 | 0.3333 | `0.3833` | `0.5000` | `0.2537` | `0.3806` |
| **Metadata Gender** | Male | 50 | 11 | 0.2200 | `0.3023` | `0.6061` | `0.1681` | `0.3125` |
| **Metadata Gender** | Female | 56 | 9 | 0.1607 | `0.1526` | `0.4539` | `0.1471` | `0.2943` |

---

## 4. Guide to Publication Figures (`data/results/publication_figures_18m_v1/`)

1. **[fig1_clean_pr_and_roc_curves.png](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig1_clean_pr_and_roc_curves.png)** ([PDF](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig1_clean_pr_and_roc_curves.pdf)): Pooled out-of-fold Precision-Recall and ROC curves across the primary unimodal, standard fusion, and visual-quality-weighted late fusion models.
2. **[fig2_bootstrap_confidence_intervals.png](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig2_bootstrap_confidence_intervals.png)** ([PDF](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig2_bootstrap_confidence_intervals.pdf)): Child-level outcome-stratified 95% bootstrap confidence intervals ($B = 10{,}000$) for `AP`, `AUROC`, and `Brier` across all 11 models.
3. **[fig3_missingness_degradation_curves.png](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig3_missingness_degradation_curves.png)** ([PDF](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig3_missingness_degradation_curves.pdf)): $2 \times 4$ panel grid of `AP` and `Brier` degradation curves (`mean ± 1 SE` across 20 seeds) under `audio_missing`, `visual_missing`, `joint_independent_missing`, and `modality_quality_degradation`.
4. **[fig4_calibration_and_confusion_matrices.png](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig4_calibration_and_confusion_matrices.png)** ([PDF](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig4_calibration_and_confusion_matrices.pdf)): 5-bin quantile reliability diagram (`ECE`/`MCE`) and confusion matrices comparing the fixed `0.5` pilot cutoff (`TP = 0`) with the strictly nested training-fold prevalence cutoff ($\tau_k \approx 0.1887$, `TP = 10`).
5. **[fig5_subgroup_quality_and_partner_profiles.png](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig5_subgroup_quality_and_partner_profiles.png)** ([PDF](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig5_subgroup_quality_and_partner_profiles.pdf)): Subgroup performance by quality tier and session completeness, partner visual quality profiles (`Examiner`, `Parent1`, `Parent2`), and the $T / F_{\text{valid}} \approx 6.67$ temporal length correspondence boxplot.

---

## 5. Limitations and Responsible Research Statement

1. **Modest Predictive Signal & Sample Size ($N = 106, n_{\text{ASD}} = 20$):** Out-of-fold discrimination on 18-month recording-level summary statistics is weak (`AP = 0.20`–`0.21` vs `0.1887` prevalence; `AUROC = 0.47`–`0.56`) with wide child-level bootstrap confidence intervals. These models are methodological baselines and are **not** clinically valid diagnostic or screening tools.
2. **Coarse Feature Summarization:** Averaging recording-level temporal medians and IQRs of 3D gaze vectors (`6` features) and 4 contiguous mel-row groups (`8` features) discards fine-grained temporal dynamics, social coordination timing, and child-vs-adult speaker separation.
3. **Unresolved Behavior-0 Observability:** Without raw video/audio access or an independent behavior-specific annotation-completeness log from the dataset creators, encoded `0` values in `look_face` and `vocal` cannot be equated with verified behavioral absence.
4. **Absence of External Validation:** All metrics are internal 5-fold cross-validation estimates on a single cohort release.
