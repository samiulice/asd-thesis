# Conference Paper Manuscript Synthesis (Step 18)

**Title (Conservatively Scoped per Gate H4):**  
**Auditing Measurement Reliability, Encoded Behavioral Labels, and Missing-Modality Robustness in Early ASD Risk Prediction Using ASD-FEAT**

*(Note: Softened from the conditional working title "Distinguishing Measurement Unreliability from Behavioral Absence in Early ASD Risk Prediction Using ASD-FEAT" in accordance with `RESEARCH_PROPOSAL.md` §1 and §11 after Step 5/6/14 established that binary behavior label `0` lacks an independent observation-completeness mask.)*

---

## Abstract

Multimodal machine learning for early autism spectrum disorder (ASD) risk prediction must contend with missing modalities, variable tracking reliability, and ambiguous behavioral annotations. Using the public **ASD-FEAT** dataset (`N = 106` children with 18-month visual and audio recordings and consistent 36-month diagnostic outcomes: `20 ASD`, `86 Not ASD` across `270` metadata-listed sessions), we conduct a strictly leakage-safe, child-level fivefold cross-validation audit and robustness benchmark. First, our schema and frame-level audit (`1,556,468` visual frames; `1,076,226,816` finite audio mel-spectrogram cells) demonstrates that all `114,222` untracked frames (`valid == 0`) are coded `0` for `look_face` and `vocal` while `25,445` `look_face == 1` and `28,505` `vocal == 1` frames occur when OpenFace `C_ success == 0`, proving that label `0` is an *encoded negative* rather than a verified behavioral absence. We also uncover `42` undocumented age-18 audio archive files absent from session metadata and show that stored audio column counts ($T$) align tightly with `valid == 1` face-tracked frame counts ($T / F_{\text{valid}}$ median `6.6693`, `SD = 0.0382`) rather than total video frames. Second, across a 10-model unimodal, standard multimodal, and quality-conditioned baseline ladder, we find that compact 18-month gaze (`6` features, `AP = 0.2067`, `AUROC = 0.5645`) and mel-spectrogram (`8` features, `AP = 0.2122`, `AUROC = 0.4669`) summaries yield modest discrimination with overlapping child-level bootstrap 95% confidence intervals ($B = 10{,}000$). However, parameter-free late fusion weighted by source-documented OpenFace tracking/confidence indicators (`visual_quality_only_weighted_late_fusion`) achieves the highest multimodal AP (`0.2010`), lowest Brier score (`0.1570`), and lowest 5-bin Expected Calibration Error (`ECE = 0.0572`), significantly reducing Brier error relative to 14-feature early concatenation ($\Delta\text{Brier} = -0.0181$, 95% CI `[-0.0349, -0.0042]`) and outperforming heuristic audio spread weighting. Third, across a 20-seed missing-modality and degradation benchmark (`7,209` model evaluations across `10%`–`50%` removal/corruption), availability- and quality-conditioned late fusion explicitly abstains when both modalities are missing, avoids severe early-fusion miscalibration (`Brier = 0.2142`–`0.2294`), and improves mean AP by `+0.0045` to `+0.0135` under single-modality removal. Finally, subgroup stratification reveals that multimodal discrimination is substantially stronger in children with above-median visual tracking quality (`AP = 0.2833`, `AUROC = 0.6140`) than below-median quality (`AP = 0.1754`, `AUROC = 0.4488`), underscoring the necessity of measurement-quality auditing in early behavioral AI.

---

## 1. Introduction

Automated analysis of infant and toddler behavioral recordings is increasingly studied as a scalable aid for early autism spectrum disorder (ASD) risk assessment. However, real-world clinical and home-video pipelines routinely suffer from face-tracking dropouts, camera occlusion, background acoustic interference, and incomplete session coverage across interaction partners. When a multimodal classifier receives a missing, noisy, or low-magnitude feature—or when an expert annotation column contains `0`—three distinct states may be conflated: (i) observed behavioral presence, (ii) validly observed behavioral absence during a fully assessable interval, and (iii) measurement unavailability or unreliability.

In this paper, we present a reproducible empirical audit and missing-modality benchmark on the 18-to-36-month prediction task of the recently released **ASD-FEAT** dataset. Rather than proposing an over-parameterized deep architecture on a small clinical cohort (`N = 106` children, `20 ASD`), we address four foundational research questions:
- **RQ1 (Unimodal Signal):** How well do leakage-safe 18-month visual gaze summaries and audio mel-spectrogram summaries independently predict 36-month ASD outcome (`asd_36`)?
- **RQ2 (Standard Multimodal Fusion):** Does early feature concatenation or stacked/equal-weight late fusion improve ranking (`AP`, `AUROC`) or calibration (`Brier`, `ECE`) over unimodal models on identical child folds?
- **RQ3 (Missing-Modality & Degradation Robustness):** Under controlled test-time and matched train+test modality removal (`10%`–`50%`) and signal degradation, do explicit availability masks and source-documented quality weights degrade more gracefully than naive imputation?
- **RQ4 (Behavioral Label Semantics & Quality Stratification):** Do the released tracking flags (`valid`, `C_ success`, `C_ confidence`) and binary behavior labels (`look_face`, `vocal`) support verified behavioral-absence disentanglement, and how strongly does outcome prediction depend on underlying measurement quality?

---

## 2. Dataset Audit and Methodological Safeguards

### 2.1 Cohort Definition and Archive Integrity (Steps 1–3, 9–10)
Joining `subject_labels.csv` and `session_labels.csv` by `sub_id` for the 18-month visit (`visit == 18`) with a consistent binary 36-month outcome (`asd_36` $\in \{\text{ASD}, \text{Not ASD}\}$) yields exactly **106 eligible children (`20 ASD`, `86 Not ASD`; prevalence `18.87%`)** and **270 listed sessions** across three interaction partners (`Examiner`: 92, `Parent1`: 103, `Parent2`: 75; `67` children have 3 sessions, `30` have 2, and `9` have 1).

All 270 sessions uniquely match nonempty Parquet members in `parquet_files.tar.gz` and nonempty little-endian `float32` `.npy` arrays of shape `(112, T)` ($T \in [4{,}601,\, 44{,}601]$, totaling `1,076,226,816` finite values) across the 19 SHA256-verified `audio_features.part01..19.tar.gz` archives. Our archive audit (`Step 9b`) also identified **42 additional age-18 `.npy` files** in the release that are absent from `session_labels.csv` (`11` extra recordings for 11 cohort children and `31` recordings for 11 excluded children); these are documented and excluded from paired modeling to prevent silent cohort alteration.

### 2.2 Why Binary Label `0` Is an Encoded Negative, Not Verified Absence (Steps 5, 6, 14)
Across the `1,556,468` decoded frames in the 270 Parquet files:
1. All `114,222` untracked frames (`valid == 0`) are coded `0` for both `look_face` and `vocal` (`0` positive frames when `valid == 0`).
2. Among `valid == 1` frames (`1,442,246` frames), `25,445 / 210,941` (`12.06%`) of `look_face == 1` frames and `28,505 / 145,395` (`19.61%`) of `vocal == 1` frames occur when OpenFace `C_ success == 0`.
3. Neither the dataset release nor the upstream code provides a behavior-specific annotation-completeness or audibility log distinguishing *validly observed no-event intervals* from *unassessed intervals*.

Consequently, Gate H4 (`three_state_absence_verified`) is formally evaluated as `False` (`UNVERIFIED_ENCODED_NEGATIVE_ONLY`).

### 2.3 Source-Documented Visual Quality vs. Audio Heuristic Proxies and $T / F_{\text{valid}}$ Alignment (Step 13)
Scanning `valid`, `C_ success`, and `C_ confidence` across all 270 Parquet recordings without reading behavior labels reveals:
- **Visual Tracking & Confidence ($r_{\text{vis}}$):** Child-level `visual_valid_frame_ratio` spans `0.7613`–`0.9998` (mean `0.9389`); within `valid == 1` frames, `visual_c_success_rate_valid` spans `0.4994`–`0.9773` (mean `0.8173`) and `visual_c_confidence_mean_valid` spans `0.4967`–`0.9037` (mean `0.7770`). `Examiner` sessions exhibit the highest mean tracking validity (`0.9692`) and confidence (`0.7984`), followed by `Parent1` (`0.9337`, `0.7820`) and `Parent2` (`0.9076`, `0.7527`).
- **Audio Spread Proxies ($r_{\text{aud}}^{\text{heur}}$):** No source acoustic quality flag exists in the release. While all `1,076,226,816` cells are finite, `26/270` recordings (affecting `20/106` children) have zero temporal IQR in at least one mel group (`audio_mel_group4_iqr == 0` in 26 recordings; `group3_iqr == 0` in 3). We retain these as explicitly labeled heuristic spread proxies (`*_heuristic_proxy`).
- **Temporal Length Discovery:** While the ratio of audio columns $T$ to total video frames $F$ spans `3.6105`–`6.6778` (`SD = 0.6069`), the ratio $T / F_{\text{valid}}$ (`audio_time_columns / visual_valid_frames`) is tightly concentrated at `median = 6.6693` (`SD = 0.0382`, matching $200\text{ Hz} / 30\text{ fps} = 6.6667$), indicating that the released audio arrays correspond in length to the `valid == 1` face-tracked frames.

---

## 3. Predictors, Models, and Evaluation Protocol

### 3.1 Child-Level Feature Representations (Steps 7 & 10)
- **Visual (6 predictors):** Temporal median and IQR of `gaze0`, `gaze1`, `gaze2` over `valid == 1` frames per recording, averaged with equal weight across each child's recordings.
- **Audio (8 predictors):** Partition the 112 mel rows into 4 contiguous groups of 28 rows (`0–27`, `28–55`, `56–83`, `84–111`), average the 28 stored values per time column, compute temporal median and IQR per group, and average recording summaries equally within each child.

### 3.2 Model Ladder (Steps 8, 11, 12, 14, 15)
All models are evaluated on the locked Step 8 stratified 5-fold child split (`fold_assignments.csv`) with `SimpleImputer(strategy="median") + StandardScaler() + LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42)` fitted strictly inside each 4-fold training split:
1. **Unimodal Baselines:** `visual_only_step08_v2` (`6` feats) and `audio_only_step11_v1` (`8` feats).
2. **Standard Multimodal Baselines (Step 12):** `early_fusion_lr` (`14` feats), `early_fusion_masked_lr` (`14` feats + `16` availability masks), `late_fusion_stacked_lr` (meta-LR trained on inner OOF probabilities from leave-one-locked-training-fold-out inner CV), and `late_fusion_equal_mean` ($\frac{a_{\text{vis}}\hat{p}_{\text{vis}} + a_{\text{aud}}\hat{p}_{\text{aud}}}{a_{\text{vis}} + a_{\text{aud}}}$).
3. **Quality-/Availability-Conditioned Fusion (Step 15):**
   - `visual_quality_only_weighted_late_fusion`: weights $\hat{p}_{\text{vis}, i}$ by $a_{\text{vis}, i} r_{\text{vis}, i}$ (where $r_{\text{vis}, i} = \text{clip}(\frac{1}{3}(\text{valid\_frame\_ratio}_i + \text{c\_success\_valid}_i + \text{c\_confidence\_valid}_i), 0.05, 1.0)$) and $\hat{p}_{\text{aud}, i}$ by $a_{\text{aud}, i} \cdot 1.0$.
   - `quality_weighted_late_fusion`: weights $\hat{p}_{\text{vis}, i}$ by $a_{\text{vis}, i} r_{\text{vis}, i}$ and $\hat{p}_{\text{aud}, i}$ by heuristic $a_{\text{aud}, i} r_{\text{aud}, i}^{\text{heur}}$.
   - `quality_augmented_early_fusion_lr` (`22` predictors) and `behavior_proxy_augmented_fusion_lr` (using Step 14 cross-fitted bounded logit-Ridge OOF estimates of `look_face` and `vocal` encoded rates).

---

## 4. Experimental Results

### 4.1 Clean-Cohort Discrimination, Calibration, and Ablations (RQ1, RQ2 — Steps 11, 12, 15, 17)
See Table 1 and Table 2 in [manuscript_summary_tables.md](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/manuscript_summary_tables.md) and Figures 1–2 in `data/results/publication_figures_18m_v1/`:
- **Unimodal vs. Fusion Ranking:** `audio_only_step11_v1` achieves the highest point AP (`0.2122 [0.1530, 0.3733]`) but below-chance AUROC (`0.4669 [0.3105, 0.6215]`), whereas `visual_only_step08_v2` achieves the highest point AUROC (`0.5645 [0.4424, 0.6849]`, `AP = 0.2067`). Among multimodal methods, `visual_quality_only_weighted_late_fusion` achieves the highest pooled AP (`0.2010 [0.1659, 0.3196]`, mean per-fold AP `0.3026`). With $n_{\text{ASD}} = 20$, all paired $\Delta\text{AP}$ 95% bootstrap CIs overlap zero.
- **Why Unconstrained Stacked LR Fails on Small Cohorts:** In `late_fusion_stacked_lr` (`AP = 0.1506`, `AUROC = 0.3227`), when Fold 2 (where audio AUROC is `0.1029`) enters the outer training splits of Folds 3–5, inner OOF audio AUROC falls below `0.5` (`0.346`–`0.414`), causing the unconstrained meta-learner to assign negative weights (`-0.25` to `-0.51`) to audio and invert held-out predictions.
- **Statistically Significant Calibration Improvement:** Parameter-free `visual_quality_only_weighted_late_fusion` achieves the lowest Brier score (`0.1570`), lowest 5-bin quantile ECE (`0.0572`), and lowest MCE (`0.0950`) of any model, significantly outperforming `early_fusion_lr` (`Brier = 0.1751, ECE = 0.1256`; paired $\Delta\text{Brier} = -0.0181$, 95% CI `[-0.0349, -0.0042]`, `p_boot = 0.0056`) and outperforming combined visual+heuristic-audio weighting (`quality_weighted_late_fusion` `Brier = 0.1573`, paired $\Delta\text{Brier} = -0.0003$, 95% CI `[-0.0006, -0.0000]`).

### 4.2 Controlled Missing-Modality and Degradation Benchmark (RQ3 — Step 16)
Across 20 repeated seeds for corruption rates $p \in \{0.10, 0.20, 0.30, 0.40, 0.50\}$ in both `test_only_perturbation` and `matched_train_test_perturbation` ([fig3_missingness_degradation_curves.png](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig3_missingness_degradation_curves.png)):
1. **Single-Modality Removal (`audio_missing`, `visual_missing`):** `visual_quality_only_weighted_late_fusion` and `late_fusion_equal_mean` smoothly reduce to the observed modality without median-imputation distortion, outperforming `early_fusion_lr` by `+0.0045` to `+0.0135` mean AP at `30%`–`50%` removal while maintaining ~`0.014`–`0.015` lower Brier error.
2. **Joint Missingness & Explicit Abstention (`joint_independent_missing`):** At rates `0.10..0.50`, an average of `1.0` to `24.6` children lose both modalities; availability-aware models explicitly abstain (`insufficient_evidence`) on 100% of these cases rather than inventing predictions from imputed medians.
3. **Signal Quality Degradation (`modality_quality_degradation`):** Under feature noise ($1.5\hat{\sigma}_{\text{train}}$) and quality attenuation, `early_fusion_lr` suffers severe miscalibration (`Brier = 0.2142`–`0.2294` test-only; `0.1839`–`0.1873` matched), whereas quality-conditioned late fusion maintains `Brier = 0.1598`–`0.1670`.

### 4.3 Subgroup Quality Stratification and Operating Thresholds (RQ4 — Step 17)
Stratifying `visual_quality_only_weighted_late_fusion` by median visual reliability weight $r_{\text{vis}}$ ([fig5_subgroup_quality_and_partner_profiles.png](file:///f:/ASD-thesis/data/results/publication_figures_18m_v1/fig5_subgroup_quality_and_partner_profiles.png)) shows that children with $r_{\text{vis}} \ge \text{median}$ ($n=53, \text{ASD}=10$) achieve **`AP = 0.2833, AUROC = 0.6140, Brier = 0.1517`**, whereas children with $r_{\text{vis}} < \text{median}$ ($n=53, \text{ASD}=10$) drop to **`AP = 0.1754, AUROC = 0.4488, Brier = 0.1622`**. Similarly, replacing the prespecified `0.5` pilot threshold (`Sens = 0.0000` because calibrated probabilities lie in `[0.08, 0.45]`) with the leakage-free training-fold prevalence cutoff ($\tau_k = \bar{y}_{\text{train}, k} \approx 0.1887$) recovers `Sens = 0.5000, Spec = 0.5465, F1 = 0.2899` (`visual_only` reaches `Sens = 0.6000, Spec = 0.5581, F1 = 0.3429, MCC = +0.1239`).

---

## 5. Conclusion

Our audit and benchmark of the 18-month ASD-FEAT cohort establish three methodological lessons for early behavioral risk prediction: (1) binary `0` annotations in derived behavioral datasets must not be equated with verified behavioral absence without an independent observation-completeness mask; (2) parameter-free late fusion weighted by source-documented tracking quality significantly improves probability calibration (`Brier`, `ECE`) and missing-modality resilience over early feature concatenation and unconstrained stacking on small clinical cohorts; and (3) predictive discrimination is strongly gated by underlying recording quality and session completeness.
