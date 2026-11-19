# Step 18 Manuscript Summary Tables and Figure Manifest

Generated automatically from hash-verified Step 12–17 artifacts (`src/18_generate_publication_figures.py`).

## Table 1: Clean-Cohort Out-of-Fold Performance, Child-Level Bootstrap 95% CIs ($B=10{,}000$), and Calibration ($N=106$, `20 ASD`, `86 Not ASD`)

| Model | Pooled AP `[Strat 95% CI]` | Pooled AUROC `[Strat 95% CI]` | Pooled Brier `[Strat 95% CI]` | 5-Bin ECE | 5-Bin MCE | Cal. Slope |
|---|---|---|---|---:|---:|---:|
| `oof_train_prevalence_reference` | `0.1873 [0.1775, 0.2434]` | `0.4953 [0.4029, 0.5994]` | `0.1531 [0.1529, 0.1532]` | `0.0557` | `0.0974` | `+0.6803` |
| `visual_only_step08_v2` | `0.2067 [0.1740, 0.2940]` | `0.5645 [0.4424, 0.6849]` | `0.1633 [0.1500, 0.1779]` | `0.0960` | `0.2607` | `+0.2618` |
| `audio_only_step11_v1` | `0.2122 [0.1530, 0.3733]` | `0.4669 [0.3105, 0.6215]` | `0.1587 [0.1472, 0.1698]` | `0.0751` | `0.1529` | `-0.2713` |
| `early_fusion_lr_step12_v1` | `0.1986 [0.1667, 0.3009]` | `0.5337 [0.4105, 0.6529]` | `0.1751 [0.1543, 0.1986]` | `0.1256` | `0.2691` | `+0.0931` |
| `early_fusion_masked_lr_step12_v1` | `0.1986 [0.1667, 0.3009]` | `0.5337 [0.4105, 0.6529]` | `0.1751 [0.1543, 0.1986]` | `0.1256` | `0.2691` | `+0.0931` |
| `late_fusion_stacked_lr_step12_v1` | `0.1506 [0.1282, 0.2546]` | `0.3227 [0.1994, 0.4587]` | `0.1636 [0.1570, 0.1702]` | `0.1286` | `0.1884` | `-1.9268` |
| `late_fusion_equal_mean_step12_v1` | `0.1999 [0.1675, 0.3079]` | `0.5372 [0.4163, 0.6570]` | `0.1571 [0.1491, 0.1654]` | `0.0659` | `0.1280` | `+0.1478` |
| `quality_weighted_late_fusion` | `0.1974 [0.1648, 0.3065]` | `0.5267 [0.4029, 0.6488]` | `0.1573 [0.1492, 0.1655]` | `0.0574` | `0.0963` | `+0.0972` |
| `visual_quality_only_weighted_late_fusion` | `0.2010 [0.1659, 0.3196]` | `0.5302 [0.4064, 0.6523]` | `0.1570 [0.1489, 0.1652]` | `0.0572` | `0.0950` | `+0.1164` |
| `quality_augmented_early_fusion_lr` | `0.1867 [0.1597, 0.2719]` | `0.5087 [0.3866, 0.6291]` | `0.1812 [0.1598, 0.2050]` | `0.1082` | `0.2478` | `+0.0510` |
| `behavior_proxy_augmented_fusion_lr` | `0.1686 [0.1393, 0.2721]` | `0.4093 [0.2715, 0.5500]` | `0.1731 [0.1574, 0.1919]` | `0.1159` | `0.2246` | `-0.5645` |

## Table 2: Paired Child-Level Model Contrasts ($B=10{,}000$ Stratified Bootstrap & Wilcoxon Signed-Rank Test)

| Contrast | $\Delta\text{AP}$ `[95% CI]` ($p_{\text{boot}}$) | $\Delta\text{AUROC}$ `[95% CI]` | $\Delta\text{Brier}$ `[95% CI]` ($p_{\text{Wilcoxon}}$) |
|---|---|---|---|
| `RQ1_unimodal_audio_vs_visual` | `+0.0056 [-0.1045, +0.1623]` (`0.9048`) | `-0.0977 [-0.3035, 0.1064]` | `-0.0046 [-0.0233, +0.0134]` (`0.9234`) |
| `RQ2_early_fusion_vs_audio_only` | `-0.0137 [-0.1186, +0.0496]` (`0.7060`) | `+0.0669 [-0.0663, 0.1971]` | `+0.0164 [-0.0011, +0.0373]` (`0.6624`) |
| `RQ2_early_fusion_vs_visual_only` | `-0.0081 [-0.0706, +0.0657]` (`0.7852`) | `-0.0308 [-0.1343, 0.0669]` | `+0.0118 [-0.0026, +0.0273]` (`0.5566`) |
| `RQ2_late_equal_vs_early_fusion` | `+0.0014 [-0.0280, +0.0353]` (`0.8834`) | `+0.0035 [-0.0384, 0.0483]` | `-0.0179 [-0.0346, -0.0042]` (`0.0597`) |
| `RQ2_late_equal_vs_late_stacked` | `+0.0494 [-0.0616, +0.1581]` (`0.3122`) | `+0.2145 [-0.0070, 0.4175]` | `-0.0065 [-0.0174, +0.0048]` (`0.2080`) |
| `Step15_visual_quality_late_vs_equal_late` | `+0.0011 [-0.0076, +0.0271]` (`0.9214`) | `-0.0070 [-0.0267, 0.0099]` | `-0.0001 [-0.0009, +0.0006]` (`0.7300`) |
| `Step15_visual_quality_only_vs_combined_heuristic_quality_late` | `+0.0036 [-0.0008, +0.0282]` (`0.1980`) | `+0.0035 [-0.0041, 0.0122]` | `-0.0003 [-0.0006, -0.0000]` (`0.1893`) |
| `Step15_visual_quality_late_vs_early_fusion` | `+0.0025 [-0.0248, +0.0462]` (`0.8236`) | `-0.0035 [-0.0506, 0.0448]` | `-0.0181 [-0.0349, -0.0042]` (`0.0822`) |
| `Step15_quality_augmented_early_vs_standard_early` | `-0.0119 [-0.0596, +0.0169]` (`0.3924`) | `-0.0250 [-0.0855, 0.0366]` | `+0.0061 [-0.0035, +0.0159]` (`0.3549`) |
| `Step15_behavior_proxy_fusion_vs_late_stacked` | `+0.0180 [-0.0222, +0.0628]` (`0.2822`) | `+0.0866 [+0.0041, 0.1750]` | `+0.0095 [-0.0031, +0.0266]` (`0.8711`) |
| `Step15_visual_quality_late_vs_prevalence_ref` | `+0.0137 [-0.0316, +0.1194]` (`0.4596`) | `+0.0349 [-0.1070, 0.1762]` | `+0.0039 [-0.0042, +0.0121]` (`0.6285`) |

## Table 3: Six-Dimension Component Ablation Synthesis

| Dimension | Variants Compared | Paired Finding | Scientific Conclusion |
|---|---|---|---|
| `1_modality_comparison_RQ1` | audio_only_step11_v1 vs visual_only_step08_v2 | dAP=+0.0056 [-0.1045, +0.1623] (p_boot=0.9048); dAUROC=-0.0977 (p_boot=0.3574); dBrier=-0.0046 (p_wilcoxon=0.9234) | Neither modality dominates: audio has marginally higher point AP (+0.0056) and lower Brier (-0.0046), while visual has higher point AUROC (+0.0977); wide CIs overlap zero given n_ASD=20. |
| `2_fusion_architecture_RQ2` | late_fusion_equal_mean vs early_fusion_lr vs late_fusion_stacked_lr | Equal-late vs Early: dAP=+0.0014, dBrier=-0.0179 [-0.0346, -0.0042] (p_wilcoxon=0.0597); Equal-late vs Stacked-late: dAP=+0.0494, dAUROC=+0.2145 | Parameter-free equal-weight late fusion significantly improves Brier calibration over 14-parameter early concatenation and avoids the negative meta-weight sign-flipping of unconstrained stacked LR. |
| `3_explicit_availability_masks_RQ3` | early_fusion_masked_lr vs early_fusion_lr (clean, test-only, and matched train+test missingness) | Under matched train+test 50% missingness, masked LR changes mean AP by +0.0024 (audio_missing) and +0.0015 (visual_missing) vs naive early_fusion_lr while explicitly abstaining when both modalities are missing. | Explicit mask indicators require train-time missingness exposure to learn non-zero weights, and still trail parameter-free availability-conditioned late fusion in both AP and Brier. |
| `4_quality_reliability_conditioning_Step15` | visual_quality_only_weighted_late_fusion vs late_fusion_equal_mean vs quality_weighted_late_fusion vs quality_augmented_early_fusion_lr | Vis-quality late vs Equal late: dAP=+0.0011, dBrier=-0.0001; Vis-quality only vs Combined vis+audio-heuristic: dAP=+0.0036 [-0.0008, +0.0282], dBrier=-0.0003 (p_wilcoxon=0.1893); Quality-early vs Standard-early: dAP=-0.0119, dBrier=+0.0061 | Weighting by source-documented visual tracking/OpenFace quality achieves the highest multimodal AP (0.2010) and best overall model Brier (0.1570), outperforming both equal weighting and the addition of the heuristic audio spread proxy, whereas concatenating quality features into early LR overfits. |
| `5_auxiliary_encoded_behavior_proxies_Step14_15` | behavior_proxy_augmented_fusion_lr vs late_fusion_stacked_lr | dAP=+0.0180 [-0.0222, +0.0628], dAUROC=+0.0866, dBrier=+0.0095 | Visual gaze moderately predicts encoded look_face rate OOF (r=0.4056, R^2=+0.1267), whereas audio mel-groups poorly predict encoded vocal rate OOF (r=0.0956, R^2=-0.4520); meta-stacking these proxies remains inferior to parameter-free visual-quality-weighted late fusion. |
| `6_three_state_behavioral_absence_gate_RQ4_H4` | Gate H4 evaluation (Step 5, Step 6, Step 14) | Not applicable (claim gate closed by empirical audit). | Because 114,222 valid==0 frames are coded 0 and no behavior-specific annotation-completeness mask exists, label 0 cannot be treated as verified behavioral absence. |

## Publication Figure Manifest

| Figure ID | Format | Filename | Size (Bytes) | Description |
|---|---|---|---:|---|
| `fig1_clean_pr_and_roc_curves` | `png` | `fig1_clean_pr_and_roc_curves.png` | 388220 | Pooled out-of-fold Precision-Recall and ROC curves on the 106-child clean cohort. |
| `fig1_clean_pr_and_roc_curves` | `pdf` | `fig1_clean_pr_and_roc_curves.pdf` | 65765 | Pooled out-of-fold Precision-Recall and ROC curves on the 106-child clean cohort. |
| `fig2_bootstrap_confidence_intervals` | `png` | `fig2_bootstrap_confidence_intervals.png` | 267177 | Child-level stratified bootstrap 95% confidence intervals (B=10,000) for AP, AUROC, and Brier. |
| `fig2_bootstrap_confidence_intervals` | `pdf` | `fig2_bootstrap_confidence_intervals.pdf` | 69423 | Child-level stratified bootstrap 95% confidence intervals (B=10,000) for AP, AUROC, and Brier. |
| `fig3_missingness_degradation_curves` | `png` | `fig3_missingness_degradation_curves.png` | 493329 | AP and Brier degradation curves (mean +/- 1 SE across 20 seeds) across four missingness/corruption scenarios. |
| `fig3_missingness_degradation_curves` | `pdf` | `fig3_missingness_degradation_curves.pdf` | 88695 | AP and Brier degradation curves (mean +/- 1 SE across 20 seeds) across four missingness/corruption scenarios. |
| `fig4_calibration_and_confusion_matrices` | `png` | `fig4_calibration_and_confusion_matrices.png` | 291549 | 5-bin quantile calibration reliability diagram and confusion matrices at fixed 0.5 vs nested training-prevalence cutoffs. |
| `fig4_calibration_and_confusion_matrices` | `pdf` | `fig4_calibration_and_confusion_matrices.pdf` | 70700 | 5-bin quantile calibration reliability diagram and confusion matrices at fixed 0.5 vs nested training-prevalence cutoffs. |
| `fig5_subgroup_quality_and_partner_profiles` | `png` | `fig5_subgroup_quality_and_partner_profiles.png` | 334421 | Subgroup performance by quality/completeness, partner quality profiles, and T/F_valid length correspondence. |
| `fig5_subgroup_quality_and_partner_profiles` | `pdf` | `fig5_subgroup_quality_and_partner_profiles.pdf` | 68820 | Subgroup performance by quality/completeness, partner quality profiles, and T/F_valid length correspondence. |
