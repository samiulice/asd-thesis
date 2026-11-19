# Step 18 publication figures and manuscript synthesis protocol v1

Specified November 18, 2026 after completing Steps 1–17 on the locked 106-child (`20 ASD`, `86 Not ASD`) / 270-session 18-month ASD-FEAT cohort.

## 1. Scientific scope and mandatory title/claim adjustments

`RESEARCH_PROPOSAL.md` (§1, §10–11), `PLANNING_GUIDE_DECISIONS.md` (§3, §6–7), `EXPERIMENT_PLAN.md` (Step 18), and `AGENTS.md` (Rules 1–10) govern the final synthesis:

1. **Title softening required by Gate H4 (`three_state_absence_verified = False`):**
   - `RESEARCH_PROPOSAL.md` explicitly states: *"Both titles are conditional: the second title's central claim must be softened if behavior-specific observation completeness cannot be verified."*
   - Because Steps 5, 6, and 14 demonstrated that `look_face == 0` and `vocal == 0` are **encoded negatives** (all `114,222` `valid == 0` frames are coded `0`, `25,445` `look_face == 1` and `28,505` `vocal == 1` frames occur when `C_ success == 0`, and no behavior-specific annotation-completeness mask exists), the conference paper title and thesis claims are narrowed from claiming three-state behavioral-absence disentanglement to:
     - **MSc Thesis Title (Finalized Conservative Scope):** *Reliability- and Availability-Aware Multimodal Learning and Missing-Modality Benchmarking for Early Autism Spectrum Disorder Risk Prediction Using 18-Month ASD-FEAT Observations* (with the working proposal title retained for provenance).
     - **Conference Paper Title (Finalized Conservative Scope):** *Auditing Measurement Reliability, Encoded Behavioral Labels, and Missing-Modality Robustness in Early ASD Risk Prediction Using ASD-FEAT*.
2. **Read-only figure generation from verified artifacts (`EXPERIMENT_PLAN.md` Step 18):**
   - `src/18_generate_publication_figures.py` reads only the saved, hash-verified CSV outputs from Steps 12, 13, 14, 15, 16, and 17. It never refits models or modifies existing files, and every figure explicitly annotates the evaluation protocol (`N = 106 children, 20 ASD / 86 Not ASD, locked 5-fold CV, training-only preprocessing`).

## 2. Publication figure suite (`data/results/publication_figures_18m_v1/`)

Each figure is exported in both `300 DPI` PNG and vector PDF formats:

1. **`fig1_clean_pr_and_roc_curves.{png,pdf}`:**
   - Panel A: Pooled out-of-fold Precision-Recall curves (`AP` and cohort prevalence baseline `0.1887`) for `visual_only_step08_v2`, `audio_only_step11_v1`, `early_fusion_lr_step12_v1`, `late_fusion_equal_mean_step12_v1`, and `visual_quality_only_weighted_late_fusion`.
   - Panel B: Pooled out-of-fold ROC curves (`AUROC` and chance diagonal `0.5000`) for the same models.
2. **`fig2_bootstrap_confidence_intervals.{png,pdf}`:**
   - Three-panel horizontal forest plot of point estimates and child-level outcome-stratified 95% bootstrap confidence intervals ($B = 10{,}000$, `seed = 42`) for `AP`, `AUROC`, and `Brier` across all 11 clean-cohort models (`clean_model_bootstrap_cis.csv`).
3. **`fig3_missingness_degradation_curves.{png,pdf}`:**
   - $2 \times 4$ grid showing `AP` (top row) and `Brier` (bottom row) vs corruption rate $p \in \{0.00, 0.10, 0.20, 0.30, 0.40, 0.50\}$ (`mean ± 1 SE` across 20 seeds on the matched assessable cohort) across `audio_missing`, `visual_missing`, `joint_independent_missing` (annotating mean abstained children), and `modality_quality_degradation` for `early_fusion_lr`, `early_fusion_masked_lr`, `late_fusion_equal_mean`, `quality_weighted_late_fusion`, and `visual_quality_only_weighted_late_fusion`.
4. **`fig4_calibration_and_confusion_matrices.{png,pdf}`:**
   - Panel A: 5-bin quantile calibration reliability diagram comparing observed ASD fraction vs mean predicted probability (`ECE` and `MCE` annotated) for `early_fusion_lr`, `visual_only_step08_v2`, `audio_only_step11_v1`, and `visual_quality_only_weighted_late_fusion`.
   - Panels B & C: Confusion matrices for `visual_quality_only_weighted_late_fusion` and `visual_only_step08_v2` comparing the prespecified `0.5` pilot threshold (`TP = 0`) against the strictly nested training-fold prevalence cutoff ($\tau_k = \bar{y}_{\text{train}, k} \approx 0.1887$).
5. **`fig5_subgroup_quality_and_partner_profiles.{png,pdf}`:**
   - Panel A: Subgroup `AP`, `AUROC`, and `Brier` for `visual_quality_only_weighted_late_fusion` across visual tracking quality tiers ($r_{\text{vis}} \ge \text{median}$ vs $r_{\text{vis}} < \text{median}$), audio IQR spread status, and session count (`1, 2, 3`).
   - Panel B: Recording-level visual tracking/OpenFace quality distributions (`valid_frame_ratio`, `C_ success_valid`, `C_ confidence_valid`) by interaction partner (`Examiner`, `Parent1`, `Parent2`, `270` sessions).
   - Panel C: Cross-modality temporal length correspondence ($T / F_{\text{total}}$ vs $T / F_{\text{valid}}$, showing tight concentration at `median = 6.6693` columns per valid frame).
