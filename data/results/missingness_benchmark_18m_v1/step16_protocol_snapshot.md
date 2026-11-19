# Step 16 controlled missing-modality and degradation benchmark protocol v1

Specified November 18, 2026 before executing the RQ3 missing-modality and signal-degradation perturbation experiments.

## 1. Scientific purpose and hypotheses (`RQ3 / H3`)

`RESEARCH_PROPOSAL.md` (§3 RQ3, §7) and `EXPERIMENT_PLAN.md` (Step 16) require evaluating how unimodal, standard multimodal, explicit-mask, and quality-/availability-conditioned fusion models behave when 18-month audio and/or visual features are removed or degraded at controlled rates on the locked 106-child fivefold split:

- **RQ3:** How does each method behave when audio and/or visual features are removed or corrupted at controlled rates?
- **H3 (testable, not assumed):** Explicit availability-aware and quality-conditioned fusion may degrade more gracefully than naive fusion when underlying information and perturbation masks are matched across methods.

Mandatory scientific rules (`AGENTS.md` Rules 1, 3, 6, 7, 9, 10):

1. **Outcome-independent perturbation masks:** Missingness and degradation masks are generated strictly from `(regime, scenario, rate, seed, fold)` and child index order, **never** reading or conditioning on `asd_36` or expert behavior annotations (`look_face`, `vocal`).
2. **Matched perturbation patterns across models:** For every `(regime, scenario, rate, seed)` condition, every compared model receives the exact same perturbed child masks and feature values.
3. **Explicit abstention when neither modality is available:** When both visual and audio modalities are unavailable for a child ($a_{\text{vis}, i} = 0$ and $a_{\text{aud}, i} = 0$), availability-aware methods must explicitly flag `abstain = 1` (`insufficient_evidence`) rather than inventing a confident prediction from imputed constants. Primary comparisons in `joint_independent_missing` are reported both on the **assessable cohort** ($a_{\text{vis}, i} + a_{\text{aud}, i} > 0$, matched across all models) and on the **full cohort** (with explicit abstention counts and training-fold prevalence fallback recorded separately).
4. **Separate train-time vs test-time robustness (`RESEARCH_PROPOSAL.md` §7):**
   - `test_only_perturbation`: models are fitted on the clean 4-fold training split and evaluated on the perturbed held-out test fold.
   - `matched_train_test_perturbation`: both the 4-fold training split and the held-out test fold undergo the same perturbation rate $p$, testing whether models that learn weights on availability masks (`early_fusion_masked_lr`) or quality indicators (`quality_augmented_early_fusion_lr`) benefit when missingness/degradation is present during training.

## 2. Perturbation scenarios and corruption rates

For each regime (`test_only_perturbation`, `matched_train_test_perturbation`), evaluate corruption rates $p \in \{0.10, 0.20, 0.30, 0.40, 0.50\}$ across $S = 20$ predeclared random seeds (`101..120`), alongside the deterministic `clean` ($p = 0.00$) reference:

1. **`audio_missing` (Controlled Audio-Only Removal):**
   - Within each fold $k \in \{1..5\}$, randomly select $m_k = \text{round}(p \cdot N_k)$ children without replacement. Set all 8 audio predictors to `NaN`, $a_{\text{aud}, i} = 0.0$, and $r_{\text{aud}, i}^{\text{heur}} = 0.0$. Visual predictors remain intact ($a_{\text{vis}, i} = 1.0$).
2. **`visual_missing` (Controlled Visual-Only Removal):**
   - Within each fold $k \in \{1..5\}$, randomly select $m_k = \text{round}(p \cdot N_k)$ children without replacement. Set all 6 visual predictors to `NaN`, $a_{\text{vis}, i} = 0.0$, and $r_{\text{vis}, i} = 0.0$. Audio predictors remain intact ($a_{\text{aud}, i} = 1.0$).
3. **`joint_independent_missing` (Combined Partial Removal with Explicit Abstention):**
   - Independently sample $m_k = \text{round}(p \cdot N_k)$ audio-missing children and $m_k = \text{round}(p \cdot N_k)$ visual-missing children within each fold $k$. Children selected in both draws have $a_{\text{vis}, i} = 0.0$ and $a_{\text{aud}, i} = 0.0$ (`both_missing = 1`), triggering explicit abstention in availability-aware models.
4. **`modality_quality_degradation` (Controlled Feature Noise & Quality Attenuation):**
   - Independently sample $m_k = \text{round}(p \cdot N_k)$ visual-degraded children and $m_k = \text{round}(p \cdot N_k)$ audio-degraded children within each fold $k$:
     - For visual-degraded children, add zero-mean Gaussian noise $\mathcal{N}(0, (1.5\,\hat{\sigma}_{\text{train}, j})^2)$ to each of the 6 visual features (where $\hat{\sigma}_{\text{train}, j}$ is computed strictly on the outer training fold) and attenuate the child's source-documented visual quality indicators (`visual_valid_frame_ratio`, `visual_c_success_rate_valid`, `visual_c_confidence_mean_valid`) by factor $0.25$ (clipped to $[0.05, 1.0]$).
     - For audio-degraded children, add zero-mean Gaussian noise $\mathcal{N}(0, (1.5\,\hat{\sigma}_{\text{train}, j})^2)$ to each of the 8 audio features (using training-fold $\hat{\sigma}_{\text{train}, j}$) and attenuate `audio_nonzero_iqr_group_fraction_heuristic_proxy` by factor $0.25$ (clipped to $[0.05, 1.0]$).

## 3. Compared models (8 models on identical folds and masks)

1. `visual_only_lr`: Step 8 visual-only LR pipeline (falls back to training-fold median imputation when visual is missing).
2. `audio_only_lr`: Step 11 audio-only LR pipeline (falls back to training-fold median imputation when audio is missing).
3. `early_fusion_lr`: Step 12 naive 14-feature early concatenation LR (imputes missing features with training-fold medians without availability masks).
4. `early_fusion_masked_lr`: Step 12 explicit availability-mask 30-input early concatenation LR (abstains when both modalities are missing).
5. `late_fusion_stacked_lr`: Step 12 nested inner-CV stacked meta-LR.
6. `late_fusion_equal_mean`: Step 12 availability-aware equal-weight late fusion ($\frac{a_{\text{vis}}\hat{p}_{\text{vis}} + a_{\text{aud}}\hat{p}_{\text{aud}}}{a_{\text{vis}} + a_{\text{aud}}}$; abstains when $a_{\text{vis}} + a_{\text{aud}} = 0$).
7. `quality_weighted_late_fusion`: Step 15 availability- and quality-weighted late fusion using $r_{\text{vis}}$ and $r_{\text{aud}}^{\text{heur}}$ (abstains when $a_{\text{vis}} + a_{\text{aud}} = 0$).
8. `visual_quality_only_weighted_late_fusion`: Step 15 availability- and source-documented visual-quality-weighted late fusion using $r_{\text{vis}}$ on visual and $1.0$ on audio (abstains when $a_{\text{vis}} + a_{\text{aud}} = 0$).
9. `quality_augmented_early_fusion_lr`: Step 15 22-predictor quality-augmented early concatenation LR.
