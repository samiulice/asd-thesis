# Thesis Planning Guide — consolidated research decisions

> **Important provenance note:** This file reconstructs the major decision points from prior ChatGPT project conversations and the research handoff the researcher supplied. It is **NOT a verbatim export** of the original *Thesis Planning Guide* chats. When exact wording, alternatives, or timing matter, consult the original chat or a manually copied transcript in `docs/history/`.

## 1. Research direction: established and active

- The student seeks a **feasible MSc thesis with potential for at least one conference paper**, not a complex state-of-the-art architecture for its own sake.
- ASD-FEAT was selected as the core dataset because it provides child/session metadata, 18-month observations, 36-month outcome labels, and extracted visual and audio representations (verify individual contents locally).
- The current **active** working idea is **Behavior-Preserving Reliability-Aware Multimodal Learning for Robust Early Autism Spectrum Disorder Risk Prediction Using ASD-FEAT**. Its narrowly scoped paper concept is **Distinguishing Measurement Unreliability from Behavioral Absence in Early ASD Risk Prediction Using ASD-FEAT**.
- Earlier planning considered other research proposals, including a more general reliability-aware fusion concept and evidence-sufficiency/abstention variants. **Do not silently switch to a different proposal or combine them into an oversized thesis.** The later ASD-FEAT 18m→36m handoff and project instructions define the current work.

## 2. Core conceptual distinction

A child may have (1) observed behavior present, (2) behavior validly observed as absent, (3) no assessable evidence because a relevant measurement is missing/unreliable. Distinguishing (2) from (3) is the *hypothesis* behind behavior preservation. **Observation validity must be behavior-specific**. A tracked face does not prove a vocalization was audibly assessable, and a silent or low-power spectrogram is not proof of missing audio. Expert label 0 is not automatically verified absence.

## 3. Feasibility gate changed the thesis plan

- A preliminary assumption that 0 equals 'no behavior' was challenged during the label audit.
- Data inspection showed both `look_face` and `vocal` stored as 0/1 for all audited frames, including every `valid=0` frame coded as 0; some behavior-1 frames also had `C_ success=0`.
- Documentation review did not identify a behavior-specific mask showing that every 0 interval was usable and completely assessed. `valid` is facial tracking validity, not proof of vocalization observability.
- **Student decision:** Defer contacting the ASD-FEAT authors and continue baselines; consider behavior 0 an *encoded negative*. **Do not claim true observed behavioral absence.** This is a conscious conditional-go decision, not a resolved limitation.
- If future checks fail to establish a valid absence mask, keep the robust missing-feature benchmark and remove/rename the three-state absence claim rather than manufacturing it.

## 4. Why the evaluation is deliberately simple

- Use **18-month inputs** and a later **36-month ASD outcome** for a clear early-prediction question; use child-level rather than window-level prediction.
- Begin with Logistic Regression and transparent summary features; consider Random Forest/boosting later only when justified, neural networks only if needed and sufficiently supported by the data.
- First show the signal and limitations of **visual-only** and **audio-only** models, then early fusion, late fusion, explicit missingness-mask baseline, quality-aware baseline, and only then a truly behavior-aware method if feasible.
- Keep children strictly separated across all fitting steps. Same cohort and recorded fold IDs across models enable matched comparisons.
- The primary metric is **average precision**, given class imbalance; include AUROC, Brier, sensitivity, specificity, F1, MCC, confusion counts, and uncertainty. A fixed 0.5 operating threshold in the Step 8 pilot is not an optimized diagnostic threshold.

## 5. What actual experiments have established

These were reported from local executions and should be verified from saved files:
- **Step 2:** 106 eligible 18-month children with consistent 36-month outcome (20 ASD / 86 Not ASD), 270 listed sessions.
- **Step 3:** 270/270 candidate visual recordings matched Parquet members by full recording stems.
- **Steps 5–6:** 0/1 behavior-label encoding is not proof of behavior-specific observation completeness.
- **Step 7:** 6 gaze summary features for all 106 children, no naturally all-missing gaze child under current validity rules.
- **Step 8:** fivefold child-level OOF visual-only LR AP=0.2067, AUROC=0.5645, Brier=0.1633; the model identified zero true ASD cases at fixed threshold 0.5. v2 replicated rounded metrics and saved fixed fold assignments. This is weak pilot performance, not a successful clinical model.
- **Step 9 (November 16 update):** After manual download, 19/19 archive hashes match; all 270 predefined sessions / 106 children have unique nonempty audio files. One hundred headers and three complete numeric samples inspected. Availability was established for the fixed session list; full selected-payload validation followed in Step 10. See `PROJECT_STATUS.md`.
- **Step 10 (November 16):** All 270 selected arrays passed full numeric validation (1,076,226,816 finite cells), with all 19 archive hashes rechecked. Extracted eight predictors: four fixed groups of 28 mel rows, group mean at each time column, temporal median/IQR, then equal means across recordings per child. Protocol specified before extraction; no additional log, learned preprocessing, expert-label predictors or outcome model. Saved all 106 children with original targets/folds; all 42 extra age-18 archive members remain excluded. Numeric validity does not establish acoustic quality, synchronized observation intervals or annotation completeness. Four groups are a compact pilot choice, not a validated optimum; alternatives must be separately specified or chosen within training folds.
- **Step 11 (November 18):** Restored `.venv` from `requirements_step11.lock.txt` and evaluated audio-only LR (`src/11_train_audio_baseline.py`) on the eight Step 10 predictors and locked child folds: pooled OOF AP=0.2122 (prevalence ref 0.1887), AUROC=0.4669, Brier=0.1587 (`TN=86, FP=0, FN=20, TP=0` at threshold 0.5). Weak discrimination with high fold variance (Fold 2 AUROC 0.1029 vs Fold 5 AUROC 0.6765).
- **Step 12 (November 18):** Evaluated standard multimodal baselines (`src/12_train_multimodal_baselines.py`) on the identical 106 children and locked folds: `early_fusion_lr` (AP=0.1986, AUROC=0.5337, Brier=0.1751), `early_fusion_masked_lr` (exact clean-cohort parity with `early_fusion_lr`, `max |diff| = 3.975e-14`), `late_fusion_stacked_lr` via leave-one-locked-training-fold-out inner CV (AP=0.1506, AUROC=0.3227, Brier=0.1636; degraded due to negative audio meta-weights induced by Fold 2), and `late_fusion_equal_mean` (AP=0.1999, AUROC=0.5372, Brier=0.1571). Standard fusion did not beat the stronger unimodal AP on clean data, though equal-weight late fusion improved Brier over both unimodal baselines.
- **Step 13 (November 18):** Audited measurement availability vs quality (`src/13_audit_measurement_quality.py`, `docs/STEP13_QUALITY_AUDIT_PROTOCOL.md`). Reverified Step 7 gaze features within `1e-12` without reading behavior labels. Separated binary availability (`1.0` for all 106 children on clean cohort), source-documented visual tracking/confidence indicators (`visual_valid_frame_ratio` child mean `0.9389`, `visual_c_success_rate_valid` mean `0.8173`, `visual_c_confidence_mean_valid` mean `0.7770`), and explicitly labeled audio heuristic spread proxies (`26/270` recordings across `20/106` children have $\ge 1$ zero-IQR mel group; no source acoustic quality flag exists). Also established that audio column count $T$ divided by `valid == 1` visual frames is tightly concentrated around `6.6693` (`SD 0.0382`).
- **Step 14 (November 18):** Formally evaluated the behavior-estimator gate (`src/14_evaluate_behavior_estimator_gate.py`, `docs/STEP14_BEHAVIOR_GATE_PROTOCOL.md`): `three_state_absence_verified = False` (`UNVERIFIED_ENCODED_NEGATIVE_ONLY`). Trained leakage-safe bounded logit-Ridge auxiliary estimators of `look_face_encoded_rate_valid` (OOF $R^2 = +0.1267$, Pearson $r = 0.4056$, Spearman $\rho = 0.4388$) and `vocal_encoded_rate_valid` (OOF $R^2 = -0.4520$, Pearson $r = 0.0956$, Spearman $\rho = 0.1788$) strictly on training folds.
- **Step 15 (November 18):** Evaluated quality-/availability-conditioned multimodal fusion (`src/15_train_quality_conditioned_fusion.py`, `docs/STEP15_QUALITY_CONDITIONED_FUSION_PROTOCOL.md`). Source-documented visual quality weighting (`visual_quality_only_weighted_late_fusion`: pooled AP `0.2010`, mean fold AP `0.3026`, AUROC `0.5302`, Brier `0.1570`) achieved the highest multimodal AP and lowest Brier score among all models, outperforming both equal-weight late fusion (`AP=0.1999`, `Brier=0.1571`) and combined visual+heuristic-audio weighting (`quality_weighted_late_fusion`: `AP=0.1974`, `Brier=0.1573`), whereas high-dimensional quality concatenation (`quality_augmented_early_fusion_lr`: `AP=0.1867`) and meta-stacking with behavior proxies (`behavior_proxy_augmented_fusion_lr`: `AP=0.1686`) suffered from small-sample overfitting.
- **Step 16 (November 18):** Executed the controlled missing-modality and degradation benchmark (`src/16_run_missingness_degradation_benchmark.py`, `docs/STEP16_ROBUSTNESS_BENCHMARK_PROTOCOL.md`) across 2 regimes (`test_only_perturbation`, `matched_train_test_perturbation`), 4 scenarios (`audio_missing`, `visual_missing`, `joint_independent_missing`, `modality_quality_degradation`), 5 rates (`0.10..0.50`), and 20 seeds (`7,209` runs). Availability- and quality-conditioned late fusion (`visual_quality_only_weighted_late_fusion`, `quality_weighted_late_fusion`, `late_fusion_equal_mean`) explicitly abstained when both modalities were missing, maintained superior Brier calibration across all scenarios (avoiding `early_fusion_lr` degradation Brier of `0.2142`–`0.2294`), and improved mean AP by `+0.0045` to `+0.0135` under single-modality removal.
- **Step 17 (November 18):** Computed child-level stratified and unstratified bootstrap 95% CIs ($B=10{,}000$), paired comparisons, 6-dimension ablations, calibration diagnostics (`ECE`, `MCE`, `BSS`, slope), nested training-fold threshold sensitivity, and subgroup error profiles (`src/17_statistical_uncertainty_and_ablations.py`, `data/results/statistical_uncertainty_ablations_18m_v1/`). Confirmed statistically significant paired Brier reduction for `visual_quality_only_weighted_late_fusion` over `early_fusion_lr` ($\Delta\text{Brier} = -0.0181$, 95% CI `[-0.0349, -0.0042]`, `ECE = 0.0572` vs `0.1256`), wide overlapping ranking CIs given $n_{\text{ASD}}=20$, and strong subgroup separation by visual tracking quality (`AP = 0.2833, AUROC = 0.6140` at/above median $r_{\text{vis}}$ vs `AP = 0.1754, AUROC = 0.4488` below median).
- **Step 18 (November 18):** Generated the 5 multi-panel publication figures (`PNG` + `PDF` in `data/results/publication_figures_18m_v1/` via `src/18_generate_publication_figures.py`) and synthesized the complete MSc thesis report (`docs/MSC_THESIS_COMPLETE_REPORT.md`) and conservatively scoped conference paper manuscript (`docs/CONFERENCE_PAPER_MANUSCRIPT.md`). All 18 stages are complete.

## 6. Avoid these previous failure modes

- Do not proclaim 'novel enough' without reviewing overlapping methods and experimental distinctiveness.
- Do not reinterpret binary label 0 as validated absence without annotation completeness evidence.
- Do not treat missing face tracking as missing vocalization, or silence as poor audio quality.
- Do not train outcome models on expert behavior annotations from held-out children.
- Do not use information from 36-month visits as features when predicting 36-month outcomes from 18 months.
- Do not change the fixed fold scheme, fit preprocessing on all children, or compare models under mismatched corrupted samples.
- Do not rush into a proposed fusion architecture before checking real audio availability, features, and quality indicators.
- Do not replace defensible weak results with optimistic claims or silently tune to the reported OOF outcomes.

## 7. Remaining decision gates

| Gate | Current status | Required action |
|---|---|---|
| Reliable 18m audio inputs | Integrity, fixed-session coverage and every selected numeric payload verified; eight features extracted in Step 10 | Acoustic quality/units/alignment remain unverified; do not equate finiteness with acoustic reliability |
| Verified behavior label 0 semantics | **Unresolved / deferred** | Reassess documentation or author clarification before absence-preservation study |
| Independent quality indicators | Audited in Step 13 (`data/processed/quality_indicators_18m_v1/`); visual has source-documented `valid`, `C_ success`, `C_ confidence`; audio has no source quality flag (only heuristic spread proxies) | Keep visual quality vs audio heuristic proxies distinct in Step 15 fusion |
| Reliable multimodal benefit | Evaluated on clean cohort in Steps 12 & 15 (`visual_quality_only_weighted_late_fusion` improves Brier to `0.1570` and multimodal AP to `0.2010`, though unimodal `audio_only` AP is `0.2122` and `visual_only` AUROC is `0.5645`) | Test missing-modality robustness in Step 16 |
| Behavior-preserving method feasibility | Evaluated in Step 14 (`three_state_absence_verified = False`); restricted claims to availability-/quality-conditioned fusion + OOF encoded-behavior proxy ablation | Maintain strict claim boundary in Step 16–18 |
| Novelty/conference contribution | Unverified | Up-to-date literature comparison and empirical tests |
| Longitudinal modeling | Optional | Avoid expanding scope until core results mature |

## 8. How to handle the original chat history

Codex does not automatically receive the *Thesis Planning Guide* conversations from the ChatGPT project. The concise decision summary above is designed to provide the actionable context **without relying on an inaccurate pseudo-transcript**. If an exact record is desired, the researcher should manually copy/export relevant messages from those conversations into `docs/history/Thesis_Planning_Guide_transcript.md` (or keep a private archive outside Git). Remove personal/participant information or API secrets before sharing/committing. This handoff alone is enough to start a careful repository audit.
