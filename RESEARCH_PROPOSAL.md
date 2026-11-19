# ASD-FEAT MSc thesis — Full working research idea

> **Research status:** This is a **working proposal** with a tested *gaze-only pilot*, not an established new method or demonstrated scientific contribution. Interpret all proposed equations and claims as hypotheses until implemented and validated. Update hypotheses based on actual dataset limitations.

## Titles

**MSc thesis (working):** Behavior-Preserving Reliability-Aware Multimodal Learning for Robust Early Autism Spectrum Disorder Risk Prediction Using ASD-FEAT.

**Conference paper (working):** Distinguishing Measurement Unreliability from Behavioral Absence in Early ASD Risk Prediction Using ASD-FEAT.

Both titles are conditional: the second title's central claim must be softened if behavior-specific observation completeness cannot be verified.

## Source materials
- Public dataset and release notes: https://zenodo.org/records/22261227
- Primary paper version reviewed in prior chats: https://arxiv.org/html/2610.04051v1
- Original code: https://github.com/sidrah-liaqat/asd-feat
- Local audits and paper/datasheet were examined in previous project chats. Codex should verify actual downloaded files and field definitions instead of inferring schemas from this plan.

## 1. Motivation and scientific problem

A model trained on infant/toddler observations may receive an audio or visual feature that has low magnitude, zero, or is unavailable. These situations have different meanings:

| State | Example | Valid interpretation |
|---|---|---|
| Observed behavioral presence | Audibly detectable vocalization was annotated during an assessable interval | Evidence the behavior occurred |
| Validly observed behavioral absence | Recording was usable **and the interval was fully assessable/annotated**, but no vocalization occurred | Evidence the behavior did not occur during that interval |
| Missing, unreliable, or unobservable | Audio missing or too unreliable to assess vocalization | **No valid determination** of behavior |

**Critical risk:** The ASD-FEAT data contain `look_face` and `vocal` labels encoded 0/1 without nulls. In the audited subset, all `valid=0` frames had both labels set to zero, but visual `valid` is face-tracking validity, not a behavior-specific coverage mask. This makes `0` an **encoded negative**, *not* proof of valid observed absence. This question remains unresolved. Do not use the three-state behavioral interpretation unless independent evidence justifies it.

The feasible core study asks if lightweight multimodal early ASD risk prediction can withstand feature absence/degradation while respecting the distinction between measurement availability and behavioral signal.

## 2. Prediction target and unit of analysis

- **Unit**: child, not frame or recording. Exactly one output probability per child for the initial experiment.
- **Prediction cutoff**: only 18-month recording and metadata measurements available by that visit. Do not use 36-month inputs as features.
- **Outcome**: `asd_36`, restricted to consistent categories `ASD` (positive class) vs `Not ASD` (negative).
- **Audited eligible cohort**: 106 children; 20 ASD, 86 Not ASD, 270 listed 18-month sessions (from local audit).
- **Holdout design so far**: fixed stratified fivefold child-level cross-validation; folds recorded in `data/results/visual_baseline_18m_v2/fold_assignments.csv`. The script's OOF results are an internal CV estimate, **not** an independent external validation cohort.

## 3. Main research questions and testable hypotheses

**RQ1 — Unimodal information.** How well do visual and audio summaries predict the 36-month outcome independently?  
H1 (testable, not assumed): audio contains complementary predictive information relative to visual gaze summaries.

**RQ2 — Standard fusion.** Does combining modalities improve performance over the stronger unimodal model and prevalence reference on the same child folds?  
H2: early/late fusion may improve ranking and probability quality. A result with no improvement must be reported.

**RQ3 — Partial observations.** How does each method behave when audio and/or visual features are removed or corrupted at controlled rates?  
H3: explicit missingness-aware/reliability-aware fusion may degrade more gracefully than comparable naive fusion, *when underlying information and evaluation patterns are matched*.

**RQ4 — Behavioral absence (conditional).** If behavior-specific observation-validity and annotation-completeness evidence exists, can a three-state representation avoid conflating a verified no-event with an unobserved event?  
H4: validated behavior-preserving evidence can improve both *absence-preservation tests* and possibly outcome prediction. **If no validation is possible, do not claim H4 was tested.**

**RQ5 — Optional extensions.** Would more sessions/longitudinal information improve results? Exclude from minimum viable paper unless feasibility, sample size, and leakage boundaries are clear.

## 4. Input representations — actual vs proposed

**Visual pilot already implemented** (six child-level predictors):
`gaze0_median`, `gaze1_median`, `gaze2_median`, `gaze0_iqr`, `gaze1_iqr`, `gaze2_iqr`.
- Use frames where `valid == 1` and `gaze0/1/2` are finite.
- Summarize each component by recording median and IQR, then equal-weight average recording summaries within child.
- All 270 audited recordings and 106 children have usable gaze; natural all-visual-missing cases were absent under this rule.
- Expert behavior labels are **not** used as predictors in this pilot.

**Audio data**: The release provides separate audio feature archives described as mel-spectrogram representations. Step 9 inspected the downloaded archives and matched them to the predefined 18-month sessions; its verified scope and remaining limits are below. Do not equate quietness, low spectrogram magnitude, missing value, or low vocalization rate with recording failure.

**November 16 Steps 9–10 update:** all 19 archives pass official checksums; all 270 predefined sessions / 106 children have unique nonempty NPY files. Step 10 fully validated all selected arrays: float32 `(112, T)`, T 4,601–44,601, 1,076,226,816 finite values including negatives. Acoustic quality, units and alignment remain unverified. Another 42 filenames encode age 18 but are absent from session metadata; they remain excluded from paired comparisons pending a separate metadata review. See `PROJECT_STATUS.md` for scope and provenance.

**Audio pilot features already extracted** (eight child-level predictors): four fixed contiguous groups of 28 mel rows; average the stored values within each group at each time column; compute temporal median and IQR; then average recording summaries equally within child. Predictors are `audio_mel_group1_median` through `audio_mel_group4_median` and the corresponding four `_iqr` columns. No additional logarithm or learned preprocessing was used. The protocol was specified before extraction in `docs/STEP10_AUDIO_FEATURE_PROTOCOL.md`; outputs are in `data/processed/audio_baseline_18m_v1/`. These compact stored-scale summaries are not validated measurements of energy, vocalization or reliability. Coarse grouping loses spectral detail, temporal summaries lose event timing, and child/adult/background contributions remain mixed. Audio uses all time columns while visual gaze uses selected valid frames; matching sessions does not establish matching observation intervals. No audio outcome model has been trained.

**Expert labels**: `look_face` and `vocal` are candidates for a *future* auxiliary behavior estimator, but their data-generating and observation-validity semantics require independent audit. Never feed held-out children's expert labels into outcome predictions.

## 5. Minimum viable baseline ladder

All methods must share the same child IDs, child folds, available predictor information, and valid missing-data treatment:

1. Simple prevalence-only predictor; use train-fold prevalence for proper OOF probability reference.
2. Visual-only LR (already completed as pilot).
3. Audio-only LR using interpretable, leakage-safe audio summaries.
4. Early-fusion LR (concatenate both modality vectors).
5. Late-fusion model combining per-modality probabilities; combination weights and calibration learned on training data only.
6. Explicit availability/missingness-mask baseline; imputation fitted on training folds only.
7. Reliability-weighted fusion *only when quality indicators have validated definitions*; otherwise label weights as heuristics, not objective measurement quality.
8. Proposed behavior-aware fusion **conditional on credible observation-validity and annotation-completeness labels**.

Try lightweight models first. Neural networks are optional when required by mel-spectrogram modeling or clear baseline limitations, but not compulsory for a strong MSc contribution.

## 6. Candidate method (not implemented; provisional)

For modality \(m\) in {audio, visual}, separately describe:
- \(a_m\): observed input availability (0 or 1, or mask derived from truly unavailable data).
- \(r_m\): independently justified reliability/quality estimate between 0 and 1, if measurable.
- \(\hat p_{b,m}\): estimated probability of behavior \(b\), computed only from appropriate available inputs using an OOF/held-out behavior estimator.

**Candidate three-state evidence**, only if the interpretation of behavioral assessment status is validated:

\[
E_{b,m}^{presence}=a_m r_m \hat p_{b,m},\quad
E_{b,m}^{absence}=a_m r_m (1-\hat p_{b,m}),\quad
E_{b,m}^{unknown}=1-a_m r_m.
\]

This is a **hypothetical representation**, not an assertion that \(1-r_m\) always corresponds to behavior being unobservable. It must be evaluated against simpler matched-info alternatives, and the calibration/semantics of \(r_m\) and \(\hat p_{b,m}\) must be assessed. If labels/validity cannot support true absence, **do not create a false 'observed absence' ground truth from label 0**. Replace the proposed evidence representation with appropriately named *availability-aware* estimates, or omit this contribution.

Possible first fusion models: masked logistic regression on concatenated features and masks; simple quality-conditioned linear weighting of calibrated audio and visual predictions; small MLP only if lighter models fail to address a justified modeling need.

## 7. Controlled degradation and missingness experiment

Build a reproducible benchmark that records exactly which modality/features were altered for which children and at what corruption level.

- Clean-condition benchmark and fixed child-level folds.
- Separate audio-only removal, visual-only removal, combined partial removal, and (where justified) plausible quality degradation.
- Use identical corruption patterns across compared methods.
- Train/evaluate separate realistic missingness scenarios; distinguish *train-time robustness* from *test-time robustness*.
- Never use missing features to imply 'no vocalization' or 'did not look at face'.
- Check whether each model receives the same source features, masks, quality indicators, and auxiliary labels; differences in information must be explicitly acknowledged.
- Define what happens if neither modality is available: abstain / indicate insufficient evidence; do not invent a confident ASD prediction as if it were observed.
- Perform repeated, seeded perturbations and report variation, avoiding over-interpretation of one split/seed.

## 8. Validation and comparisons

- **Primary metric**: average precision (AP), alongside prevalence reference.
- **Secondary**: AUROC, sensitivity, specificity, F1, MCC, Brier, appropriate confidence intervals, and diagnostic plots (PR/ROC/confusion/calibration where feasible).
- **Primary comparisons**: same children and fold IDs; proper OOF predictions; all preprocessing nested inside training folds.
- **Model tuning and operating threshold**: train/inner-validation folds only. The 0.5 threshold in Step 8 was a prespecified pilot, **not** optimized clinically.
- **Behavior estimator**: use expert labels from training children only. OOF behavior estimates are required for downstream training, with nested/appropriately cross-fitted behavior modeling to avoid downstream leakage. Check source annotation quality first.
- **Statistical uncertainty**: only 20 positives; report interval sensitivity and limits. Cluster/resample at child level, not frames; fold AP variability is descriptive. External validation is absent.
- **Ablation**: modality masks; reliability estimator; behavior estimator; presence/absence/unknown representation; fusion scheme; feature summarization.
- **Separate evaluations**: (a) outcome prediction (b) missing-modality robustness (c) **behavioral absence** preservation **only if verifiable behavioral coverage/observability exists**. Good outcome AP alone does not establish (c).

## 9. Existing pilot result (reported by researcher)

On 106 eligible children, six gaze summaries, LR with training-fold imputation/scaling and fixed stratified 5-fold OOF evaluation:

- Pooled OOF AP **0.2067** vs prevalence AP reference **0.1887**.
- Pooled AUROC **0.5645**.
- Brier **0.1633** vs OOF train-fold prevalence Brier reference **0.1531**.
- Sensitivity at 0.5 **0**, specificity **0.9767**, F1 **0**, MCC **-0.0669**; TN=84, FP=2, FN=20, TP=0.
- Five fold APs: 0.2917, 0.2246, 0.2031, 0.2923, 0.2623. Mean fold AP 0.2548 (descriptive), pooled AP 0.2067 (primary). These are expected to differ.

**Interpretation**: weak discrimination. This is a valid negative/weak baseline, not a clinically useful risk predictor or evidence of novel behavior-state reasoning.

## 10. Novelty and responsible claims

- Missingness masks, reliability weighting, multimodal fusion, confidence-aware modeling, and abstention all have substantial prior art. 'Applied to ASD-FEAT' is not sufficient novelty.
- Distinguishing *measurement unavailability* from *verified behavioral absence* may be interesting but first requires behavioral observation validity, not just labels 0/1.
- A defensible MSc fallback is a rigorous, leakage-safe, matched-condition audio/visual missingness benchmark plus honest lightweight robustness comparisons, even if three-state claims prove unsupported.
- Review recent peer-reviewed literature and preprints before claiming novelty or selecting a conference contribution.
- Do not claim clinical validation, generalizability beyond the dataset, or publication acceptance.

## 11. Scope and deliverables

**Minimum conference-oriented outcome:** reproducible cohort/feature audit; audio, visual and fusion baselines; predeclared missing-modality protocol; fair comparison against explicit-mask/reliability methods; uncertainty and limitations. Narrow title as evidence requires.

**MSc thesis expansion:** validated reliability and conditional behavior-estimation experiments (if data support), well-powered repeat perturbations, error analyses, optional longitudinal study.

**Near-term action:** All 18 planned stages (Steps 1–18) are complete. See `PROJECT_STATUS.md`, `docs/MSC_THESIS_COMPLETE_REPORT.md`, `docs/CONFERENCE_PAPER_MANUSCRIPT.md`, and `data/results/publication_figures_18m_v1/` for the complete verified empirical findings, figures, and conservative claim boundaries.
