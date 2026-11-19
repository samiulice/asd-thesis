# ASD-Thesis — Repository instructions for Codex

## Purpose and scope
- MSc thesis: **Behavior-Preserving Reliability-Aware Multimodal Learning for Robust Early Autism Spectrum Disorder Risk Prediction Using ASD-FEAT**.
- Conference paper (working title): **Distinguishing Measurement Unreliability from Behavioral Absence in Early ASD Risk Prediction Using ASD-FEAT**.
- Goal: predict the 36-month ASD outcome (`asd_36`) using only features available from 18-month recordings, evaluating audio-only, visual-only, multimodal, missing-modality, and eventually observation-state-aware approaches.
- Current progress and observed metrics are recorded in `PROJECT_STATUS.md`. **Read that file before any work.**
- Primary sources: https://zenodo.org/records/22261227 ; https://arxiv.org/html/2610.04051v1 ; https://github.com/sidrah-liaqat/asd-feat . Verify claims against actual local files and official sources.

## Environment and repository
- Windows laptop, primary workspace `F:\ASD-thesis`; UCRT64 Git Bash path `/f/ASD-thesis`.
- Run scripts from the repository root. The expected `.venv` was absent on November 16; Steps 9–10 used global Python 3.15.2 with the standard library. Locate/restore a reproducible analysis environment before Step 11; do not assume model dependencies are installed.
- Repository directories: `src/` scripts, `data/raw/` immutable sources, `data/audits/` reports, `data/processed/` derived features, `data/results/` predictions and metrics.
- 16 GB RAM, NVIDIA RTX 5060 Laptop GPU with 8 GB VRAM. Use CUDA where appropriate for GPU-suitable workloads, verify availability first; use CPU for light scikit-learn models and I/O. Stream large archives rather than fully loading into memory.

## Scientific rules (mandatory)
1. Never equate missing or unreliable measurements with behavioral absence.
2. Expert behavior label `0` is an **encoded negative**, not a verified, validly observed behavioral absence. Observation and annotation completeness are unresolved; do not claim state disentanglement based on this label alone.
3. Keep observation availability, signal quality, behavioral labels, and learned behavior probabilities conceptually and computationally separate.
4. Use 18-month information only for predictors; `asd_36` is the future target. Never use outcome columns or downstream labels as predictors.
5. Split at the CHILD level. Keep every window, recording, session, and visit of one child in one fold.
6. Reuse saved child-level fold IDs in `data/results/visual_baseline_18m_v2/fold_assignments.csv` by `sub_id`. Never create incompatible folds for model comparisons.
7. Fit imputation, scaling, feature selection, tuning, behavior estimators, and any other learned preprocessing on training children only. Use out-of-fold behavior estimates as input to downstream training; never use test children's expert annotations as predictive inputs.
8. Primary metric: average precision (AP). Also report AUROC, Brier, sensitivity, specificity, F1, MCC, confusion counts, and uncertainty where appropriate. Keep threshold selection within training/validation data; 0.5 in Step 8 is a fixed pilot threshold.
9. Compare methods under equivalent underlying information and held-out children; do not report test-tuned thresholds as unbiased results.
10. Findings and scientific novelty are unproven until demonstrated. Report weaknesses, uncertainty, and negative results. Do not claim clinical validity.

## Coding and change controls
- Inspect current scripts, files, command outputs, schemas, and tests before edits; do not invent feature names or paths.
- Start with a read-only repository audit and a specific plan. Request approval before changing working analysis scripts, deleting files, overwriting results, installing new dependencies, performing major downloads, or making commits/pushes.
- Preserve `data/raw/` unchanged; write derived outputs to new, named locations. Do not upload or commit raw datasets or the `.venv` directory. Respect existing `.gitignore`; check for large files before staging Git changes.
- Keep scripts reproducible: explicit inputs/outputs, seed, parameters, validation, descriptive logging, and tested error handling.
- Prefer efficient, simple statistical baselines; do not introduce neural networks without evidence-based motivation.
- Report what was actually executed vs what was merely proposed. Do not assert a script passed on the user's data unless the terminal log confirms it.
- After each stage, update `PROJECT_STATUS.md` with scripts, files, commands, counts, results, limitations, and exact next step.

## Immediate scope
- **Steps 9–10:** completed November 16 after manual archive download. Step 10 rechecked all 19 official SHA256 values and fully validated all 270 predefined arrays / 106 children (1,076,226,816 finite values). Eight fixed stored-scale audio summaries are saved in `data/processed/audio_baseline_18m_v1/child_features.csv`; protocol: `docs/STEP10_AUDIO_FEATURE_PROTOCOL.md`; consolidated audit: `data/audits/audio_18m_step10_20261116/summary.md`. The 42 additional age-18 archive members remain excluded.
- **Steps 11–18:** completed November 18 after restoring `.venv` (Python 3.11.9, hash-locked `requirements_step11.lock.txt`). Step 11 trained the matched audio-only LR baseline (`src/11_train_audio_baseline.py`, `data/results/audio_baseline_18m_v1/`; pooled OOF AP `0.2122`, AUROC `0.4669`, Brier `0.1587`). Step 12 trained the four standard multimodal baselines (`src/12_train_multimodal_baselines.py`, `data/results/multimodal_baselines_18m_v1/`: `early_fusion_lr` AP `0.1986`, `early_fusion_masked_lr` AP `0.1986`, `late_fusion_stacked_lr` AP `0.1506`, `late_fusion_equal_mean` AP `0.1999` / Brier `0.1571`). Step 13 audited measurement availability vs source-documented visual quality (`valid`, `C_ success`, `C_ confidence`) and heuristic audio spread proxies (`src/13_audit_measurement_quality.py`, `data/processed/quality_indicators_18m_v1/`, `data/audits/quality_18m_step13_20261118/`). Step 14 evaluated the conditional behavior-estimator gate (`three_state_absence_verified = False`) and cross-fitted bounded logit-Ridge auxiliary estimators (`src/14_evaluate_behavior_estimator_gate.py`, `data/results/behavior_gate_18m_v1/`). Step 15 trained the four quality-/availability-conditioned fusion models (`src/15_train_quality_conditioned_fusion.py`, `data/results/quality_conditioned_fusion_18m_v1/`; `visual_quality_only_weighted_late_fusion` achieved best multimodal AP `0.2010` and best overall model Brier `0.1570`). Step 16 executed the 20-seed controlled missing-modality and degradation benchmark across two regimes and four scenarios (`src/16_run_missingness_degradation_benchmark.py`, `data/results/missingness_benchmark_18m_v1/`). Step 17 computed child-level stratified and unstratified bootstrap 95% CIs ($B=10{,}000$), paired model comparisons, 6-dimension ablations, calibration diagnostics, nested threshold sensitivity, and subgroup error profiles (`src/17_statistical_uncertainty_and_ablations.py`, `data/results/statistical_uncertainty_ablations_18m_v1/`). Step 18 generated the five multi-panel publication figures (`PNG` + `PDF` in `data/results/publication_figures_18m_v1/` via `src/18_generate_publication_figures.py`) and synthesized the complete MSc thesis report (`docs/MSC_THESIS_COMPLETE_REPORT.md`) and conference paper manuscript (`docs/CONFERENCE_PAPER_MANUSCRIPT.md`).
- **Status:** All 18 stages complete. Numeric validation and heuristic spread proxies do not establish acoustic quality or behavioral observability. Behavioral label zero and annotation completeness remain unresolved.

## Additional Codex handoff context
- On startup, also read `START_HERE.md`, `RESEARCH_PROPOSAL.md`, `PLANNING_GUIDE_DECISIONS.md`, and `EXPERIMENT_PLAN.md` (after this `AGENTS.md` and before implementation decisions).
- `PLANNING_GUIDE_DECISIONS.md` is a synthesized decision record, not a verbatim prior-chat transcript. Preserve documented uncertainty and the active project scope.
