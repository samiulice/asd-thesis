# ASD-Thesis — START HERE for Codex

**Date of handoff:** November 18, 2026.  
**Status:** All 18 steps (Steps 1–18) completed and verified: cohort/visual audits and pilot (Steps 1–8), audio archive checksums and feature extraction (Steps 9–10, `data/processed/audio_baseline_18m_v1/`), `.venv` restoration and audio-only LR (Step 11, `data/results/audio_baseline_18m_v1/`), standard multimodal baselines (Step 12, `data/results/multimodal_baselines_18m_v1/`), measurement availability/quality audit (Step 13, `data/processed/quality_indicators_18m_v1/`), conditional behavior-estimator gate and auxiliary OOF estimators (Step 14, `data/results/behavior_gate_18m_v1/`), quality-/availability-conditioned fusion (Step 15, `data/results/quality_conditioned_fusion_18m_v1/`), 20-seed missing-modality and degradation benchmark (Step 16, `data/results/missingness_benchmark_18m_v1/`), child-level bootstrap uncertainty and ablation analysis (Step 17, `data/results/statistical_uncertainty_ablations_18m_v1/`), and publication figures + final thesis/paper synthesis (Step 18, `data/results/publication_figures_18m_v1/`, `docs/MSC_THESIS_COMPLETE_REPORT.md`, `docs/CONFERENCE_PAPER_MANUSCRIPT.md`).  
**Workspace:** `F:\ASD-thesis` (UCRT64 Git Bash: `/f/ASD-thesis`).

## Required reading (in order)
1. `AGENTS.md` — binding research and coding constraints.
2. `RESEARCH_PROPOSAL.md` — complete current scientific objective, research questions, hypotheses, provisional proposed method, and claim boundaries.
3. `PLANNING_GUIDE_DECISIONS.md` — condensed, traceable decisions and unresolved assumptions from the earlier ChatGPT *Thesis Planning Guide* conversations, **not** a verbatim transcript.
4. `PROJECT_STATUS.md` — actual local workflow, scripts, reproducible Step 8 metrics, next work.
5. `EXPERIMENT_PLAN.md` — staged validation plan and model comparison requirements.

## Important distinctions
- **Inspected locally**: metadata and saved feature/fold IDs confirm 106 children (20 ASD, 86 Not ASD), 270 listed sessions; saved visual audits support 270 matches. Step 8 metrics were recomputed from predictions: AP 0.2067, AUROC 0.5645, Brier 0.1633. The visual archive was not rescanned and models were not refitted during this verification. The November 15 inventory finding of 0/19 local audio parts is historical; manual acquisition and Steps 9–10 are now complete.
- **November 16 audio evidence**: 1,883 nonempty NPY files; unique matches for all 270 predefined sessions / 106 children. Step 10 fully validated these 270 arrays: float32 `(112, T)`, T 4,601–44,601, all 1,076,226,816 cells finite. Four fixed mel-row groups, each summarized by temporal median/IQR, then equally averaged across recordings, provide eight child predictors. See `PROJECT_STATUS.md` for commands and limits.
- **Metadata gap:** 42 additional age-18 archive filenames are absent from session metadata (11 extra recordings for fixed-cohort children; 31 for 11 excluded children). Keep them outside the current paired comparison pending separate review.
- **Not verified**: that behavior label 0 is a validly observed, fully assessed absence; acoustic quality, scale/units and temporal alignment; any predictive benefit of the audio features or a proposed reliability-aware fusion method; novelty or clinical readiness. Numeric validation covers the 270 selected arrays, not every array in the release.
- **Current active idea**: conditional, behavior-preserving reliability-aware multimodal model and missing-feature robustness benchmark; if observation completeness cannot be validated, narrow claims to measurement availability/reliability and robustness, **not true behavioral absence**.

## Completed Roadmap (Steps 1–18)
Read `PROJECT_STATUS.md`, `docs/MSC_THESIS_COMPLETE_REPORT.md`, `docs/CONFERENCE_PAPER_MANUSCRIPT.md`, and the Step 10–18 protocols in `docs/`. All processed features, audits, OOF predictions, benchmark runs, bootstrap CIs, and publication figures (`PNG`/`PDF`) are saved and SHA256-verified under `data/`. Preserve prior outputs and the original fold file. Do not infer behavioral absence from missingness, tracking flags or numeric values.

## Working locally vs Cloud
Local Codex/VS Code extension can inspect the directory directly with user-granted permissions; Codex Cloud does not automatically inherit local `F:` drive files. Large ASD-FEAT archives should not be put into a public Git repository. A full prior ChatGPT conversation is **not automatically imported** into Codex by these files.
