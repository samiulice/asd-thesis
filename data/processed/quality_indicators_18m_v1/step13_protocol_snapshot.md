# Step 13 measurement availability and quality audit protocol v1

Specified November 18, 2026 before scanning `data/raw/parquet_files.tar.gz` for quality indicators or training any quality-conditioned fusion model.

## 1. Scientific purpose and claim boundaries

Step 12 established that standard unimodal and multimodal baselines on the clean 18-month cohort (`106` children: `20 ASD`, `86 Not ASD`; `270` predefined sessions) have modest discrimination (`audio_only` pooled AP `0.2122`, `visual_only` AP `0.2067`, `early_fusion_lr` AP `0.1986`, `late_fusion_equal_mean` AP `0.1999` / Brier `0.1571`). Before implementing quality-conditioned fusion (Step 15) or controlled missing-modality perturbation experiments (Step 16), Step 13 audits what measurement availability and signal-quality information actually exists in the 18-month release.

Mandatory scientific boundaries (`AGENTS.md` Rules 1–3, `EXPERIMENT_PLAN.md` Step 13):

1. **Binary availability $\neq$ signal quality $\neq$ behavioral presence/absence:**
   - **Availability ($a_m \in \{0, 1\}$)** records only whether a usable measurement representation is present for modality $m$.
   - **Source-documented quality ($q_{\text{vis}} \in [0, 1]$)** records measurement-tool tracking and confidence indicators documented in the source schema (`valid`, `C_ success`, `C_ confidence`).
   - **Heuristic structural/spread proxies ($h_{\text{aud}}$)** summarize numerical spread properties when no source-documented quality flag exists; they must be explicitly labeled as `*_heuristic_proxy` and never presented as objective acoustic SNR or behavioral silence/absence.
2. **No behavior-label or outcome leakage:**
   - Do not read or use expert behavior columns (`look_face`, `look_object`, `smile`, `vocal`) when computing availability or quality indicators.
   - Do not use the 36-month outcome (`asd_36`) to select, scale, or threshold quality indicators.

## 2. Recording-level definitions (270 predefined 18-month sessions)

### 2.1 Visual modality (source-documented Parquet fields)

From each recording's Parquet table in `data/raw/parquet_files.tar.gz`, read only `valid`, `C_ success`, `C_ confidence`, `gaze0`, `gaze1`, `gaze2`:

- `visual_total_frames` ($F$): total rows in the Parquet table ($F > 0$).
- `visual_valid_frames`: count of rows with `valid == 1`.
- `visual_usable_gaze_frames`: count of rows with `valid == 1` and finite `gaze0`, `gaze1`, `gaze2`.
- `visual_available`: `1.0` if `visual_usable_gaze_frames > 0`, else `0.0`.
- `visual_valid_frame_ratio`: `visual_valid_frames / visual_total_frames` $\in [0, 1]$.
- `visual_usable_gaze_ratio`: `visual_usable_gaze_frames / visual_total_frames` $\in [0, 1]$.
- `visual_c_success_rate_all`: fraction of all $F$ rows with `C_ success == 1` $\in [0, 1]$.
- `visual_c_success_rate_valid`: fraction of `valid == 1` rows with `C_ success == 1` $\in [0, 1]$ (`NaN` if `visual_valid_frames == 0`).
- `visual_c_confidence_mean_all`: arithmetic mean of `C_ confidence` across all $F$ rows.
- `visual_c_confidence_mean_valid`: arithmetic mean of `C_ confidence` across `valid == 1` rows.
- `visual_c_confidence_median_valid`: median (`p = 0.5`) of `C_ confidence` across `valid == 1` rows using linear interpolation at $h = (n - 1)p$.
- `visual_c_confidence_iqr_valid`: interquartile range (`Q(0.75) - Q(0.25)`) of `C_ confidence` across `valid == 1` rows.

### 2.2 Audio modality (binary availability and heuristic spread proxies)

The ASD-FEAT audio release (`data/raw/audio_features/audio_features.part01..19.tar.gz`) provides `.npy` mel-spectrogram arrays of shape `(112, T)` without any sidecar acoustic quality flag, SNR estimate, clipping counter, or diarization mask (`audio_source_quality_flag_available = False`). Using the validated Step 10 recording tables (`data/audits/audio_18m_step10_20261116/recording_validation.csv` and `data/processed/audio_baseline_18m_v1/recording_features.csv`):

- `audio_time_columns` ($T$): validated column count of the `(112, T)` array.
- `audio_finite_cell_ratio`: `finite_count / array_cells` (`1.0` for all 270 validated arrays).
- `audio_available`: `1.0` if `status == "numeric_validated"` and `audio_finite_cell_ratio == 1.0` and $T > 0$, else `0.0`.
- `audio_nonzero_iqr_group_fraction_heuristic_proxy`: fraction of the four Step 10 mel-row groups (`group1..group4`) whose recording-level temporal IQR is strictly positive (`> 0.0`), in $\{0.0, 0.25, 0.50, 0.75, 1.0\}$.
- `audio_all_groups_positive_iqr_heuristic_proxy`: `1.0` if all four mel groups have positive temporal IQR (`> 0.0`), else `0.0`.
- `audio_mean_group_iqr_heuristic_proxy`: arithmetic mean of `audio_mel_group1_iqr` through `audio_mel_group4_iqr` in stored units.

### 2.3 Cross-modality temporal length diagnostic

- `audio_to_visual_columns_per_frame`: $T / F$ (`audio_time_columns / visual_total_frames`), a diagnostic ratio comparing stored mel-spectrogram column count against Parquet video frame count for each matched session stem.

## 3. Child-level aggregation (106 fixed-cohort children)

To match the equal-recording weighting used in Step 7 (visual features) and Step 10 (audio features), each child's quality/proxy indicators are computed as the equal-weight arithmetic mean of their recording-level indicators across their metadata-listed 18-month sessions (`1`, `2`, or `3` recordings per child). Child-level availability (`visual_available`, `audio_available`) is `1.0` if the child has at least one available recording in that modality, alongside `visual_available_recording_fraction` and `audio_available_recording_fraction`.

## 4. Verification and failure policy

1. Recompute the six Step 7 child-level gaze features during the Parquet scan and verify they match `data/processed/visual_baseline_18m.csv` within `1e-12`.
2. Verify all 270 session stems, 106 child IDs, `asd_36` outcomes, and 5-fold assignments against `data/results/visual_baseline_18m_v2/fold_assignments.csv` and Step 10's `recording_validation.csv`.
3. Reject nonfinite or out-of-domain tracking flags (`valid` $\notin \{0, 1\}$, `C_ success` $\notin \{0, 1\}$) or nonfinite `C_ confidence`.
4. Publish outputs atomically to `data/processed/quality_indicators_18m_v1/` and `data/audits/quality_18m_step13_20261118/`, refusing to overwrite existing directories or modify any prior files.
