# Step 13: Measurement Availability and Quality Audit Summary

Completed November 18, 2026 (`src/13_audit_measurement_quality.py`, protocol: `docs/STEP13_QUALITY_AUDIT_PROTOCOL.md`).

## 1. Validated Cohort and Step 7 Parity
- **Cohort:** `106` children (`20 ASD`, `86 Not ASD`), `270` predefined 18-month recordings across locked 5 folds.
- **Step 7 Gaze Feature Verification:** All 6 child-level gaze summaries recomputed during the Parquet scan matched `data/processed/visual_baseline_18m.csv` within `1e-12`.
- **Label Independence:** Zero expert behavior columns (`look_face`, `vocal`) were read during the scan; `asd_36` was never used to compute or transform any indicator.

## 2. Visual Source-Documented Quality vs Audio Heuristic Proxies
- **Binary Availability:** `106/106` children (`270/270` recordings) have `visual_available = 1.0` and `audio_available = 1.0` on the clean cohort.
- **Visual Tracking & Confidence (`valid`, `C_ success`, `C_ confidence`):** Across `1,556,468` total frames, `1,442,246` (`92.66%`) have `valid == 1`. Child-level `visual_valid_frame_ratio` spans `0.7613` to `0.9998` (mean `0.9389`). Within `valid == 1` frames, child-level `visual_c_success_rate_valid` spans `0.4994` to `0.9773` (mean `0.8173`) and `visual_c_confidence_mean_valid` spans `0.4967` to `0.9037` (mean `0.7770`).
- **Audio Heuristic Spread Proxies:** No source-documented acoustic quality flag exists in the ASD-FEAT release (`audio_source_quality_flag_available = False`). `26/270` recordings (affecting `20/106` children) have at least one mel group with zero temporal IQR (`audio_all_groups_positive_iqr_heuristic_proxy < 1.0`). These spread metrics are explicitly labeled `*_heuristic_proxy` and do not certify acoustic reliability or silence.
- **Cross-Modality Length Ratio ($T / F$):** Stored audio column count $T$ divided by visual frame count $F$ averages `6.2534` (min `3.6105`, max `6.6778`), confirming a consistent ~`6.67` mel columns per video frame (`~200 Hz` mel step rate at `30 fps` video) across recordings while remembering that visual gaze features summarize only `valid == 1` frames whereas audio summarizes all $T$ columns.
