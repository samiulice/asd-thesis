# Step 10: completed audio feature extraction

Completed November 16, 2026. The actual extraction command exited 0:

```powershell
python -B src/10_build_audio_baseline_features.py --output-dir data/processed/audio_baseline_18m_v1 --audit-dir data/audits/audio_18m_step10_20261116
```

## Validated scope

- Exactly 270 predefined 18-month recordings, 106 children (20 ASD / 86 Not ASD), original saved folds and targets. No selected recording/child dropped or added; all 42 additional age-18 archive members excluded.
- All 19 compressed archive SHA256 values match the official manifest again. All selected NPY payload lengths match their headers; full member hashes are in `recording_validation.csv`.
- All 270 arrays are little-endian float32, C order, `(112, T)` with T 4,601–44,601. All **1,076,226,816 cells are finite**; 1,070,781,857 are negative and none are exactly zero. No missing/duplicate selected sessions or validation failures.
- Child coverage remains 67 children with three sessions, 30 with two, nine with one. Storage-column lengths are not independently verified recording durations.

## Representation and outputs

`docs/STEP10_AUDIO_FEATURE_PROTOCOL.md` was specified before extraction and hashed in `run_metadata.json`. Four contiguous groups of 28 mel rows are averaged within each time column in the stored scale. Temporal median and IQR use linear interpolation at `(n-1)*p`. Equal arithmetic means of the recording summaries produce each child's eight features. No pooling of time columns across recordings, duration weighting, extra logarithm or learned preprocessing is used.

`data/processed/audio_baseline_18m_v1/` contains:

- `child_features.csv`: 106 rows, `sub_id`, `asd_36`, eight whitelisted predictors.
- `recording_features.csv`: 270 rows with the eight recording summaries.
- `feature_spec.json`: exact predictor order, grouping, quantile and aggregation definitions.

IDs, targets, folds, lengths and validation counts are not predictors. Audit tables retain acoustic quality as `not_assessed`. Three recording group-3 IQRs and 26 recording group-4 IQRs are zero; one child's group-4 IQR is zero. These are retained numerical summaries and do not imply silence, invalidity or absent behavior.

## Verification and preservation

The script used Python 3.15.2 standard-library CPU processing with bounded row/group buffers. Scan/extraction elapsed time was 229.93 seconds, console completion 230.2 seconds. No dependencies were installed or raw files unpacked. `run_metadata.json` records the command, environment, input/protocol/script hashes, specification and no failures.

`python -B -m unittest discover -s tests -p test_audio_features.py -v` passed 17 synthetic tests, including known quantiles/features, numeric format variants, bounded reads, aggregation, label independence and rejection/protection cases. Post-run artifact verification checked feature finiteness, IQRs, aggregation, fixed IDs/targets/folds and provenance. All 54 protected pre-existing scripts/tests/audits/features/results matched their before-run SHA256 hashes. The original archives match official checksums; source metadata hashes are recorded.

## Interpretation and next step

This validates numeric suitability for the specified calculations only. Acoustic quality, scale/units, gain normalization, speaker identity, audio/visual temporal correspondence and behavior-specific annotation completeness remain unverified. Matching session names does not establish identical observed intervals: gaze features use valid frames while audio summaries use all stored columns. Four groups and median/IQR form a compact pilot, with loss of spectral detail and event timing. Expert behavior label 0 remains an encoded negative.

No audio outcome model was trained. Step 11 is a matched audio-only logistic-regression pilot on these eight features and the saved child folds, after resolving the missing analysis environment. Fit learned preprocessing inside training folds; save OOF probabilities and metrics in a new `data/results/` directory. Do not use extraction diagnostics or outcome labels as predictors.
