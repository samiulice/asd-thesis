# Step 10 audio feature protocol v1

Specified November 16, 2026 before full-cohort extraction or audio outcome modeling.

## Scope and inputs

Use exactly the 270 metadata-listed 18-month recordings and 106 children from Steps 7–9. Validate child IDs, outcomes and the saved fivefold assignments by `sub_id`; do not generate new folds. The 42 additional age-18 archive filenames absent from session metadata remain excluded, including extra recordings for otherwise eligible children.

Source arrays are the released mel representations, with observed shape `(112, T)` and negative stored values. Units, reference level, gain normalization, speaker identity and temporal alignment remain unverified. The representation below summarizes stored numbers; it is not a vocalization, energy, loudness or reliability measurement.

## Fixed representation

Let `S[k,t]` be the stored value at mel-row index `k` and time-column index `t`.

1. Partition the 112 rows into four fixed contiguous groups, using zero-based inclusive indices: 0–27, 28–55, 56–83, 84–111. These are index ranges, not verified frequency boundaries in Hz.
2. For each group and time column, compute the arithmetic mean of its 28 stored values using Python float (double-precision) accumulation. No additional logarithm, exponentiation, clipping, centering or normalization is applied.
3. Summarize each group's time series by its median and interquartile range. For sorted values `x[0],...,x[n-1]`, calculate quantile `p` by linear interpolation at `h=(n-1)*p`: `x[floor(h)] + (h-floor(h))*(x[ceil(h)]-x[floor(h)])`. The median uses `p=0.5`; IQR is `Q(0.75)-Q(0.25)`. With `T=1`, the median is the single value and IQR is zero.
4. Average each recording-level summary equally across the selected recordings belonging to each child. Do not pool time columns across recordings or weight by length. This matches the equal-recording weighting used in Step 7; shorter recordings consequently receive equal weight.

The eight predictor columns, in order, are:

- `audio_mel_group1_median`
- `audio_mel_group2_median`
- `audio_mel_group3_median`
- `audio_mel_group4_median`
- `audio_mel_group1_iqr`
- `audio_mel_group2_iqr`
- `audio_mel_group3_iqr`
- `audio_mel_group4_iqr`

`sub_id` is a join key and `asd_36` is the target. Neither is a predictor. Fold IDs, recording counts, shape, finite-value counts and other diagnostics are audit metadata, not predictor columns.

## Validation and failure policy

Verify the 19 compressed archives against the official checksum manifest. Stream archives sequentially and decode only exact, predefined full session stems, retaining interaction-partner suffixes. Every required recording must match exactly once.

For each selected array, validate safe NPY metadata, supported floating dtype and C storage order, exact two-dimensional shape with 112 rows and positive `T`, exact payload length, and finiteness of every stored value. Hash the full member. Reject unsupported object/pickle data, malformed headers, nonfinite values, missing or duplicate matches and checksum failures. Retain diagnostic evidence but do not publish a successful child feature table if any selected recording fails. Do not silently drop a child/recording, impute, or substitute zeros.

Finite zeros and negative values are allowed and summarized normally. Constant arrays have zero IQR and remain computationally valid. Neither situation establishes behavioral absence or acoustic failure. Validation establishes numerical suitability for these calculations only.

## Leakage and computation

All transforms are fixed and act independently on each recording/child. They fit no cohort-wide parameter and use no expert behavior annotations. No supervised feature selection, tuning, scaling, imputation, model fitting or performance-based representation selection occurs in Step 10. Such learned preprocessing belongs within training folds in later steps.

Use the available Python standard library and bounded row/group buffers on CPU; no new dependencies or GPU workload is needed. Preserve raw archives and prior outputs, use new named destinations, record exact command/version/source hashes and the eight-column whitelist, and preserve the original fold assignments.

## Interpretation and limitations

Four groups provide a compact pilot representation, not an empirically established optimum. Coarse grouping loses spectral detail; median/IQR lose event timing and may suppress rare behavior. Adult speech and background sounds remain mixed with child activity. Unknown recording normalization/gain and unequal session/partner composition can confound comparisons.

Any alternative grouping or representation must be a separately specified experiment or selected inside training folds, never chosen using pooled held-out outcome performance. Acoustic reliability and annotation completeness remain unresolved; expert behavior label zero remains an encoded negative.
