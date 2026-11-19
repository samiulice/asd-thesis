# Step 9 consolidated audio audit — November 16, 2026

The researcher downloaded the 19 archives manually. The audit completed successfully using standard-library Python and new output directories. No raw archive was modified or extracted, no model input features were generated, and no model was trained.

## Verified findings

| Check | Result | Scope |
|---|---|---|
| Download integrity | 19/19 official SHA256 matches; 17,899,116,097 compressed bytes | All 19 archives |
| Member inventory | 1,883 nonempty regular `.npy` files; no duplicate stems or sidecars | All archive members |
| Session matching | 270/270 exact, unique full-stem matches; no missing/ambiguous/empty matches | Predefined 18-month session list |
| Child coverage | 106/106; 20 ASD, 86 Not ASD; saved folds retained | Fixed Step 7/8 cohort |
| Header inspection | Little-endian float32, C order, `(112, T)`; T = 4,601–44,001 | First 100 eligible members, parts 01–08 |
| Complete numeric inspection | 12,077,744 values finite; no NaN/infinity/exact zero; exact payload sizes | Three deterministic selected arrays only |

Partner counts are Examiner 92, Parent1 103, Parent2 75. There are 67 children with three listed sessions, 30 with two, and nine with one. These are file-presence counts, not assessments of measurement quality.

## Metadata coverage discrepancy

The archive inventory has **312 filenames encoding an 18-month visit**, of which only 270 occur in the predefined metadata session list. All **42 additional stems are absent from `session_labels.csv`**, not merely excluded by an outcome filter:

| Additional recordings | Child relationship to fixed cohort |
|---|---|
| 11 | 11 children already in the fixed 106-child cohort; nine Examiner and two Parent2 recordings |
| 31 | 11 children outside the fixed cohort; these children have 18-month subject records but no listed 18-month sessions |

All 22 affected children have 18-month subject metadata. The 11 excluded children have consistent outcomes (one ASD, ten Not ASD); their exclusion follows the original listed-session eligibility rule. This reconciles the archive's 312 age-coded filenames with the narrower 270-session analysis set, but does not explain why metadata omits those recordings.

Keep the current 270 recordings and 106 children for paired comparisons with Step 8. Do not silently add the extra 11 recordings or the 11 excluded children. Any expansion requires a separate metadata/visual-coverage review and a prespecified comparable evaluation protocol. File age here is inferred from its canonical name, not independently verified from recording content.

## Selected numeric examples

The first eligible member in each of parts 01, 10 and 19 was selected without outcome-based selection. These samples are not random or representative of all recordings.

| Part | Shape | Stored numeric range, rounded |
|---|---|---|
| 01 | `(112, 35901)` | −51.0532 to 28.9468 |
| 10 | `(112, 35935)` | −59.7467 to 20.2533 |
| 19 | `(112, 36001)` | −60.5619 to 19.4381 |

Negative values are present. Units, reference level, normalization and the exact numeric transform have not been verified. Do not assume nonnegative raw power or apply another logarithm without justification. Array lengths vary; storage length alone does not establish actual recording duration or audio/video alignment.

## Evidence and reproducibility

- [Archive inventory](archive_inventory.csv), [members](members.csv), [session coverage](session_coverage.csv), [child coverage](child_coverage.csv), [run provenance](run_metadata.json).
- [Checksum report](../audio_18m_step9_checksums_20261116/audit.txt), [per-archive hashes](../audio_18m_step9_checksums_20261116/checksums.csv), [preserved official manifest](../audio_18m_step9_checksums_20261116/official_SHA256SUMS).
- [Numeric sample report](../audio_18m_step9_samples_20261116/audit.txt), [sample CSV](../audio_18m_step9_samples_20261116/sample_payloads.csv), [sample provenance](../audio_18m_step9_samples_20261116/run_metadata.json).
- Commands and validation results are recorded in `PROJECT_STATUS.md`; six checksum tests and nine numeric-sample tests passed. The original archive audit script was used unchanged.

The original archive report describes only its own scope: its checksum and numeric-decoding limitations are addressed for their respective scopes by the separate checksum and sample reports above. Its coverage CSV intentionally retains `audio_usability=not_assessed`.

## Scientific limits and next step

File presence and numeric finiteness do not establish acoustic quality, child/adult speaker separation, behavior-specific observability or annotation completeness. No quality sidecar was found in the archive inventory. The inspected documentation provides no validated audio-specific quality mask. Expert behavior label zero remains an encoded negative, not verified behavioral absence.

Step 10 should define compact, fixed-length recording summaries and an explicit child aggregation policy using the same 270 sessions / 106 children and saved folds. Keep the additional archive recordings outside that comparison and preserve the metadata discrepancy as a limitation. Validate each complete numeric payload during that stage, account for variable lengths and stored negative values, and record any engineered quality proxy as a heuristic. Audio-only model training remains a later stage.
