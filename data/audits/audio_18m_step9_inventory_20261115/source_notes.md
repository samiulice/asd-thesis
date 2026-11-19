# Step 9 source notes and proposed acquisition

Reviewed November 15, 2026. The local inventory ran successfully, but no audio archive was available or inspected. The researcher confirmed the files have not been downloaded.

## Official documentation expectations

- [Zenodo release](https://zenodo.org/records/22261227): 19 audio archives, `audio_features.part01.tar.gz` through `audio_features.part19.tar.gz`, approximately 17.9 GB compressed in total (sum of rounded displayed sizes). The page provides MD5 checksums and a separate SHA256SUMS file. No local archive checksum has been verified.
- [Release README](https://zenodo.org/records/22261227/files/README.md?download=1): nominal mel shape `(112, T)`, 1,883 audio recordings across the full release, shared `<sub_id>_<visit>_<partner>` stems. These release-wide counts do not establish coverage of the selected 270 sessions.
- [Paper section 3.2.8](https://arxiv.org/html/2610.04051v1#S3.SS2.SSS8): 48 kHz source audio, 1,024-sample frames, 240-sample hop, 2,048-point STFT, 112 mel bands; example `(112, 36001)` for 180 seconds. Inference: nominal hop is 5 ms (200 time steps/second), so columns must not be identified with 30 Hz visual frames.

## Still unverified

Actual serialization/extensions, numeric dtype, magnitude/power/log scale, normalization, padding, alignment offsets, child/adult speaker separation, finite-value coverage and per-child audio usability. The reviewed sources did not provide a usable audio-specific quality or annotation-completeness mask. Low intensity or silence must not be labeled failure or missingness. Behavior label zero remains an encoded negative.

The new script can list archive members sequentially and inspect bounded serialization headers. This is not full numeric decoding or checksum/integrity validation; actual formats must guide the next inspection.

## Proposed next action, pending approval

1. Download the 19 original audio archives from the linked release into a new `data/raw/audio_features/` directory, preserving names and never replacing existing files. Fetch official checksums and verify downloads. No download was performed in this stage.
2. Stream the archives without extracting the whole dataset. Write a new named audit directory rather than replacing this inventory. Check full partner-specific stems against all 270 sessions and retain fixed child folds.
3. Inspect bounded decoded samples once actual serialization is known; assess dimensions, finite values, timing and documented quality information. Any required dependency installation is a separate approval gate.
4. Review coverage and limitations before selecting audio features or training models.

Approval is required by AGENTS.md before major downloads. Available disk space was measured by the inventory and recorded in run_metadata.json; recheck it immediately before acquisition.
