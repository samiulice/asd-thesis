# ASD-FEAT Step 11 — Audio-only logistic regression (handoff)

**Scope:** Fixed 106-child cohort, 20 ASD/86 Not ASD, 18-month audio summaries predicting `asd_36`. This file is a run guide, **not a record of results**. No model was run on the actual user's data while preparing this package.

## Grounded preceding work (reported by Codex)

- Step 9: all 19 official audio archives matched checksums; 270 metadata-listed 18-month sessions uniquely available for 106 children.
- Step 10: `data/processed/audio_baseline_18m_v1/child_features.csv` contains 106 rows and eight audio predictors; all 270 chosen matrices were numerically validated. The feature protocol is `docs/STEP10_AUDIO_FEATURE_PROTOCOL.md`, and source details are in `feature_spec.json`.
- Step 8 visual baseline: pooled OOF AP 0.2067, AUROC 0.5645, Brier 0.1633. Its saved fold assignments must be reused.
- No audio-only model results exist yet in the supplied conversation transcript.

## Install (UCRT64 Git Bash, from repo root)

First place these two source files into the existing repository without replacing Steps 1–10:

- `src/11_train_audio_baseline.py`
- `tests/test_audio_baseline.py`

Then:

```bash
cd /f/ASD-thesis

# Create project environment only if missing; leave global Python unchanged.
if [ ! -f .venv/Scripts/python.exe ]; then
    py -3.11 -m venv .venv
fi
source .venv/Scripts/activate
python --version

# Use the lockfile already created by Codex if it exists.
python -m pip install --require-hashes -r \
  data/audits/audio_18m_step11_environment_20261116/requirements_step11.lock.txt
python -m pip check

# Run nine SYNTHETIC tests. Their model scores are not dataset findings.
python -m unittest discover -s tests -p 'test_audio_baseline.py' -v

# Train actual audio-only baseline and export auditable artifacts.
python src/11_train_audio_baseline.py
```

If your Codex-created lockfile is unavailable or incompatible with your local Python/platform, stop and inspect the problem before choosing an alternate install; do not edit the existing lockfile. The initial planned direct dependency pins were NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, pandas 2.2.3, and matplotlib 3.10.3.

## Expected inputs

```text
data/processed/audio_baseline_18m_v1/child_features.csv
data/processed/audio_baseline_18m_v1/feature_spec.json
data/results/visual_baseline_18m_v2/fold_assignments.csv
data/results/visual_baseline_18m_v2/oof_predictions.csv
docs/STEP10_AUDIO_FEATURE_PROTOCOL.md       (optional snapshot)
```

The script will **abort** if it finds unexpected children, outcome changes, altered folds, nonfinite audio predictors, or existing output directory. Eight predictor columns are selected only when the CSV contains exactly eight non-ID/non-target columns. If your actual CSV has other metadata columns, first inspect the Step 10 protocol and then supply exactly eight intended column names:

```bash
python src/11_train_audio_baseline.py --features 'name1,name2,name3,name4,name5,name6,name7,name8'
```

Do not include metadata, expert behavioral labels, visual inputs, fold IDs, or 36-month measurements as predictors.

## Outputs (new directory, never overwrites existing outputs)

```text
data/results/audio_baseline_18m_v1/
  oof_predictions.csv
  fold_metrics.csv
  metrics.txt
  metrics.json
  audio_vs_visual_comparison.csv
  standardized_coefficients.csv
  fold_assignments_snapshot.csv
  provenance.json
  environment_packages.txt
  ARTIFACT_SHA256SUMS.txt
  step10_feature_spec_snapshot.json
  step10_protocol_snapshot.md                 (if present)
  models/fold_1.joblib ... fold_5.joblib
```

For reproducibility, `provenance.json` records SHA256 hashes of all input files and the training script, software versions, Python executable, feature names, and fixed model configuration. `joblib` model files should be loaded only when their source is trusted; they are also tied to software versions.

## Evaluation protocol

- Child-level outer folds are exactly those saved from Step 8; folds are validated against the earlier visual predictions.
- One held-out audio probability per child; 5-fold stratification was **already established**, not recomputed.
- Median imputation, standard scaling, LR `C=1.0`, `solver=lbfgs`, `max_iter=1000`; trained separately on each fold's other four folds.
- Prespecified threshold 0.5; no tuning or selection against held-out labels.
- Pooled OOF **average precision** is primary. Also saves per-fold AP/AUROC and pooled AUROC, Brier, F1, MCC, sensitivity/specificity and confusion counts.
- The OOF training-prevalence reference comes exclusively from training children in each fold.
- Audio and visual comparison use the exact same child IDs and outcomes. **No confidence intervals or publication-level significance claims** are computed yet.
- These eight mel summaries are not direct measures of vocal behavior, acoustic quality, or behavior-label coverage.

## After the run

1. Check that every file exists and that predictions include 106 unique children/20 ASD and one probability per child.
2. Report `data/results/audio_baseline_18m_v1/metrics.txt` and `audio_vs_visual_comparison.csv` back for interpretation.
3. Keep original Step 8 outputs and all Step 9/10 audit outputs unmodified. Do not update `PROJECT_STATUS.md` to 'Step 11 complete' until the actual data have been run and reviewed.
4. Next: paired audio-versus-visual analysis and early-fusion baseline using exactly these folds; do not claim novel behavior-preserving inference from these results.
