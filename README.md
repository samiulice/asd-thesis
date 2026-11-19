# Behavior-Preserving Reliability-Aware Multimodal Learning for Robust Early ASD Risk Prediction Using ASD-FEAT

[![Python 3.11.9](https://img.shields.io/badge/Python-3.11.9-blue.svg)](https://www.python.org/)
[![Dataset: ASD-FEAT](https://img.shields.io/badge/Dataset-Zenodo%2022261227-green.svg)](https://zenodo.org/records/22261227)
[![Tests: 81 Passing](https://img.shields.io/badge/Unit%20Tests-81%20Passed-brightgreen.svg)](tests/)

This repository contains the complete, reproducible 18-stage empirical audit, feature extraction pipeline, multimodal baseline ladder, controlled missing-modality benchmark, child-level bootstrap uncertainty analysis, publication figures, MSc thesis report, and LaTeX conference manuscript for predicting **36-month autism spectrum disorder outcome (`asd_36`) using only 18-month multimodal recordings** from the public **ASD-FEAT** dataset (`N = 106` children: `20 ASD`, `86 Not ASD` across `270` metadata-listed recording sessions).

---

## 1. Key Scientific Scope & Core Findings

- **Thesis Title:** *Behavior-Preserving Reliability-Aware Multimodal Learning for Robust Early Autism Spectrum Disorder Risk Prediction Using ASD-FEAT*
- **Conference Paper Title (`papers/paper01_asd_feat_18m_conference/`):** *Auditing Measurement Reliability, Encoded Behavioral Labels, and Missing-Modality Robustness in Early ASD Risk Prediction Using ASD-FEAT*
- **Primary Sources:**
  - Dataset Release: [Zenodo Record 22261227](https://zenodo.org/records/22261227)
  - Paper Preprint: [arXiv:2610.04051v1](https://arxiv.org/html/2610.04051v1)
  - Upstream Code: [github.com/sidrah-liaqat/asd-feat](https://github.com/sidrah-liaqat/asd-feat)

### Summary of Main Findings
1. **Encoded Negatives vs. Verified Behavioral Absence (Gate H4 Closed):** Auditing all `1,556,468` visual frames across the 270 Parquet sessions shows that all `114,222` untracked frames (`valid == 0`) are coded `0` for `look_face` and `vocal`, while `25,445` `look_face == 1` (`12.06%`) and `28,505` `vocal == 1` (`19.61%`) frames occur when OpenFace `C_ success == 0`. Without an independent observation-completeness mask, binary `0` is strictly an *encoded negative* (`three_state_absence_verified = False`).
2. **Archive Audit & Temporal Alignment Discovery:** All 270 sessions match 270 Parquet files and 270 finite `(112, T)` `float32` mel-spectrogram `.npy` arrays (`1,076,226,816` finite values across 19 SHA256-verified `.tar.gz` archives), while `42` additional undocumented age-18 `.npy` files in the archives are absent from `session_labels.csv`. Furthermore, audio column count $T$ divided by `valid == 1` visual frames $F_{\text{valid}}$ is tightly concentrated at `median = 6.6693` (`SD = 0.0382`, matching $200\text{ Hz} / 30\text{ fps} = 6.6667$).
3. **Clean-Cohort Discrimination & Calibration (10-Model Ladder):** On the locked 5-fold child split (`N = 106`), parameter-free late fusion weighted by source-documented OpenFace tracking/confidence indicators (`visual_quality_only_weighted_late_fusion`) achieves the highest multimodal AP (`0.2010`), lowest Brier score (`0.1570`), and lowest 5-bin Expected Calibration Error (`ECE = 0.0572`), significantly reducing Brier error relative to 14-feature early concatenation ($\Delta\text{Brier} = -0.0181$, 95% CI `[-0.0349, -0.0042]`).
4. **Missing-Modality & Quality Stratification:** Across `7,209` perturbation runs (`20` seeds, `10%–50%` removal/noise), quality- and availability-conditioned late fusion explicitly abstains when both modalities are missing and avoids early-fusion miscalibration (`Brier = 0.1598–0.1670` vs. `0.2142–0.2294`). Held-out discrimination is substantially higher in children with above-median visual tracking quality (`AP = 0.2833`, `AUROC = 0.6140`) than below-median quality (`AP = 0.1754`, `AUROC = 0.4488`).

---

## 2. Repository Structure & Git Tracking Policy

```text
ASD-thesis/
├── src/                                  # Numbered reproducible pipeline scripts (Steps 01–18)
├── tests/                                # 81 synthetic unit & leakage-guard tests
├── docs/                                 # Stage protocols, run guides, and full MSc thesis report
│   ├── MSC_THESIS_COMPLETE_REPORT.md     # Complete MSc thesis synthesis (Steps 1–18)
│   └── CONFERENCE_PAPER_MANUSCRIPT.md    # Markdown synthesis of the conference manuscript
├── papers/                               # LaTeX paper manuscripts (tracked in Git)
│   ├── README.md                         # Guide for adding future papers
│   ├── paper01_asd_feat_18m_conference/  # Conference Paper 01 LaTeX project
│   │   ├── main.tex                      # Two-column LaTeX source
│   │   ├── references.bib                # BibTeX bibliography
│   │   └── figures/                      # Vector PDF & 300-DPI PNG figures (fig1..fig5)
│   └── paper01_asd_feat_18m_conference_overleaf.zip  # Ready-to-upload Overleaf package
├── data/
│   ├── raw/                              # [GIT-IGNORED] Raw Zenodo archives & metadata
│   │   ├── asd_feat_metadata/            # Ignored by .gitignore
│   │   ├── audio_features/               # Ignored by .gitignore (19 .tar.gz parts, ~17.1 GB)
│   │   └── parquet_files.tar.gz          # Ignored by .gitignore (~5.35 GB)
│   ├── processed/                        # [GIT-TRACKED] Derived child/session feature CSVs
│   ├── audits/                           # [GIT-TRACKED] Schema, checksum, & quality audit reports
│   └── results/                          # [GIT-TRACKED] OOF predictions, CIs, & publication figures
├── AGENTS.md                             # Mandatory scientific & engineering rules
├── RESEARCH_PROPOSAL.md                  # Research questions, hypotheses, & claim boundaries
├── EXPERIMENT_PLAN.md                    # 18-step experimental roadmap
├── PROJECT_STATUS.md                     # Detailed stage-by-stage execution ledger
└── .gitignore                            # Untracks ONLY data/raw/* datasets & .venv; tracks results
```

> **Important Note on `.gitignore` (What Is Tracked vs. What You Must Download):**
> - **Tracked (Included in Git):**
>   - `data/results/` (all Step 8, 11, 12, 14, 15, 16, 17, and 18 metrics, OOF predictions, and publication figures)
>   - `data/processed/` (derived child-level feature tables and quality indicators)
>   - `data/audits/` (all verification reports and SHA256 manifests)
>   - `src/`, `tests/`, `docs/`, `papers/`, and all root markdown files
> - **Ignored (Untracked — Must Be Downloaded Locally Before Running Raw-Data Steps):**
>   - `data/raw/audio_features/` (`19` `.tar.gz` parts, `~17.07 GB`)
>   - `data/raw/parquet_files.tar.gz` (`~5.35 GB`)
>   - `data/raw/asd_feat_metadata/` (`labels/`, `aggregate/`, `data_splits/`)
>   - `.venv/` and `asd-feat/.venv/` (local Python virtual environments)

---

## 3. Prerequisite: Downloading the Untracked Raw Dataset (`data/raw/`)

Because the raw ASD-FEAT archives exceed `22.4 GB`, they are excluded from Git via `.gitignore`. Before running any raw-data audit or feature extraction script (**Steps 1–7, 9–10, 13, and 14**), download the official dataset release from **[Zenodo Record 22261227](https://zenodo.org/records/22261227)** and place the files into `data/raw/` using the exact directory layout below:

```text
data/raw/
├── asd_feat_metadata/
│   ├── labels/
│   │   ├── subject_labels.csv                  # Required (202 subjects)
│   │   └── session_labels.csv                  # Required (1,129 session rows)
│   ├── aggregate/                              # Optional aggregate metadata CSVs
│   └── data_splits/                            # Optional upstream fold definitions
├── parquet_files.tar.gz                        # Required for visual Steps 3–7, 13–14 (~5.35 GB)
└── audio_features/
    ├── audio_features.part01.tar.gz            # Required for audio Steps 9–10 (~17.07 GB total)
    ├── audio_features.part02.tar.gz
    ├── ...
    └── audio_features.part19.tar.gz
```

- **Verify Raw Archive Checksums:** Once downloaded, you can verify all 19 audio `.tar.gz` parts against their official Zenodo SHA256 digests (`data/audits/audio_18m_step9_checksums_20261116/official_audio_archive_sha256.csv`) by running:
  ```powershell
  .\.venv\Scripts\python.exe -B src/09_inventory_18m_audio_archives.py --mode full
  ```
- **Running Downstream Modeling Without Raw Archives:** Because the extracted child-level feature tables (`data/processed/`) and fold assignments (`data/results/visual_baseline_18m_v2/fold_assignments.csv`) are tracked in Git, you can run the unit test suite (`tests/`) and the downstream modeling, robustness, bootstrap, and figure-generation scripts (**Steps 8, 11, 12, 15, 16, 17, and 18**) immediately after cloning the repository even before downloading `data/raw/`.

---

## 4. Environment Setup

The modeling and analysis pipeline uses **Python 3.11.9** with hash-locked dependencies (`numpy==2.2.6`, `scipy==1.15.3`, `pandas==2.2.3`, `scikit-learn==1.7.2`, `joblib==1.6.0`, `matplotlib==3.10.3`, plus `pyarrow` for raw Parquet streaming in Steps 5–7 and 13).

### Create & Activate `.venv` on Windows (PowerShell)
```powershell
# 1. Create the virtual environment at the repository root
C:\Users\samiu\AppData\Local\Python\pythoncore-3.11-64\python.exe -m venv .venv

# 2. Install the hash-locked dependencies
.\.venv\Scripts\python.exe -m pip install --require-hashes -r data/audits/audio_18m_step11_environment_20261116/requirements_step11.lock.txt

# 3. Verify package consistency
.\.venv\Scripts\python.exe -m pip check
```

---

## 5. How to Run the Analysis Pipeline & Unit Tests

All derived child-level feature tables (`data/processed/`) and out-of-fold results (`data/results/`) are already generated, hash-verified (`ARTIFACT_SHA256SUMS.txt`), and committed in the repository.

### 5.1 Run the Full Unit Test Suite (81 Tests, No Raw Archives Required)
All unit tests run on synthetic fixtures and verify child-level leakage guards, fold alignment, clean-cohort parity, abstention accounting, and figure generation:
```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_*.py" -v
```

### 5.2 Stage-by-Stage Execution Commands (Steps 1–18)
*(Ensure you have downloaded `data/raw/` per Section 3 before running Steps 1–7, 9–10, 13, or 14.)*
By default, scripts refuse to overwrite existing output directories to protect verified artifacts. To re-run a stage into a new folder, pass `--output-dir <new_path>` (or `--overwrite` where supported):

```powershell
# Steps 1–8: Cohort audit, visual Parquet validation, 6-feature gaze extraction, & visual LR baseline
.\.venv\Scripts\python.exe -B src/01_inspect_metadata.py
.\.venv\Scripts\python.exe -B src/02_check_18m_cohort.py
.\.venv\Scripts\python.exe -B src/03_verify_18m_parquet_matches.py
.\.venv\Scripts\python.exe -B src/04_inspect_parquet_schema.py
.\.venv\Scripts\python.exe -B src/05_audit_18m_parquet_files.py
.\.venv\Scripts\python.exe -B src/06_check_label_quality_relationship.py
.\.venv\Scripts\python.exe -B src/07_extract_18m_visual_baseline_features.py
.\.venv\Scripts\python.exe -B src/08_train_visual_baseline_v2.py

# Steps 9–10: Audio archive SHA256 verification & 8-feature mel-spectrogram extraction
.\.venv\Scripts\python.exe -B src/09_inventory_18m_audio_archives.py --mode full
.\.venv\Scripts\python.exe -B src/10_extract_18m_audio_baseline_features.py

# Step 11: Matched audio-only LR baseline (AP = 0.2122, AUROC = 0.4669, Brier = 0.1587)
.\.venv\Scripts\python.exe -B src/11_train_audio_baseline.py

# Step 12: Standard multimodal baselines (early, masked early, stacked late, equal-weight late)
.\.venv\Scripts\python.exe -B src/12_train_multimodal_baselines.py

# Step 13: Measurement availability & source-documented visual vs heuristic audio quality audit
.\.venv\Scripts\python.exe -B src/13_audit_measurement_quality.py

# Step 14: Conditional behavior-estimator gate (Gate H4) & cross-fitted OOF behavior estimators
.\.venv\Scripts\python.exe -B src/14_evaluate_behavior_estimator_gate.py

# Step 15: Quality-/availability-conditioned multimodal fusion (best multimodal AP = 0.2010, Brier = 0.1570)
.\.venv\Scripts\python.exe -B src/15_train_quality_conditioned_fusion.py

# Step 16: Controlled missing-modality & degradation benchmark (2 regimes, 4 scenarios, 20 seeds, 7,209 runs)
.\.venv\Scripts\python.exe -B src/16_run_missingness_degradation_benchmark.py

# Step 17: Child-level bootstrap 95% CIs (B = 10,000), paired tests, 6-dim ablations, & subgroup analysis
.\.venv\Scripts\python.exe -B src/17_statistical_uncertainty_and_ablations.py

# Step 18: Generate all 5 publication figures (300-DPI PNG + vector PDF) and manuscript summary tables
.\.venv\Scripts\python.exe -B src/18_generate_publication_figures.py --overwrite
```

---

## 6. LaTeX Conference Paper Instructions (`papers/`)

All LaTeX manuscripts live inside the [`papers/`](papers/) directory so multiple papers can be maintained side-by-side. The first conference paper is located in [`papers/paper01_asd_feat_18m_conference/`](papers/paper01_asd_feat_18m_conference/):

- **Compiled Conference Paper PDF (`8 pages`):** [`papers/paper01_asd_feat_18m_conference/main.pdf`](papers/paper01_asd_feat_18m_conference/main.pdf)
- **LaTeX Source:** [`papers/paper01_asd_feat_18m_conference/main.tex`](papers/paper01_asd_feat_18m_conference/main.tex)
- **BibTeX References:** [`papers/paper01_asd_feat_18m_conference/references.bib`](papers/paper01_asd_feat_18m_conference/references.bib)
- **Vector PDF & PNG Figures:** [`papers/paper01_asd_feat_18m_conference/figures/`](papers/paper01_asd_feat_18m_conference/figures/) (`fig1` through `fig5`)
- **Pre-Packaged Overleaf Zip:** [`papers/paper01_asd_feat_18m_conference_overleaf.zip`](papers/paper01_asd_feat_18m_conference_overleaf.zip)

### Option A: Compile in Overleaf (Recommended, Zero Setup)
1. Open [Overleaf](https://www.overleaf.com/) and click **New Project** $\rightarrow$ **Upload Project**.
2. Upload [`papers/paper01_asd_feat_18m_conference_overleaf.zip`](papers/paper01_asd_feat_18m_conference_overleaf.zip).
3. Overleaf will automatically run `pdflatex` + `bibtex` on `main.tex` and generate the formatted two-column PDF.

*(If you regenerate figures in Step 18, sync them into the paper folder and refresh the Overleaf zip with:)*
```powershell
Copy-Item "data\results\publication_figures_18m_v1\fig*.pdf" "papers\paper01_asd_feat_18m_conference\figures\" -Force
Copy-Item "data\results\publication_figures_18m_v1\fig*.png" "papers\paper01_asd_feat_18m_conference\figures\" -Force
.\.venv\Scripts\python.exe -c "import pathlib, zipfile; base=pathlib.Path('papers/paper01_asd_feat_18m_conference'); zpath=pathlib.Path('papers/paper01_asd_feat_18m_conference_overleaf.zip'); zf=zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED); [zf.write(p, p.relative_to(base).as_posix()) for p in sorted(base.rglob('*')) if p.is_file()]; zf.close()"
```

### Option B: Compile Locally on Windows (MiKTeX / TeX Live / Tectonic)
If you install **MiKTeX** (`winget install MiKTeX.MiKTeX`) or **Tectonic** (`winget install TectonicProject.Tectonic`):

```powershell
cd papers\paper01_asd_feat_18m_conference

# Using standard pdflatex + bibtex:
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex

# Or using Tectonic (single command):
tectonic main.tex
```
This produces `papers/paper01_asd_feat_18m_conference/main.pdf`.

---

## 7. Key Reports & Documentation

- **Complete MSc Thesis Report (Steps 1–18):** [`docs/MSC_THESIS_COMPLETE_REPORT.md`](docs/MSC_THESIS_COMPLETE_REPORT.md)
- **Conference Paper Markdown Synthesis:** [`docs/CONFERENCE_PAPER_MANUSCRIPT.md`](docs/CONFERENCE_PAPER_MANUSCRIPT.md)
- **Step-by-Step Execution Ledger:** [`PROJECT_STATUS.md`](PROJECT_STATUS.md)
- **Manuscript Summary Tables & Figure Manifest:** [`data/results/publication_figures_18m_v1/manuscript_summary_tables.md`](data/results/publication_figures_18m_v1/manuscript_summary_tables.md)
