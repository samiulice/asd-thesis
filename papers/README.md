# ASD-Thesis Papers Directory (`papers/`)

This directory houses self-contained LaTeX paper manuscripts derived from the `ASD-FEAT` research project, organized as numbered subdirectories so additional conference and journal papers can be added cleanly over time.

## Current Papers

1. **`papers/paper01_asd_feat_18m_conference/`**
   - **Title:** *Auditing Measurement Reliability, Encoded Behavioral Labels, and Missing-Modality Robustness in Early ASD Risk Prediction Using ASD-FEAT*
   - **Main LaTeX Source:** `papers/paper01_asd_feat_18m_conference/main.tex`
   - **BibTeX Bibliography:** `papers/paper01_asd_feat_18m_conference/references.bib`
   - **Figures (`PDF` & `PNG`):** `papers/paper01_asd_feat_18m_conference/figures/` (synced from `data/results/publication_figures_18m_v1/`)
   - **How to Compile (Overleaf or Local TeX Live / MiKTeX):**
     ```bash
     cd papers/paper01_asd_feat_18m_conference
     pdflatex main.tex
     bibtex main
     pdflatex main.tex
     pdflatex main.tex
     ```
     Or upload the contents of `papers/paper01_asd_feat_18m_conference/` directly as a `.zip` project to Overleaf (`main.tex` is pre-configured with `% !TEX program = pdflatex` and uses only standard LaTeX packages).

## Adding Future Papers

Create a new numbered folder under `papers/` (for example, `papers/paper02_<short_topic>/`) containing its own `main.tex`, `references.bib`, and `figures/` subdirectory.
