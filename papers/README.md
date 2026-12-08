# ASD-Thesis Papers Directory (`papers/`)

This directory houses self-contained LaTeX paper manuscripts derived from the `ASD-FEAT` research project, organized as numbered subdirectories so additional conference and journal papers can be added cleanly over time.

## Current Papers

The [full-length MSc thesis](msc_thesis/thesis.pdf) draws on the November 23 verification and includes an [editable LaTeX source bundle](msc_thesis/thesis_source.zip). Open `thesis.tex` as the main document after extracting the bundle.

1. **`papers/paper01_asd_feat_18m_conference/`**
   - **Title:** *Auditing Measurement Reliability, Encoded Behavioral Labels, and Missing-Modality Robustness in Early ASD Risk Prediction Using ASD-FEAT*
   - **Main LaTeX Source:** `papers/paper01_asd_feat_18m_conference/main.tex`
   - **BibTeX Bibliography:** `papers/paper01_asd_feat_18m_conference/references.bib`
   - **Verified conference draft, November 23, 2026.** [Read the paper](paper01_asd_feat_18m_conference/main.pdf), [open the Overleaf source archive](paper01_asd_feat_18m_conference_overleaf.zip), or [review verification findings for Steps 1–18](../data/audits/conference_review_20261123/README.md).
   - **Figures (`PDF` & `PNG`).** The paper uses the Step 18 publication figures with a corrected annotation in `fig3_missingness_degradation_curves`. The mean number of children with both modalities missing at 50% joint removal was 24.65. Preserve the paper copy when syncing historical plots.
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
