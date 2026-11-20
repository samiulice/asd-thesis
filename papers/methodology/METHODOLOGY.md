# Complete Research Methodology: Reliability- and Availability-Aware Multimodal Learning for Early ASD Risk Prediction Using ASD-FEAT

**Project Scope:** Steps 1–18 of the ASD-FEAT 18-Month $\rightarrow$ 36-Month Longitudinal Risk Prediction Benchmark  
**Unit of Analysis:** Child level ($N = 106$ eligible children: $20$ ASD, $86$ Not ASD; $270$ metadata-listed 18-month recording sessions across three interaction partners: `Examiner`, `Parent1`, `Parent2`)  
**Holdout Design:** Locked 5-fold child-level outcome-stratified cross-validation (`seed = 42`, exactly $4$ ASD cases per fold)

---

## 1. Methodological Overview and Core Design Principles

Early behavioral risk prediction from naturalistic infant and toddler recordings faces three intertwined methodological hazards:
1. **Conflation of Unmeasured Intervals with Behavioral Absence:** Frame-level tracking failures, camera occlusion, and unannotated intervals are frequently stored as `0` in binary behavior columns (`look_face`, `vocal`). Treating `0` as verified behavioral absence confuses *sensor/annotation unavailability* with *clinical behavior*.
2. **Modality Dropouts and Quality Heterogeneity:** Across multi-partner clinical visits, entire modalities may be missing or degraded by tracking instability (`valid == 0`, OpenFace `C_ success == 0`, low `C_ confidence`) or acoustic artifacts.
3. **Small-Sample Overfitting and Meta-Learner Instability:** With $N = 106$ children ($n_{\text{ASD}} = 20$), high-dimensional feature concatenation or unconstrained stacking meta-learners can suffer from severe probability miscalibration and fold-level weight sign inversion.

To address these hazards under strict scientific controls, our methodology enforces five mandatory invariants across all 18 experimental stages:
- **Invariant 1 (Conceptual & Computational Separation):** Observation availability ($a_{m,i}$), source-documented signal tracking quality ($r_{m,i}$), encoded behavioral labels ($y^{(b)}_{s,t}$), and learned out-of-fold behavior proxy estimates ($\hat{p}^{(b)}_{m,i}$) are kept strictly separate.
- **Invariant 2 (Strict 18-Month Predictor Cutoff):** Only measurements captured at the 18-month visit (`visit == 18`) are used as predictors; the 36-month diagnostic outcome (`asd_36`) is the future binary target ($y_i \in \{0, 1\}$).
- **Invariant 3 (Child-Level Grouping & Locked Folds):** Every frame, recording, and partner session belonging to child $i$ is assigned to a single fold $k(i) \in \{1, 2, 3, 4, 5\}$ defined in `data/results/visual_baseline_18m_v2/fold_assignments.csv`.
- **Invariant 4 (Leakage-Free Nested Preprocessing):** All imputation medians, feature standardization parameters, logistic regression weights, inner stacking models, auxiliary behavior estimators, and operating decision thresholds are fitted exclusively on the training children of each fold.
- **Invariant 5 (Explicit Claim Gating — Gate H4):** Three-state behavioral-absence representations ($E^{\text{presence}}, E^{\text{absence}}, E^{\text{unknown}}$) are gated on an empirical audit of whether binary label `0` is backed by an independent observation-completeness mask.

```
+-----------------------------------------------------------------------------------+
|STAGE I: COHORT & ARCHIVE INTEGRITY AUDIT (Steps 1-6, 9, 13)                       |
|  subject_labels.csv (202) x session_labels.csv (1,129) -> visit==18 & asd_36      |
|  => N = 106 Children (20 ASD, 86 Not ASD), 270 Paired Sessions                    |
|  => Visual: 270 Parquet tables (1,556,468 frames; 1,442,246 valid==1 frames)      |
|  => Audio: 19 tar.gz parts (SHA256 verified), 270 float32 (112, T) NPY arrays     |
|     (1,076,226,816 finite cells; 42 undocumented age-18 NPY files excluded)       |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|STAGE II: LABEL SEMANTICS & QUALITY SEPARATION AUDIT (Steps 5, 6, 13, 14)          |
|  * Gate H4 Audit: 114,222 valid==0 frames all coded look_face=0, vocal=0;         |
|    25,445 look_face==1 & 28,505 vocal==1 occur when C_success==0.                 |
|    => Label 0 is an ENCODED NEGATIVE (three_state_absence_verified = False).      |
|  * Visual Quality r_vis: mean(valid_frame_ratio, C_success_valid, C_conf_valid)   |
|  * Audio Spread Proxy r_aud^heur: positive_iqr_group_fraction (heuristic only)    |
|  * Temporal Alignment Discovery: T / F_valid median = 6.6693 (200 Hz / 30 fps)    |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|STAGE III: LEAKAGE-SAFE CHILD-LEVEL FEATURE EXTRACTION (Steps 7 & 10)              |
|  * Visual (6 features): gaze0, gaze1, gaze2 temporal median & IQR over valid==1   |
|    frames per session -> equal-weight average across child's sessions S_i.        |
|  * Audio (8 features): 112 mel rows -> 4 contiguous 28-row groups (0-27..84-111)  |
|    -> per-column group mean -> temporal median & IQR -> child equal-weight mean.  |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|STAGE IV: 10-MODEL LADDER ON LOCKED 5-FOLD CHILD SPLIT (Steps 8, 11, 12, 14, 15)   |
|  Inside each 4-fold training split (SimpleImputer(median) -> StandardScaler -> LR)|
|  1. Unimodal: visual_only_lr (6f), audio_only_lr (8f)                             |
|  2. Standard Multimodal: early_fusion_lr (14f), early_fusion_masked_lr (30 cols), |
|     late_fusion_stacked_lr (nested 4x3 inner CV), late_fusion_equal_mean          |
|  3. Quality/Proxy Fusion: visual_quality_only_weighted_late_fusion (w_vis=r_vis), |
|     quality_weighted_late_fusion, quality_augmented_early_lr, behavior_proxy_lr   |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|STAGE V: ROBUSTNESS BENCHMARK & STATISTICAL INFERENCE (Steps 16, 17, 18)           |
|  * Step 16: 2 Regimes x 4 Scenarios x 5 Rates (0.10..0.50) x 20 Seeds = 7,209 runs|
|  * Step 17: B = 10,000 child-level stratified/unstratified bootstrap CIs,         |
|    Wilcoxon signed-rank tests, 6-dim ablations, 5-bin ECE/MCE, subgroup profiles  |
+-----------------------------------------------------------------------------------+
```

---

## 2. Cohort Definition and Archive Verification Protocol (Steps 1–5, 9)

### 2.1 Formal Cohort Eligibility Criteria
Let $\mathcal{U}$ denote the set of $202$ unique children in `subject_labels.csv` and $\mathcal{R}$ denote the $1{,}129$ session rows in `session_labels.csv`. A child $i \in \mathcal{U}$ and their 18-month session set $\mathcal{S}_i$ are included in the modeling cohort $\mathcal{C}$ if and only if:
1. The child has at least one session $s \in \mathcal{R}$ with $\text{visit}(s) = 18$;
2. The child has a valid, non-missing 36-month diagnostic outcome $\text{asd\_36}(i) \in \{\text{ASD}, \text{Not ASD}\}$; and
3. The outcome label is consistent across subject and session metadata tables.

Applying this filter yields $|\mathcal{C}| = 106$ children ($20$ `ASD`, $86$ `Not ASD`; positive class prevalence $\pi = 20 / 106 \approx 0.188679$) and $\sum_{i \in \mathcal{C}} |\mathcal{S}_i| = 270$ metadata-listed sessions across three interaction partners $p \in \{\text{Examiner}, \text{Parent1}, \text{Parent2}\}$ (`Examiner`: $92$, `Parent1`: $103$, `Parent2`: $75$). Exactly $67$ children have $|\mathcal{S}_i| = 3$ sessions, $30$ have $|\mathcal{S}_i| = 2$, and $9$ have $|\mathcal{S}_i| = 1$.

### 2.2 Multi-Archive Matching and Checksum Verification
- **Visual Parquet Verification (Steps 3–5):** Streaming `data/raw/parquet_files.tar.gz` confirms an exact 1-to-1 match between the $270$ metadata session stems (`{sub_id}_18_{partner}`) and $270$ nonempty Apache Parquet tables containing $1{,}556{,}468$ total video frames ($1{,}442{,}246$ frames with `valid == 1`).
- **Audio Tarball Integrity and Extra-File Exclusion (Step 9):** All 19 multi-part archives (`audio_features.part01.tar.gz` .. `part19.tar.gz`, $17.07\text{ GB}$) are verified against official Zenodo SHA256 digests (`19/19` exact matches). Scanning all $1{,}883$ `.npy` members across the 19 tarballs confirms unique, nonempty little-endian `float32` arrays of shape $(112, T_s)$ ($T_s \in [4{,}601,\, 44{,}601]$, totaling $1{,}076{,}226{,}816$ finite values) for all $270$ metadata-listed sessions. An additional $42$ age-18 `.npy` archive members absent from `session_labels.csv` ($11$ extra recordings for $11$ cohort children; $31$ recordings for $11$ excluded children) are logged in `data/audits/audio_18m_step9_archives_20261116/` and strictly excluded from paired modeling to prevent silent cohort distortion.

---

## 3. Behavioral Label Semantics and Claim Gate H4 Audit (Steps 5, 6, 14)

Before modeling behavioral annotations (`look_face`, `vocal`), we audit their frame-level relationship with visual tracking validity (`valid` $\in \{0, 1\}$) and OpenFace facial landmark tracking status (`C_ success` $\in \{0, 1\}$, `C_ confidence` $\in [0, 1]$) across all $1{,}556{,}468$ frames:

1. **Untracked Frames (`valid == 0`):** Across all $114{,}222$ frames where `valid == 0` ($7.3385\%$ of all frames), both `look_face` and `vocal` are identically `0`:
   $$\sum_{s=1}^{270} \sum_{t: \text{valid}_{s,t}=0} \mathbb{I}(\text{look\_face}_{s,t} = 1) = 0, \qquad \sum_{s=1}^{270} \sum_{t: \text{valid}_{s,t}=0} \mathbb{I}(\text{vocal}_{s,t} = 1) = 0.$$
2. **OpenFace Failure Inside Valid Frames (`valid == 1` and `C_ success == 0`):** Within the $1{,}442{,}246$ `valid == 1` frames, `C_ success == 0` occurs on $269{,}129$ frames ($18.6604\%$). However, human annotators recorded positive behavioral events on thousands of these frames:
   $$\sum_{s,t: \text{valid}=1,\, \text{C\_success}=0} \mathbb{I}(\text{look\_face}_{s,t} = 1) = 25{,}445 \;\; (12.0626\% \text{ of all } 210{,}941 \text{ positive gaze frames}),$$
   $$\sum_{s,t: \text{valid}=1,\, \text{C\_success}=0} \mathbb{I}(\text{vocal}_{s,t} = 1) = 28{,}505 \;\; (19.6052\% \text{ of all } 145{,}395 \text{ positive vocal frames}).$$
3. **Absence of an Annotation-Completeness Mask:** Neither the dataset release nor the upstream repository provides an independent frame-level mask indicating whether a frame coded `0` was actively observed by a human rater or was unassessable due to occlusion or audio dropout.

**Formal Gate H4 Decision:** Binary `0` in `look_face` and `vocal` is an **encoded negative**, not a verified behavioral absence (`three_state_absence_verified = False`, status `UNVERIFIED_ENCODED_NEGATIVE_ONLY`). Consequently, the theoretical three-state decomposition ($E^{\text{presence}} = a_m r_m \hat{p}_{b,m}$, $E^{\text{absence}} = a_m r_m (1 - \hat{p}_{b,m})$, $E^{\text{unknown}} = 1 - a_m r_m$) is **not** claimed as a verified behavioral-state disentanglement; instead, our methodology focuses on **measurement availability ($a_{m,i}$) and source-documented tracking quality ($r_{\text{vis}, i}$) conditioning**, accompanied by an exploratory ablation of cross-fitted encoded-rate estimators (Step 14).

---

## 4. Child-Level Feature Extraction Methodology (Steps 7 & 10)

### 4.1 Visual Gaze Summary Representation ($d_{\text{vis}} = 6$)
For each session $s \in \mathcal{S}_i$ of child $i$, let $F_s$ denote the total number of video frames and $\mathcal{V}_s = \{t \in \{1, \dots, F_s\} : \text{valid}_{s,t} = 1 \text{ and } (g_{0,s,t}, g_{1,s,t}, g_{2,s,t}) \in \mathbb{R}^3\}$ denote the index set of valid face-tracked frames ($F_{\text{valid}, s} = |\mathcal{V}_s| > 0$ for all $270$ sessions). For each 3D gaze coordinate $c \in \{0, 1, 2\}$ (`gaze0`, `gaze1`, `gaze2`), we compute the recording-level temporal median and interquartile range ($\text{IQR} = Q_{0.75} - Q_{0.25}$):
$$\mu^{(\text{vis})}_{s, c} = \text{median}_{t \in \mathcal{V}_s}(g_{c, s, t}), \qquad \sigma^{(\text{vis})}_{s, c} = \text{IQR}_{t \in \mathcal{V}_s}(g_{c, s, t}).$$
Child $i$'s 6-dimensional visual feature vector $\mathbf{x}^{(\text{vis})}_i \in \mathbb{R}^6$ is obtained by averaging equally across the child's available 18-month sessions $\mathcal{S}_i$:
$$\mathbf{x}^{(\text{vis})}_i = \frac{1}{|\mathcal{S}_i|} \sum_{s \in \mathcal{S}_i} \big[\mu^{(\text{vis})}_{s,0},\; \mu^{(\text{vis})}_{s,1},\; \mu^{(\text{vis})}_{s,2},\; \sigma^{(\text{vis})}_{s,0},\; \sigma^{(\text{vis})}_{s,1},\; \sigma^{(\text{vis})}_{s,2}\big]^\top.$$

### 4.2 Audio Mel-Spectrogram Group Summary Representation ($d_{\text{aud}} = 8$)
For each session $s \in \mathcal{S}_i$, the stored audio array $\mathbf{A}_s \in \mathbb{R}^{112 \times T_s}$ contains $112$ mel-frequency rows across $T_s$ time columns on the release's stored scale. We partition the $112$ rows into four fixed, contiguous 28-row frequency bands:
$$\mathcal{G}_1 = \{0, \dots, 27\}, \quad \mathcal{G}_2 = \{28, \dots, 55\}, \quad \mathcal{G}_3 = \{56, \dots, 83\}, \quad \mathcal{G}_4 = \{84, \dots, 111\}.$$
At each time column $t \in \{1, \dots, T_s\}$ and for each band $g \in \{1, 2, 3, 4\}$, we first compute the band-averaged trajectory:
$$\bar{a}_{s, g, t} = \frac{1}{28} \sum_{r \in \mathcal{G}_g} A_{s, r, t},$$
and summarize the temporal trajectory across $t \in \{1, \dots, T_s\}$ by its median and IQR:
$$\mu^{(\text{aud})}_{s, g} = \text{median}_{1 \le t \le T_s}(\bar{a}_{s, g, t}), \qquad \sigma^{(\text{aud})}_{s, g} = \text{IQR}_{1 \le t \le T_s}(\bar{a}_{s, g, t}).$$
Averaging equally across the sessions $s \in \mathcal{S}_i$ yields child $i$'s 8-dimensional audio feature vector $\mathbf{x}^{(\text{aud})}_i \in \mathbb{R}^8$:
$$\mathbf{x}^{(\text{aud})}_i = \frac{1}{|\mathcal{S}_i|} \sum_{s \in \mathcal{S}_i} \big[\mu^{(\text{aud})}_{s,1}, \dots, \mu^{(\text{aud})}_{s,4},\; \sigma^{(\text{aud})}_{s,1}, \dots, \sigma^{(\text{aud})}_{s,4}\big]^\top.$$

---

## 5. Measurement Availability, Signal Quality Indicators, and Temporal Alignment (Step 13)

### 5.1 Modality Availability Masks
For each child $i$ and modality $m \in \{\text{vis}, \text{aud}\}$, let $a_{m, i} \in \{0, 1\}$ denote modality-level observation availability ($a_{\text{vis}, i} = 1$ and $a_{\text{aud}, i} = 1$ on the uncorrupted 106-child cohort, and $a_{m, i} = 0$ when modality $m$ is removed during missingness benchmarking), and let $\mathbf{m}_{m, i} \in \{0, 1\}^{d_m}$ denote the per-feature availability mask vector.

### 5.2 Source-Documented Visual Tracking Quality ($r_{\text{vis}, i}$)
From the schema-documented tracking fields of each Parquet recording $s \in \mathcal{S}_i$, we extract three bounded $[0, 1]$ indicators without reading any behavioral label or diagnostic outcome:
1. **Valid Frame Ratio:** $q^{(\text{valid})}_s = \frac{F_{\text{valid}, s}}{F_s} \in [0, 1]$ (child-level mean $0.9389$, range $[0.7613, 0.9998]$);
2. **OpenFace Success Rate on Valid Frames:** $q^{(\text{succ})}_s = \frac{1}{F_{\text{valid}, s}} \sum_{t \in \mathcal{V}_s} \text{C\_success}_{s, t} \in [0, 1]$ (child-level mean $0.8173$, range $[0.4994, 0.9773]$);
3. **OpenFace Confidence Mean on Valid Frames:** $q^{(\text{conf})}_s = \frac{1}{F_{\text{valid}, s}} \sum_{t \in \mathcal{V}_s} \text{C\_confidence}_{s, t} \in [0, 1]$ (child-level mean $0.7770$, range $[0.4967, 0.9037]$).

Averaging each indicator across $s \in \mathcal{S}_i$ yields child-level visual quality scores $\big(\bar{q}^{(\text{valid})}_i, \bar{q}^{(\text{succ})}_i, \bar{q}^{(\text{conf})}_i\big)$, which are combined into a single parameter-free visual reliability weight $r_{\text{vis}, i} \in [0.05, 1.0]$:
$$r_{\text{vis}, i} = \text{clip}\!\left(\frac{\bar{q}^{(\text{valid})}_i + \bar{q}^{(\text{succ})}_i + \bar{q}^{(\text{conf})}_i}{3},\; 0.05,\; 1.0\right).$$

### 5.3 Heuristic Audio Spread Proxy ($r^{\text{heur}}_{\text{aud}, i}$)
Because the ASD-FEAT release contains no acoustic SNR, clipping, or voice-activity quality flag (`audio_source_quality_flag_available = False`), we define a strictly labeled heuristic dispersion proxy based on the fraction of the 4 mel-frequency groups exhibiting positive temporal interquartile range ($\sigma^{(\text{aud})}_{s, g} > 0$):
$$q^{(\text{pos-iqr})}_s = \frac{1}{4} \sum_{g=1}^{4} \mathbb{I}\!\left(\sigma^{(\text{aud})}_{s, g} > 0\right), \qquad r^{\text{heur}}_{\text{aud}, i} = \text{clip}\!\left(\frac{1}{|\mathcal{S}_i|} \sum_{s \in \mathcal{S}_i} q^{(\text{pos-iqr})}_s,\; 0.05,\; 1.0\right).$$
Across the $270$ sessions, $26$ recordings ($9.63\%$, affecting $20/106$ children) have at least one zero-IQR mel group (`group4_iqr == 0` in $26$ recordings; `group3_iqr == 0` in $3$). Step 15 directly ablates $r_{\text{vis}, i}$ alone against combined $(r_{\text{vis}, i}, r^{\text{heur}}_{\text{aud}, i})$.

### 5.4 Cross-Modality Temporal Length Discovery ($T_s / F_{\text{valid}, s}$)
In Step 13, auditing the ratio of audio time columns $T_s$ to total video frames $F_s$ vs. valid face-tracked frames $F_{\text{valid}, s}$ across all $270$ sessions established that:
$$\frac{T_s}{F_s} \in [3.6105,\, 6.6778] \;\; (\text{SD} = 0.6069), \qquad \frac{T_s}{F_{\text{valid}, s}} \text{ has median } 6.6693,\; \text{mean } 6.6660,\; \text{SD } 0.0382.$$
Since $\frac{200\text{ Hz}}{30\text{ fps}} = 6.6667$ ($5\text{ ms}$ mel hop size divided by $33.33\text{ ms}$ video frame period), this proves that the released audio mel-spectrogram arrays correspond in length to the `valid == 1` face-tracked video frames.

---

## 6. Ten-Model Baseline and Quality-Conditioned Fusion Ladder (Steps 8, 11, 12, 14, 15)

All parametric classifiers share an identical training-fold preprocessing and estimation backbone (`seed = 42`):
$$\text{Pipeline:} \quad \texttt{SimpleImputer(strategy="median")} \;\longrightarrow\; \texttt{StandardScaler()} \;\longrightarrow\; \texttt{LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max\_iter=1000)}.$$
For each outer fold $k \in \{1, \dots, 5\}$, let $\mathcal{D}_{\text{train}}^{(-k)}$ ($84$–$85$ children, $16$ ASD) and $\mathcal{D}_{\text{test}}^{(k)}$ ($21$–$22$ children, $4$ ASD) denote the training and held-out child partitions.

### 6.1 Reference and Unimodal Baselines (Steps 8 & 11)
1. **OOF Training-Prevalence Reference (`oof_train_prevalence_reference`):** For every held-out child $i \in \mathcal{D}_{\text{test}}^{(k)}$, predicts the constant empirical ASD prevalence of the training split:
   $$\hat{p}_{\text{prev}, i} = \frac{1}{|\mathcal{D}_{\text{train}}^{(-k)}|} \sum_{j \in \mathcal{D}_{\text{train}}^{(-k)}} y_j \in \{0.1882, 0.1905\}.$$
2. **Visual-Only Logistic Regression (`visual_only_step08_v2`):** Fits the median-imputation, standardization, and $L_2$-regularized logistic regression pipeline on $\mathbf{x}^{(\text{vis})}_j \in \mathbb{R}^6$ for $j \in \mathcal{D}_{\text{train}}^{(-k)}$ to produce held-out probabilities $\hat{p}_{\text{vis}, i}$.
3. **Audio-Only Logistic Regression (`audio_only_step11_v1`):** Fits the identical pipeline on $\mathbf{x}^{(\text{aud})}_j \in \mathbb{R}^8$ for $j \in \mathcal{D}_{\text{train}}^{(-k)}$ to produce held-out probabilities $\hat{p}_{\text{aud}, i}$.

### 6.2 Standard Multimodal Fusion Baselines (Step 12)
4. **Early Fusion LR (`early_fusion_lr`):** Concatenates visual and audio summaries into a 14-dimensional vector $\mathbf{x}^{(\text{early})}_i = \big[\mathbf{x}^{(\text{vis})\top}_i, \mathbf{x}^{(\text{aud})\top}_i\big]^\top \in \mathbb{R}^{14}$ and fits the standard imputation + scaling + LR pipeline on $\mathcal{D}_{\text{train}}^{(-k)}$.
5. **Mask-Augmented Early Fusion LR (`early_fusion_masked_lr`):** Appends $16$ explicit binary availability mask columns $\mathbf{m}_i = \big[a_{\text{vis}, i}, a_{\text{aud}, i}, \mathbf{m}^{(\text{vis})\top}_i, \mathbf{m}^{(\text{aud})\top}_i\big]^\top \in \{0, 1\}^{16}$ (passed through `passthrough` without centering/scaling while the $14$ feature columns are median-imputed and standardized) to form a 30-column design matrix. On uncorrupted data where all masks equal $1$, the zero-variance mask columns receive zero weight, guaranteeing exact numerical parity with `early_fusion_lr` ($\max_i |\hat{p}_{\text{masked}, i} - \hat{p}_{\text{early}, i}| < 10^{-12}$). When $a_{\text{vis}, i} = a_{\text{aud}, i} = 0$, the model explicitly abstains.
6. **Nested Stacked Late Fusion LR (`late_fusion_stacked_lr`):** Within each outer training split $\mathcal{D}_{\text{train}}^{(-k)}$, performs leave-one-locked-training-fold-out inner cross-validation ($4 \times 3 = 12$ inner fits per modality) to generate leakage-free inner out-of-fold unimodal probabilities $\big(\tilde{p}^{(-k)}_{\text{vis}, j}, \tilde{p}^{(-k)}_{\text{aud}, j}\big)$ for $j \in \mathcal{D}_{\text{train}}^{(-k)}$. A 2-input meta-logistic regression classifier is fitted on these inner OOF probabilities and applied to outer test predictions $\big(\hat{p}_{\text{vis}, i}, \hat{p}_{\text{aud}, i}\big)$.
7. **Parameter-Free Equal-Weight Availability-Aware Late Fusion (`late_fusion_equal_mean`):** Combines unimodal outer-fold probabilities using availability masks without fitting unstable meta-weights:
   $$\hat{p}_{\text{eq}, i} = \begin{cases} \dfrac{a_{\text{vis}, i}\hat{p}_{\text{vis}, i} + a_{\text{aud}, i}\hat{p}_{\text{aud}, i}}{a_{\text{vis}, i} + a_{\text{aud}, i}}, & \text{if } a_{\text{vis}, i} + a_{\text{aud}, i} > 0, \\[8pt] \texttt{NaN} \;\; (\text{explicit abstention}), & \text{if } a_{\text{vis}, i} = a_{\text{aud}, i} = 0. \end{cases}$$

### 6.3 Auxiliary Cross-Fitted Encoded-Behavior Proxy Estimators (Step 14)
To test whether auxiliary behavioral supervision adds predictive value despite Gate H4 being closed, let $b_{\text{face}, i}, b_{\text{voc}, i} \in [0, 1]$ denote child $i$'s mean frame-level encoded rates of `look_face == 1` and `vocal == 1` over `valid == 1` frames. Inside each training split, we apply a clipped logit transform:
$$z^{(b)}_j = \log\!\left(\frac{\text{clip}(b_j, \varepsilon, 1-\varepsilon)}{1 - \text{clip}(b_j, \varepsilon, 1-\varepsilon)}\right), \qquad \varepsilon = 0.005,$$
fit an $L_2$-regularized `Ridge(alpha=1.0)` regressor from $\mathbf{x}^{(\text{vis})}_j \mapsto z^{(\text{face})}_j$ and $\mathbf{x}^{(\text{aud})}_j \mapsto z^{(\text{voc})}_j$, and map predictions back to $(0, 1)$ via the logistic sigmoid $\hat{b}_i = \sigma(\hat{z}_i)$. Both outer OOF and inner 4-fold OOF estimates are generated strictly without accessing held-out children's expert annotations.

### 6.4 Quality- and Availability-Conditioned Fusion Models (Step 15)
8. **Visual-Quality-Only Weighted Late Fusion (`visual_quality_only_weighted_late_fusion`):** Conditions visual probability contribution on source-documented tracking quality $w_{\text{vis}, i} = a_{\text{vis}, i} r_{\text{vis}, i}$ while keeping audio weighted purely by availability $w_{\text{aud}, i} = a_{\text{aud}, i} \cdot 1.0$:
   $$\hat{p}_{\text{vq}, i} = \begin{cases} \dfrac{a_{\text{vis}, i} r_{\text{vis}, i} \hat{p}_{\text{vis}, i} + a_{\text{aud}, i} \hat{p}_{\text{aud}, i}}{a_{\text{vis}, i} r_{\text{vis}, i} + a_{\text{aud}, i}}, & \text{if } a_{\text{vis}, i} + a_{\text{aud}, i} > 0, \\[8pt] \texttt{NaN} \;\; (\text{explicit abstention}), & \text{if } a_{\text{vis}, i} = a_{\text{aud}, i} = 0. \end{cases}$$
9. **Combined Visual + Heuristic Audio Quality-Weighted Late Fusion (`quality_weighted_late_fusion`):** Weights visual by $w_{\text{vis}, i} = a_{\text{vis}, i} r_{\text{vis}, i}$ and audio by the heuristic dispersion proxy $w_{\text{aud}, i} = a_{\text{aud}, i} r^{\text{heur}}_{\text{aud}, i}$:
   $$\hat{p}_{\text{qw}, i} = \frac{a_{\text{vis}, i} r_{\text{vis}, i} \hat{p}_{\text{vis}, i} + a_{\text{aud}, i} r^{\text{heur}}_{\text{aud}, i} \hat{p}_{\text{aud}, i}}{a_{\text{vis}, i} r_{\text{vis}, i} + a_{\text{aud}, i} r^{\text{heur}}_{\text{aud}, i}}.$$
10. **Quality-Augmented Early Fusion LR (`quality_augmented_early_fusion_lr`):** Concatenates the $14$ behavioral summaries with $8$ child-level quality/completeness indicators ($\bar{q}^{(\text{valid})}_i, \bar{q}^{(\text{succ})}_i, \bar{q}^{(\text{conf})}_i, r_{\text{vis}, i}, r^{\text{heur}}_{\text{aud}, i}$, any-zero-IQR indicator, minimum group IQR, and partner session fraction $|\mathcal{S}_i|/3$) into a 22-feature early LR model.
11. **Behavior-Proxy-Augmented Meta-Fusion LR (`behavior_proxy_augmented_fusion_lr`):** A 4-input meta-LR classifier trained on inner OOF $\big[\tilde{p}_{\text{vis}, j}, \tilde{p}_{\text{aud}, j}, \tilde{b}_{\text{face}, j}, \tilde{b}_{\text{voc}, j}\big]^\top$ and evaluated on outer OOF $\big[\hat{p}_{\text{vis}, i}, \hat{p}_{\text{aud}, i}, \hat{b}_{\text{face}, i}, \hat{b}_{\text{voc}, i}\big]^\top$.

---

## 7. Controlled Missing-Modality and Degradation Benchmark Protocol (Step 16)

To evaluate RQ3 under reproducible, identical perturbation patterns across models, Step 16 crosses:
- **2 Perturbation Regimes:**
  1. `test_only_perturbation`: Models are trained on clean training folds $\mathcal{D}_{\text{train}}^{(-k)}$ and evaluated on perturbed held-out folds $\mathcal{D}_{\text{test}}^{(k)}$.
  2. `matched_train_test_perturbation`: Independent child-level perturbations at rate $p$ are applied to both $\mathcal{D}_{\text{train}}^{(-k)}$ and $\mathcal{D}_{\text{test}}^{(k)}$ so mask-aware models can learn non-zero mask coefficients during training.
- **4 Corruption Scenarios $\times$ 5 Corruption Rates $p \in \{0.10, 0.20, 0.30, 0.40, 0.50\}$ $\times$ 20 Random Seeds ($s \in \{0, \dots, 19\}$):**
  1. `audio_missing`: For an exact stratified subset of $\lfloor p N_{\text{split}} \rfloor$ children, set $\mathbf{x}^{(\text{aud})}_i \leftarrow \texttt{NaN}$, $a_{\text{aud}, i} \leftarrow 0$, $\mathbf{m}^{(\text{aud})}_i \leftarrow \mathbf{0}$.
  2. `visual_missing`: For an exact stratified subset of $\lfloor p N_{\text{split}} \rfloor$ children, set $\mathbf{x}^{(\text{vis})}_i \leftarrow \texttt{NaN}$, $a_{\text{vis}, i} \leftarrow 0$, $\mathbf{m}^{(\text{vis})}_i \leftarrow \mathbf{0}$.
  3. `joint_independent_missing`: Independently draw visual removal and audio removal masks at rate $p$. For the $\approx p^2 N$ children where $a_{\text{vis}, i} = a_{\text{aud}, i} = 0$, availability-aware models record an explicit abstention (`status = insufficient_evidence`), and metrics (`AP`, `AUROC`, `Brier`) are evaluated on the assessable subset alongside explicit abstention coverage reporting.
  4. `modality_quality_degradation`: Select one modality (visual or audio with equal probability) for $\lfloor p N_{\text{split}} \rfloor$ children, add zero-mean Gaussian feature noise scaled to $1.5 \hat{\sigma}_{\text{train}}$ (where $\hat{\sigma}_{\text{train}}$ is computed strictly on clean training-fold children), and attenuate the corresponding reliability weight via $r_{\text{pert}, i} = \text{clip}(0.25\, r_{\text{clean}, i},\; 0.05,\; 1.0)$.

In total, Step 16 executes $9$ clean reference fits $+ 2 \times 4 \times 5 \times 20 \times 9 = 7{,}200$ perturbed model evaluations ($7{,}209$ runs total).

---

## 8. Statistical Inference, Calibration, and Subgroup Evaluation Protocol (Step 17)

1. **Child-Level Bootstrap Confidence Intervals ($B = 10{,}000$):** Because the unit of prediction is the child ($N = 106$), all resampling is performed at the child level:
   - *Outcome-Stratified Bootstrap (Primary):* Independently resamples $20$ ASD children with replacement and $86$ Not-ASD children with replacement in each of $B = 10{,}000$ replicates (`seed = 20261118`), preserving the exact cohort prevalence $\pi = 20/106$ and avoiding undefined AUROC/AP draws.
   - *Unstratified Simple Bootstrap (Secondary):* Resamples $106$ children with replacement across the whole cohort, discarding any degenerate draw with $0$ or $106$ positives.
   Percentile 95% confidence intervals $[\theta_{0.025}, \theta_{0.975}]$ are reported for `AP`, `AUROC`, and `Brier`.
2. **Paired Model Hypothesis Testing:** For 11 pre-specified model pairs $(A, B)$, we evaluate $\Delta\text{AP} = \text{AP}_A - \text{AP}_B$, $\Delta\text{AUROC}$, and $\Delta\text{Brier} = \text{Brier}_A - \text{Brier}_B$ on identical bootstrap resamples, compute two-sided bootstrap $p$-values $p_{\text{boot}} = 2 \min\big(\Pr^*(\Delta \le 0), \Pr^*(\Delta \ge 0)\big)$, and perform exact two-sided Wilcoxon signed-rank tests on paired per-child squared errors $d_i = (\hat{p}_{A, i} - y_i)^2 - (\hat{p}_{B, i} - y_i)^2$.
3. **Probability Calibration Diagnostics:** Beyond the proper scoring rule $\text{Brier} = \frac{1}{N} \sum_{i=1}^N (\hat{p}_i - y_i)^2$, we partition the $106$ pooled OOF predictions into $K = 5$ equal-frequency quantile bins $B_1, \dots, B_5$ ($21$–$22$ children per bin) and compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and logistic calibration intercept/slope ($\text{logit}(\Pr(Y=1)) = \alpha + \beta\,\text{logit}(\hat{p})$):
   $$\text{ECE} = \sum_{k=1}^{5} \frac{|B_k|}{N} \big|\bar{y}_{B_k} - \bar{p}_{B_k}\big|, \qquad \text{MCE} = \max_{1 \le k \le 5} \big|\bar{y}_{B_k} - \bar{p}_{B_k}\big|.$$
4. **Leakage-Free Nested Operating Threshold Analysis:** Because well-calibrated probabilities on an $18.87\%$-prevalence cohort lie below $0.50$, the prespecified pilot cutoff $\tau = 0.50$ is compared against two strictly training-fold-derived cutoffs: (i) the training-fold prevalence cutoff $\tau^{(1)}_k = \bar{y}_{\text{train}}^{(-k)} \approx 0.1887$, and (ii) the inner-OOF F1/Youden-maximizing threshold $\tau^{(2)}_k$ fitted on $\mathcal{D}_{\text{train}}^{(-k)}$.
