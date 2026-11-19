# Step 15 quality- and availability-conditioned multimodal fusion protocol v1

Specified November 18, 2026 after completing the Step 13 measurement quality audit and the Step 14 behavior-estimator feasibility gate.

## 1. Scientific scope and Gate H4 boundary

- **Step 13 finding:** Visual recordings provide three source-documented $[0, 1]$ tracking/OpenFace quality indicators (`visual_valid_frame_ratio`, `visual_c_success_rate_valid`, `visual_c_confidence_mean_valid`), whereas audio recordings have no source-documented acoustic quality flag (`audio_source_quality_flag_available = False`) and expose only heuristic numerical spread proxies (`audio_nonzero_iqr_group_fraction_heuristic_proxy`, `audio_mean_group_iqr_heuristic_proxy`).
- **Step 14 finding (Gate H4):** Three-state behavioral-absence disentanglement (`presence` vs `verified absence` vs `unknown`) is **UNVERIFIED** (`three_state_absence_verified = False`) because `0` is an encoded negative without an independent behavior-specific annotation-completeness mask.
- **Step 15 mandate (`EXPERIMENT_PLAN.md` Step 15, `RESEARCH_PROPOSAL.md` §5–6):**
  1. Do **not** manufacture a false "verified behavioral absence" state from label `0`.
  2. Keep source-documented visual quality ($r_{\text{vis}}$) and heuristic audio spread proxies ($r_{\text{aud}}^{\text{heur}}$) explicitly distinguished in model definitions and ablations.
  3. Evaluate whether lightweight quality-/availability-conditioned fusion improves ranking (AP, AUROC) or calibration (Brier) relative to the Step 8/11 unimodal baselines and Step 12 standard multimodal baselines on the locked 5-fold split, and test Step 14 out-of-fold encoded-behavior estimates strictly as a leakage-free exploratory ablation.

## 2. Modality availability and composite reliability/proxy weights

For each child $i$:

1. **Binary modality availability ($a_{m, i} \in \{0, 1\}$):**
   - $a_{\text{vis}, i} = 1.0$ if child $i$ has at least one finite visual predictor, else $0.0$.
   - $a_{\text{aud}, i} = 1.0$ if child $i$ has at least one finite audio predictor, else $0.0$.
   - If $a_{\text{vis}, i} + a_{\text{aud}, i} = 0$, the pipeline must abstain rather than invent an outcome prediction.
2. **Source-documented visual quality weight ($r_{\text{vis}, i} \in [0.05, 1.0]$):**
   - Equal arithmetic mean of the three bounded $[0, 1]$ source-documented Step 13 tracking/OpenFace indicators when visual is available (imputed with training-fold medians if partially missing, and clipped to $[0.05, 1.0]$):
     $$r_{\text{vis}, i} = \text{clip}\!\left(\frac{\text{visual\_valid\_frame\_ratio}_i + \text{visual\_c\_success\_rate\_valid}_i + \text{visual\_c\_confidence\_mean\_valid}_i}{3},\; 0.05,\; 1.0\right).$$
3. **Heuristic audio spread proxy weight ($r_{\text{aud}, i}^{\text{heur}} \in [0.05, 1.0]$):**
   - Bounded Step 13 nonzero-IQR group fraction proxy:
     $$r_{\text{aud}, i}^{\text{heur}} = \text{clip}\!\left(\text{audio\_nonzero\_iqr\_group\_fraction\_heuristic\_proxy}_i,\; 0.05,\; 1.0\right).$$

## 3. Step 15 model ladder and ablations (locked 5-fold split)

All models reuse the exact 106 children, locked Step 8 fivefold assignments, prespecified `0.5` classification threshold, and training-only preprocessing:

1. **`quality_weighted_late_fusion` (Visual Quality + Audio Heuristic Proxy Weighted Late Fusion):**
   - Parameter-free availability- and quality-conditioned convex combination of outer held-out unimodal probabilities $\hat{p}_{\text{vis}, i}$ and $\hat{p}_{\text{aud}, i}$:
     $$\hat{p}_i = \frac{a_{\text{vis}, i} r_{\text{vis}, i} \hat{p}_{\text{vis}, i} + a_{\text{aud}, i} r_{\text{aud}, i}^{\text{heur}} \hat{p}_{\text{aud}, i}}{a_{\text{vis}, i} r_{\text{vis}, i} + a_{\text{aud}, i} r_{\text{aud}, i}^{\text{heur}}}.$$
   - Avoids meta-learner sign-flipping while down-weighting recordings/children with lower face-tracking validity/confidence or zero-IQR mel groups.
2. **`visual_quality_only_weighted_late_fusion` (Ablation: Source-Documented Visual Quality Only):**
   - Uses $r_{\text{vis}, i}$ for visual and $r_{\text{aud}, i} = 1.0$ for audio, isolating the effect of source-documented OpenFace/tracking quality from the heuristic audio spread proxy.
3. **`quality_augmented_early_fusion_lr` (Quality-Conditioned Early Concatenation + LR):**
   - Concatenates the 14 base modality predictors, binary availability masks (`visual_available`, `audio_available`), the 4 Step 13 visual quality summaries (`visual_valid_frame_ratio`, `visual_c_success_rate_valid`, `visual_c_confidence_mean_valid`, `visual_c_confidence_iqr_valid`), and the 2 Step 13 audio heuristic spread proxies (`audio_nonzero_iqr_group_fraction_heuristic_proxy`, `audio_mean_group_iqr_heuristic_proxy`) (`22` predictors total), fitted via `SimpleImputer(strategy="median") + StandardScaler() + LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42)` inside each 4-fold training split.
4. **`behavior_proxy_augmented_fusion_lr` (Exploratory Conditional Ablation with Step 14 OOF Encoded-Behavior Estimates):**
   - Combines inner cross-fitted out-of-fold unimodal probabilities ($\hat{p}_{\text{vis}}^{\text{inner}}, \hat{p}_{\text{aud}}^{\text{inner}}$), quality-weighted probability, and quality-weighted Step 14 OOF encoded-behavior estimates ($a_{\text{vis}} r_{\text{vis}} \hat{b}_{\text{look\_face}}$, $a_{\text{aud}} r_{\text{aud}}^{\text{heur}} \hat{b}_{\text{vocal}}$) inside each outer training split (`SimpleImputer(median) + StandardScaler() + LogisticRegression(C=1.0, lbfgs)`), predicting on outer held-out estimates without ever accessing held-out children's expert behavior labels.
