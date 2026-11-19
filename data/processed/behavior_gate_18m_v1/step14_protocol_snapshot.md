# Step 14 conditional behavior-estimator gate protocol v1

Specified November 18, 2026 before training auxiliary behavior estimators or Step 15 quality-/availability-conditioned fusion models.

## 1. Scientific purpose and mandatory claim boundaries

`AGENTS.md` Rules 1–3 and 7, `RESEARCH_PROPOSAL.md` (§3 RQ4, §6), and `EXPERIMENT_PLAN.md` (Step 14) require an explicit gate evaluation before any auxiliary behavior estimator (`look_face`, `vocal`) or proposed fusion model is trained:

1. **Expert label `0` is an encoded negative, not verified behavioral absence:**
   - In Step 5 (`data/audits/asd_feat_18_month_behavior_label_audit.txt`), all `114,222` frames with `valid == 0` had both `look_face == 0` and `vocal == 0`, while `25,445` `look_face == 1` frames and `28,505` `vocal == 1` frames occurred when OpenFace `C_ success == 0`.
   - Neither the dataset release nor the upstream code provides an independent behavior-specific annotation-completeness or audibility mask distinguishing *validly observed behavioral absence* from *unobserved / unannotated intervals*.
   - **Formal Gate Decision (`H4`):** Three-state behavioral-absence disentanglement (`presence` vs `verified absence` vs `unknown`) is **UNVERIFIED** (`three_state_absence_verified = False`). Consequently, **no model may claim to distinguish true behavioral absence from measurement unavailability**.
2. **Leakage-safe auxiliary encoded-behavior estimation (exploratory ablation for Step 15):**
   - While `0` cannot be treated as verified behavioral absence, `EXPERIMENT_PLAN.md` Step 14 permits evaluating whether auxiliary estimators of the **encoded positive annotation rate** (`look_face_encoded_rate_valid` from visual gaze features; `vocal_encoded_rate_valid` from audio mel-group features), trained **exclusively on training children's annotations**, provide any useful intermediate signal for Step 15 outcome prediction.
   - **Strict holdout protection (`AGENTS.md` Rule 7):**
     - Held-out test children's expert annotations (`look_face`, `vocal`) are **never** used as predictors or inputs at test time; only feature-predicted out-of-fold estimates $\hat{b}_{b, m}$ are passed to downstream models.
     - For outer training children in Step 15, downstream models receive **inner cross-fitted out-of-fold** behavior estimates ($\hat{b}_{b, m}^{\text{inner}}$) computed via leave-one-locked-training-fold-out inner CV across the four training folds.

## 2. Definitions of encoded behavior targets (training-fold supervision only)

For each of the 270 predefined 18-month Parquet recordings, compute from `valid`, `C_ success`, `look_face`, `vocal`:

- `look_face_encoded_rate_all`: fraction of all $F$ frames with `look_face == 1`.
- `look_face_encoded_rate_valid`: fraction of `valid == 1` frames with `look_face == 1`.
- `vocal_encoded_rate_all`: fraction of all $F$ frames with `vocal == 1`.
- `vocal_encoded_rate_valid`: fraction of `valid == 1` frames with `vocal == 1`.

Child-level encoded rates are the equal-weight arithmetic mean of recording-level rates across each child's metadata-listed 18-month sessions (`1`, `2`, or `3` sessions), matching Steps 7, 10, and 13. Primary auxiliary estimation targets on the tracked timeline are `look_face_encoded_rate_valid` $\in [0, 1]$ (predicted from the 6 Step 7 visual gaze features) and `vocal_encoded_rate_valid` $\in [0, 1]$ (predicted from the 8 Step 10 audio mel-group features).

## 3. Auxiliary estimator specification (bounded logit-Ridge)

Because child-level encoded behavior rates $r \in [0, 1]$ are continuous proportions (not binary child labels), each modality-specific auxiliary estimator maps a training child's rate $r_i \in [0, 1]$ to logit space via $\tilde{z}_i = \log\frac{\text{clip}(r_i, \epsilon, 1-\epsilon)}{1 - \text{clip}(r_i, \epsilon, 1-\epsilon)}$ with $\epsilon = 10^{-4}$, fits `SimpleImputer(strategy="median") + StandardScaler() + Ridge(alpha=1.0, random_state=42)` strictly on the available training children's modality features, and maps predicted logits $\hat{z}$ back to $(0, 1)$ via the logistic sigmoid $\hat{b} = \sigma(\hat{z}) = (1 + e^{-\hat{z}})^{-1}$.

- **Outer cross-validation (5 folds):** For each outer fold $k \in \{1..5\}$, fit the visual `look_face` estimator and audio `vocal` estimator on the 4 training folds and predict held-out $\hat{b}_{\text{look\_face}, i}^{\text{oof}}$ and $\hat{b}_{\text{vocal}, i}^{\text{oof}}$ on fold $k$.
- **Inner cross-fitting (4 inner folds per outer split):** Within each outer training split $\bigcup_{j \neq k} \text{Fold}_j$, cross-fit the estimators across the 4 locked training folds to produce leakage-free inner OOF estimates $\hat{b}_{\text{look\_face}, i}^{\text{inner}}$ and $\hat{b}_{\text{vocal}, i}^{\text{inner}}$ for all training children.

## 4. Evaluation metrics for auxiliary estimators

Evaluate outer OOF predictions $\hat{b}_b^{\text{oof}}$ against held-out children's actual encoded rates $r_b$ (for diagnostic assessment of the auxiliary estimator only; actual $r_b$ is never fed to Step 15 outcome models):

- Pearson correlation $r$ and Spearman rank correlation $\rho$
- Mean absolute error (MAE) and root mean squared error (RMSE)
- Out-of-fold $R^2$ relative to the training-fold mean encoded rate
