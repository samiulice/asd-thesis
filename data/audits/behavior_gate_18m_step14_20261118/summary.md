# Step 14: Conditional Behavior-Estimator Gate & Auxiliary OOF Estimators

Completed November 18, 2026 (`src/14_evaluate_behavior_estimator_gate.py`, protocol: `docs/STEP14_BEHAVIOR_GATE_PROTOCOL.md`).

## 1. Formal Gate Decision (`RQ4 / H4`)
- **Status:** `UNVERIFIED_ENCODED_NEGATIVE_ONLY` (`three_state_absence_verified = False`).
- **Empirical Evidence:** Across `1,556,468` total frames in the 270 sessions, all `114,222` `valid == 0` frames are coded `0` for both `look_face` and `vocal`, while `25,445` `look_face == 1` frames and `28,505` `vocal == 1` frames occur when `C_ success == 0`. Furthermore, `3/270` recordings have zero `look_face == 1` frames and `18/270` recordings (`2/106` children) have zero `vocal == 1` frames without any independent annotation-completeness log.
- **Consequence for Step 15:** Do **not** claim three-state behavioral-absence disentanglement. Restrict Step 15 claims to availability-/quality-conditioned fusion and evaluate OOF auxiliary encoded-behavior estimates strictly as an exploratory ablation.

## 2. Out-of-Fold Auxiliary Encoded-Behavior Estimators (Bounded Logit-Ridge)
- **Visual $\to$ `look_face_encoded_rate_valid`:** Pearson $r = 0.4056$, Spearman $\rho = 0.4388$, MAE $= 0.0631$, RMSE $= 0.0931$ (train-mean ref RMSE $= 0.0996$, OOF $R^2 = 0.1267$).
- **Audio $\to$ `vocal_encoded_rate_valid`:** Pearson $r = 0.0956$, Spearman $\rho = 0.1788$, MAE $= 0.0696$, RMSE $= 0.1085$ (train-mean ref RMSE $= 0.0900$, OOF $R^2 = -0.4520$).
