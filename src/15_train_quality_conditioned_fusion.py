#!/usr/bin/env python3
"""Step 15: quality- and availability-conditioned multimodal fusion on locked Step 8 folds.

Implements and evaluates the four predeclared Step 15 models (`docs/STEP15_QUALITY_CONDITIONED_FUSION_PROTOCOL.md`)
on the identical 106 children and locked 5-fold cross-validation split:
  1. quality_weighted_late_fusion:
     Parameter-free availability- and quality-conditioned convex combination of
     held-out visual and audio probabilities using Step 13 source-documented
     visual quality (r_vis = mean of valid_frame_ratio, c_success_rate_valid,
     c_confidence_mean_valid) and Step 13 heuristic audio spread proxy
     (r_aud_heur = audio_nonzero_iqr_group_fraction_heuristic_proxy).
  2. visual_quality_only_weighted_late_fusion:
     Ablation using source-documented visual quality r_vis for visual and fixed
     weight 1.0 for audio, isolating source-documented visual quality from the
     heuristic audio spread proxy.
  3. quality_augmented_early_fusion_lr:
     Concatenates the 14 base modality features, binary modality availability
     indicators, 4 Step 13 visual quality indicators, and 2 Step 13 audio
     heuristic spread proxies (22 predictors total), fitted via median imputation
     + StandardScaler + LogisticRegression(C=1.0, lbfgs) inside each training split.
  4. behavior_proxy_augmented_fusion_lr:
     Exploratory conditional ablation combining cross-fitted unimodal OOF
     probabilities, quality-weighted late-fusion probability, and quality-weighted
     Step 14 out-of-fold encoded-behavior estimates (a_vis*r_vis*b_hat_look_face,
     a_aud*r_aud_heur*b_hat_vocal) without claiming three-state behavioral-absence
     disentanglement or ever using held-out children's expert annotations.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import warnings
from importlib import metadata

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
N_FOLDS = 5
EXPECTED_CHILDREN = 106
EXPECTED_ASD = 20
C = 1.0
MAX_ITER = 1000
SEED = 42
THRESHOLD = 0.5
MIN_WEIGHT = 0.05
TARGET_MAP = {"Not ASD": 0, "ASD": 1, "0": 0, "1": 1}

VISUAL_FEATURES = [
    "gaze0_median",
    "gaze1_median",
    "gaze2_median",
    "gaze0_iqr",
    "gaze1_iqr",
    "gaze2_iqr",
]
AUDIO_FEATURES = [
    "audio_mel_group1_median",
    "audio_mel_group2_median",
    "audio_mel_group3_median",
    "audio_mel_group4_median",
    "audio_mel_group1_iqr",
    "audio_mel_group2_iqr",
    "audio_mel_group3_iqr",
    "audio_mel_group4_iqr",
]
VISUAL_QUALITY_COLS = [
    "visual_valid_frame_ratio",
    "visual_c_success_rate_valid",
    "visual_c_confidence_mean_valid",
    "visual_c_confidence_iqr_valid",
]
AUDIO_PROXY_COLS = [
    "audio_nonzero_iqr_group_fraction_heuristic_proxy",
    "audio_mean_group_iqr_heuristic_proxy",
]
STEP15_MODELS = (
    "quality_weighted_late_fusion",
    "visual_quality_only_weighted_late_fusion",
    "quality_augmented_early_fusion_lr",
    "behavior_proxy_augmented_fusion_lr",
)


def die(message: str) -> None:
    raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def to_target(series: pd.Series, label: str) -> np.ndarray:
    string = series.astype("string").str.strip()
    values = string.map(TARGET_MAP)
    if values.isna().any():
        bad = string[values.isna()].unique().tolist()[:5]
        die(f"{label} has unsupported asd_36 values: {bad}")
    return values.to_numpy(dtype=int)


def one_fold_summary(y: np.ndarray, prob: np.ndarray, threshold: float = THRESHOLD) -> dict:
    p = (prob >= threshold).astype(int)
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(y, p, labels=[0, 1]).ravel())
    return {
        "n_children": int(len(y)),
        "n_asd": int(y.sum()),
        "ap": float(average_precision_score(y, prob)),
        "auroc": float(roc_auc_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "sensitivity_at_0.5": float(tp / (tp + fn)) if (tp + fn) else None,
        "specificity_at_0.5": float(tn / (tn + fp)) if (tn + fp) else None,
        "f1_at_0.5": float(f1_score(y, p, zero_division=0)),
        "mcc_at_0.5": float(matthews_corrcoef(y, p)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def summarize_model_oof(
    model_name: str,
    y: np.ndarray,
    folds: np.ndarray,
    prob: np.ndarray,
    base_prob: np.ndarray,
) -> tuple[dict, list[dict]]:
    if not np.isfinite(prob).all():
        die(f"{model_name}: nonfinite OOF probability encountered")
    if np.any((prob < 0.0) | (prob > 1.0)):
        die(f"{model_name}: OOF probability outside [0, 1]")

    fold_rows = []
    for fold in range(1, N_FOLDS + 1):
        test = folds == fold
        train = ~test
        row = {"model": model_name, "fold": fold}
        row.update(one_fold_summary(y[test], prob[test], THRESHOLD))
        row.update({
            "train_children": int(train.sum()),
            "train_asd": int(y[train].sum()),
            "fold_ap_prevalence_reference": float(y[test].mean()),
            "train_prevalence_probability": float(y[train].mean()),
        })
        fold_rows.append(row)

    pooled = {"model": model_name}
    pooled.update(one_fold_summary(y, prob, THRESHOLD))
    pooled.update({
        "prevalence_reference_ap": float(y.mean()),
        "oof_train_prevalence_reference_ap": float(average_precision_score(y, base_prob)),
        "oof_train_prevalence_reference_brier": float(brier_score_loss(y, base_prob)),
        "in_sample_constant_prevalence_brier_descriptive": float(y.mean() * (1 - y.mean())),
        "per_fold_ap_mean_descriptive": float(np.mean([r["ap"] for r in fold_rows])),
        "per_fold_ap_sd_descriptive": float(np.std([r["ap"] for r in fold_rows], ddof=1)),
    })
    return pooled, fold_rows


def fit_lr_pipeline(train_x: pd.DataFrame, train_y: np.ndarray, context: str):
    if train_x.isna().all().any():
        missing_cols = train_x.columns[train_x.isna().all()].tolist()
        die(f"{context} has at least one entirely missing training feature: {missing_cols}")
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            C=C, solver="lbfgs", max_iter=MAX_ITER, class_weight=None, random_state=SEED
        ),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(train_x, train_y)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        die(f"Logistic regression failed to converge in {context}")
    return model


def fit_modality_model_with_availability(
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    test_x: pd.DataFrame,
    context: str,
) -> tuple[np.ndarray, np.ndarray]:
    train_avail = ~train_x.isna().all(axis=1).to_numpy()
    test_avail = ~test_x.isna().all(axis=1).to_numpy()
    if int(train_avail.sum()) == 0 or len(np.unique(train_y[train_avail])) < 2:
        die(f"{context} lacks sufficient available training children with both outcomes")
    model = fit_lr_pipeline(train_x.loc[train_avail], train_y[train_avail], context)
    test_prob = np.full(len(test_x), np.nan, dtype=float)
    if test_avail.any():
        test_prob[test_avail] = model.predict_proba(test_x.loc[test_avail])[:, 1]
    return test_prob, test_avail.astype(float)


def compute_composite_reliability_weights(
    quality_df: pd.DataFrame,
    vis_avail: np.ndarray,
    aud_avail: np.ndarray,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute bounded r_vis (source-documented) and r_aud_heur (heuristic proxy) without test leakage."""
    vis_components = [
        "visual_valid_frame_ratio",
        "visual_c_success_rate_valid",
        "visual_c_confidence_mean_valid",
    ]
    v_mat = quality_df[vis_components].to_numpy(dtype=float).copy()
    for j in range(v_mat.shape[1]):
        col = v_mat[:, j]
        tr_finite = col[train_mask & np.isfinite(col)]
        med = float(np.median(tr_finite)) if len(tr_finite) > 0 else 1.0
        col[~np.isfinite(col)] = med
        v_mat[:, j] = np.clip(col, 0.0, 1.0)
    r_vis = np.clip(np.mean(v_mat, axis=1), MIN_WEIGHT, 1.0)
    r_vis = np.where(vis_avail > 0.0, r_vis, 0.0)

    aud_raw = quality_df["audio_nonzero_iqr_group_fraction_heuristic_proxy"].to_numpy(dtype=float).copy()
    tr_aud_finite = aud_raw[train_mask & np.isfinite(aud_raw)]
    aud_med = float(np.median(tr_aud_finite)) if len(tr_aud_finite) > 0 else 1.0
    aud_raw[~np.isfinite(aud_raw)] = aud_med
    r_aud_heur = np.clip(aud_raw, MIN_WEIGHT, 1.0)
    r_aud_heur = np.where(aud_avail > 0.0, r_aud_heur, 0.0)
    return r_vis, r_aud_heur


def load_all_inputs(
    visual_path: Path,
    audio_path: Path,
    quality_path: Path,
    folds_path: Path,
    step12_oof_path: Path,
    step14_oof_path: Path,
    step14_inner_path: Path,
    allow_missing: bool = False,
    expected_children: int = EXPECTED_CHILDREN,
    expected_asd: int = EXPECTED_ASD,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for p in (
        visual_path,
        audio_path,
        quality_path,
        folds_path,
        step12_oof_path,
        step14_oof_path,
        step14_inner_path,
    ):
        if not p.is_file():
            die(f"Required input not found: {p}")

    vis = pd.read_csv(visual_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    aud = pd.read_csv(audio_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    qual = pd.read_csv(quality_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    folds = pd.read_csv(folds_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    s12_oof = pd.read_csv(step12_oof_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    s14_oof = pd.read_csv(step14_oof_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    s14_inner = pd.read_csv(step14_inner_path, dtype={"sub_id": "string"})

    for df, label in (
        (vis, "visual features"),
        (aud, "audio features"),
        (qual, "quality indicators"),
        (folds, "fold manifest"),
        (s12_oof, "Step 12 OOF"),
        (s14_oof, "Step 14 OOF"),
    ):
        if len(df) != expected_children:
            die(f"{label} expected {expected_children} rows, got {len(df)}")
        if not vis["sub_id"].str.strip().equals(df["sub_id"].str.strip()):
            die(f"sub_id mismatch between visual features and {label}")
        y_check = to_target(df["asd_36"], label)
        if not np.array_equal(to_target(vis["asd_36"], "visual features"), y_check):
            die(f"asd_36 mismatch between visual features and {label}")

    y = to_target(vis["asd_36"], "visual features")
    if int(y.sum()) != expected_asd:
        die(f"Expected {expected_asd} ASD children, got {int(y.sum())}")

    fold_arr = pd.to_numeric(folds["fold"], errors="raise").to_numpy(dtype=int)
    for df, label in ((qual, "quality indicators"), (s12_oof, "Step 12 OOF"), (s14_oof, "Step 14 OOF")):
        if not np.array_equal(fold_arr, pd.to_numeric(df["fold"], errors="raise").to_numpy(dtype=int)):
            die(f"Fold mismatch between manifest and {label}")

    forbidden_actual_cols = {
        "actual_look_face_encoded_rate_valid_diagnostic_only",
        "actual_vocal_encoded_rate_valid_diagnostic_only",
        "look_face",
        "vocal",
    }
    # Never copy actual behavior annotation rates into the modeling frame
    frame = pd.DataFrame({
        "sub_id": vis["sub_id"].astype(str).str.strip(),
        "fold": fold_arr,
        "asd_36": y,
    })
    for col in VISUAL_FEATURES:
        frame[col] = pd.to_numeric(vis[col], errors="raise").to_numpy(dtype=float)
    for col in AUDIO_FEATURES:
        frame[col] = pd.to_numeric(aud[col], errors="raise").to_numpy(dtype=float)
    for col in VISUAL_QUALITY_COLS + AUDIO_PROXY_COLS:
        if col in forbidden_actual_cols:
            die(f"Forbidden behavior label column {col}")
        frame[col] = pd.to_numeric(qual[col], errors="raise").to_numpy(dtype=float)

    frame["oof_pred_look_face_encoded_rate"] = pd.to_numeric(
        s14_oof["oof_pred_look_face_encoded_rate"], errors="raise"
    ).to_numpy(dtype=float)
    frame["oof_pred_vocal_encoded_rate"] = pd.to_numeric(
        s14_oof["oof_pred_vocal_encoded_rate"], errors="raise"
    ).to_numpy(dtype=float)

    if not allow_missing:
        feat_vals = frame[VISUAL_FEATURES + AUDIO_FEATURES + VISUAL_QUALITY_COLS + AUDIO_PROXY_COLS].to_numpy(dtype=float)
        if not np.isfinite(feat_vals).all():
            die("Clean cohort unexpectedly contains nonfinite feature or quality values")

    return frame, s12_oof, s14_inner


def evaluate_step15_models(
    frame: pd.DataFrame,
    s12_oof: pd.DataFrame,
    s14_inner: pd.DataFrame,
    allow_missing: bool = False,
) -> dict:
    y = frame["asd_36"].to_numpy(dtype=int)
    folds = frame["fold"].to_numpy(dtype=int)
    n = len(y)

    X_vis = frame[VISUAL_FEATURES]
    X_aud = frame[AUDIO_FEATURES]
    vis_avail_global = (~X_vis.isna().all(axis=1)).to_numpy(dtype=float)
    aud_avail_global = (~X_aud.isna().all(axis=1)).to_numpy(dtype=float)
    if np.any((vis_avail_global + aud_avail_global) == 0.0):
        die("At least one child has neither visual nor audio available; must abstain safely")

    early_q_cols = (
        VISUAL_FEATURES
        + AUDIO_FEATURES
        + ["visual_available", "audio_available"]
        + VISUAL_QUALITY_COLS
        + AUDIO_PROXY_COLS
    )
    X_early_q = frame[VISUAL_FEATURES + AUDIO_FEATURES].copy()
    X_early_q["visual_available"] = vis_avail_global
    X_early_q["audio_available"] = aud_avail_global
    for col in VISUAL_QUALITY_COLS + AUDIO_PROXY_COLS:
        X_early_q[col] = frame[col].to_numpy(dtype=float)

    base_prob = np.full(n, np.nan, dtype=float)
    vis_oof_refit = np.full(n, np.nan, dtype=float)
    aud_oof_refit = np.full(n, np.nan, dtype=float)
    r_vis_oof = np.full(n, np.nan, dtype=float)
    r_aud_oof = np.full(n, np.nan, dtype=float)
    probs = {name: np.full(n, np.nan, dtype=float) for name in STEP15_MODELS}

    early_q_coef_rows: list[dict] = []
    beh_meta_coef_rows: list[dict] = []
    models_by_type: dict[str, list] = {
        "quality_augmented_early_fusion_lr": [],
        "behavior_proxy_augmented_fusion_lr": [],
    }

    for fold in range(1, N_FOLDS + 1):
        test = folds == fold
        train = ~test
        base_prob[test] = float(y[train].mean())

        vis_test_p, vis_test_a = fit_modality_model_with_availability(
            X_vis.loc[train], y[train], X_vis.loc[test], f"visual base outer fold {fold}"
        )
        aud_test_p, aud_test_a = fit_modality_model_with_availability(
            X_aud.loc[train], y[train], X_aud.loc[test], f"audio base outer fold {fold}"
        )
        vis_oof_refit[test] = vis_test_p
        aud_oof_refit[test] = aud_test_p

        r_vis_all, r_aud_all = compute_composite_reliability_weights(
            frame, vis_avail_global, aud_avail_global, train
        )
        r_vis_oof[test] = r_vis_all[test]
        r_aud_oof[test] = r_aud_all[test]

        # 1. quality_weighted_late_fusion (source-documented visual quality + heuristic audio spread proxy)
        w_vis = vis_test_a * r_vis_all[test]
        w_aud = aud_test_a * r_aud_all[test]
        w_sum = w_vis + w_aud
        if np.any(w_sum <= 0.0):
            die(f"Fold {fold} has nonpositive combined reliability weight; must abstain")
        v_term = np.where(vis_test_a > 0.0, vis_test_p, 0.0)
        a_term = np.where(aud_test_a > 0.0, aud_test_p, 0.0)
        probs["quality_weighted_late_fusion"][test] = (w_vis * v_term + w_aud * a_term) / w_sum

        # 2. visual_quality_only_weighted_late_fusion (ablation: r_vis on visual, 1.0 on audio)
        w_vis_only = vis_test_a * r_vis_all[test]
        w_aud_unit = aud_test_a * 1.0
        w_sum_vonly = w_vis_only + w_aud_unit
        probs["visual_quality_only_weighted_late_fusion"][test] = (
            w_vis_only * v_term + w_aud_unit * a_term
        ) / w_sum_vonly

        # 3. quality_augmented_early_fusion_lr (22 features)
        m_eq = fit_lr_pipeline(
            X_early_q.loc[train, early_q_cols],
            y[train],
            f"quality_augmented_early_fusion_lr fold {fold}",
        )
        probs["quality_augmented_early_fusion_lr"][test] = m_eq.predict_proba(
            X_early_q.loc[test, early_q_cols]
        )[:, 1]
        lr_eq = m_eq.named_steps["logisticregression"]
        for feat, coef in zip(early_q_cols, lr_eq.coef_[0]):
            early_q_coef_rows.append({
                "fold": fold,
                "feature": feat,
                "coefficient_on_standardized_scale": float(coef),
                "intercept": float(lr_eq.intercept_[0]),
                "optimizer_iterations": int(lr_eq.n_iter_[0]),
            })
        models_by_type["quality_augmented_early_fusion_lr"].append(m_eq)

        # 4. behavior_proxy_augmented_fusion_lr (nested inner-CV unimodal probs + Step 14 inner OOF behavior proxies)
        train_indices = np.flatnonzero(train)
        train_folds = folds[train]
        train_y = y[train]
        in_vis_p = np.full(len(train_indices), np.nan, dtype=float)
        in_aud_p = np.full(len(train_indices), np.nan, dtype=float)
        in_vis_a = np.full(len(train_indices), np.nan, dtype=float)
        in_aud_a = np.full(len(train_indices), np.nan, dtype=float)

        for inner_fold in [f_id for f_id in range(1, N_FOLDS + 1) if f_id != fold]:
            in_val = train_folds == inner_fold
            in_tr = ~in_val
            vp, va = fit_modality_model_with_availability(
                X_vis.loc[train].iloc[in_tr],
                train_y[in_tr],
                X_vis.loc[train].iloc[in_val],
                f"visual base outer {fold} inner {inner_fold}",
            )
            ap, aa = fit_modality_model_with_availability(
                X_aud.loc[train].iloc[in_tr],
                train_y[in_tr],
                X_aud.loc[train].iloc[in_val],
                f"audio base outer {fold} inner {inner_fold}",
            )
            in_vis_p[in_val] = vp
            in_aud_p[in_val] = ap
            in_vis_a[in_val] = va
            in_aud_a[in_val] = aa

        # Align Step 14 inner OOF behavior estimates for this outer fold by sub_id
        s14_fold = s14_inner[s14_inner["outer_fold"] == fold].set_index("sub_id")
        train_ids = frame["sub_id"].iloc[train_indices].tolist()
        if set(s14_fold.index) != set(train_ids):
            die(f"Step 14 inner OOF behavior predictions missing training IDs for outer fold {fold}")
        s14_aligned = s14_fold.reindex(train_ids)
        b_lf_tr = s14_aligned["inner_oof_pred_look_face_encoded_rate"].to_numpy(dtype=float)
        b_vo_tr = s14_aligned["inner_oof_pred_vocal_encoded_rate"].to_numpy(dtype=float)

        r_vis_tr = r_vis_all[train]
        r_aud_tr = r_aud_all[train]
        w_vis_tr = in_vis_a * r_vis_tr
        w_aud_tr = in_aud_a * r_aud_tr
        q_prob_tr = (
            w_vis_tr * np.where(in_vis_a > 0.0, in_vis_p, 0.0)
            + w_aud_tr * np.where(in_aud_a > 0.0, in_aud_p, 0.0)
        ) / (w_vis_tr + w_aud_tr)

        beh_meta_cols = [
            "visual_oof_probability",
            "audio_oof_probability",
            "quality_weighted_probability",
            "visual_quality_weighted_look_face_proxy",
            "audio_proxy_weighted_vocal_proxy",
        ]
        S_tr = pd.DataFrame({
            "visual_oof_probability": in_vis_p,
            "audio_oof_probability": in_aud_p,
            "quality_weighted_probability": q_prob_tr,
            "visual_quality_weighted_look_face_proxy": w_vis_tr * b_lf_tr,
            "audio_proxy_weighted_vocal_proxy": w_aud_tr * b_vo_tr,
        })
        b_lf_te = frame.loc[test, "oof_pred_look_face_encoded_rate"].to_numpy(dtype=float)
        b_vo_te = frame.loc[test, "oof_pred_vocal_encoded_rate"].to_numpy(dtype=float)
        S_te = pd.DataFrame({
            "visual_oof_probability": vis_test_p,
            "audio_oof_probability": aud_test_p,
            "quality_weighted_probability": probs["quality_weighted_late_fusion"][test],
            "visual_quality_weighted_look_face_proxy": w_vis * b_lf_te,
            "audio_proxy_weighted_vocal_proxy": w_aud * b_vo_te,
        })
        m_beh = fit_lr_pipeline(S_tr, train_y, f"behavior_proxy_augmented_fusion_lr fold {fold}")
        probs["behavior_proxy_augmented_fusion_lr"][test] = m_beh.predict_proba(S_te)[:, 1]
        lr_beh = m_beh.named_steps["logisticregression"]
        for feat, coef in zip(beh_meta_cols, lr_beh.coef_[0]):
            beh_meta_coef_rows.append({
                "fold": fold,
                "meta_feature": feat,
                "coefficient_on_standardized_scale": float(coef),
                "intercept": float(lr_beh.intercept_[0]),
                "optimizer_iterations": int(lr_beh.n_iter_[0]),
            })
        models_by_type["behavior_proxy_augmented_fusion_lr"].append(m_beh)

    if not allow_missing:
        v_saved = pd.to_numeric(s12_oof["visual_only_probability"], errors="raise").to_numpy(dtype=float)
        a_saved = pd.to_numeric(s12_oof["audio_only_probability"], errors="raise").to_numpy(dtype=float)
        if not np.allclose(vis_oof_refit, v_saved, rtol=0.0, atol=1e-12):
            die("Refitted outer visual probabilities diverge from Step 8/12")
        if not np.allclose(aud_oof_refit, a_saved, rtol=0.0, atol=1e-12):
            die("Refitted outer audio probabilities diverge from Step 11/12")

    pooled_by_model: dict[str, dict] = {}
    fold_rows: list[dict] = []
    for name in STEP15_MODELS:
        p_dict, f_list = summarize_model_oof(name, y, folds, probs[name], base_prob)
        pooled_by_model[name] = p_dict
        fold_rows.extend(f_list)

    # Reference ladder from Steps 8, 11, and 12
    ref_specs = [
        ("oof_train_prevalence_reference", base_prob),
        ("visual_only_step08_v2", pd.to_numeric(s12_oof["visual_only_probability"]).to_numpy(dtype=float)),
        ("audio_only_step11_v1", pd.to_numeric(s12_oof["audio_only_probability"]).to_numpy(dtype=float)),
        ("early_fusion_lr_step12_v1", pd.to_numeric(s12_oof["early_fusion_lr_probability"]).to_numpy(dtype=float)),
        (
            "early_fusion_masked_lr_step12_v1",
            pd.to_numeric(s12_oof["early_fusion_masked_lr_probability"]).to_numpy(dtype=float),
        ),
        (
            "late_fusion_stacked_lr_step12_v1",
            pd.to_numeric(s12_oof["late_fusion_stacked_lr_probability"]).to_numpy(dtype=float),
        ),
        (
            "late_fusion_equal_mean_step12_v1",
            pd.to_numeric(s12_oof["late_fusion_equal_mean_probability"]).to_numpy(dtype=float),
        ),
    ]
    reference_models: dict[str, dict] = {}
    ladder_rows: list[dict] = []
    for ref_name, ref_p in ref_specs:
        ref_pooled, _ = summarize_model_oof(ref_name, y, folds, ref_p, base_prob)
        reference_models[ref_name] = ref_pooled
        ladder_rows.append(ref_pooled)
    for name in STEP15_MODELS:
        ladder_rows.append(pooled_by_model[name])

    predictions = pd.DataFrame({
        "sub_id": frame["sub_id"],
        "fold": folds,
        "asd_36": y,
        "train_prevalence_probability": base_prob,
        "visual_only_probability": vis_oof_refit,
        "audio_only_probability": aud_oof_refit,
        "visual_reliability_weight_r_vis": r_vis_oof,
        "audio_heuristic_weight_r_aud_heur": r_aud_oof,
        "oof_pred_look_face_encoded_rate": frame["oof_pred_look_face_encoded_rate"].to_numpy(dtype=float),
        "oof_pred_vocal_encoded_rate": frame["oof_pred_vocal_encoded_rate"].to_numpy(dtype=float),
    })
    for name in STEP15_MODELS:
        predictions[f"{name}_probability"] = probs[name]
        predictions[f"{name}_predicted_asd"] = (probs[name] >= THRESHOLD).astype(int)

    return {
        "predictions": predictions,
        "pooled_by_model": pooled_by_model,
        "reference_models": reference_models,
        "ladder_rows": ladder_rows,
        "fold_rows": fold_rows,
        "early_q_coef_rows": early_q_coef_rows,
        "beh_meta_coef_rows": beh_meta_coef_rows,
        "models_by_type": models_by_type,
        "early_q_cols": early_q_cols,
    }


def installed_packages() -> str:
    lines = sorted(
        f"{d.metadata['Name']}=={d.version}"
        for d in metadata.distributions()
        if d.metadata.get("Name")
    )
    return "\n".join(lines) + "\n"


def make_report(results: dict) -> str:
    vis_ref = results["reference_models"]["visual_only_step08_v2"]
    lines = [
        "ASD-FEAT 18m quality- and availability-conditioned multimodal fusion (Step 15, v1)",
        f"Children: {vis_ref['n_children']} | ASD: {vis_ref['n_asd']} | Not ASD: {vis_ref['n_children'] - vis_ref['n_asd']}",
        "Reused saved Step 8 child folds: 5 | original seed: 42 | Threshold: 0.5 (prespecified)",
        "Gate H4 status (from Step 14): UNVERIFIED_ENCODED_NEGATIVE_ONLY (three_state_absence_verified=False)",
        "Visual reliability weight r_vis: mean(visual_valid_frame_ratio, visual_c_success_rate_valid, visual_c_confidence_mean_valid) [source-documented]",
        "Audio reliability proxy r_aud_heur: audio_nonzero_iqr_group_fraction_heuristic_proxy [heuristic spread proxy]",
        "",
        "Complete pooled out-of-fold comparison (Steps 8, 11, 12, and 15):",
    ]
    for row in results["ladder_rows"]:
        lines.append(
            f"- {row['model']}: AP={row['ap']:.4f} (mean fold AP={row['per_fold_ap_mean_descriptive']:.4f}, "
            f"SD={row['per_fold_ap_sd_descriptive']:.4f}), AUROC={row['auroc']:.4f}, Brier={row['brier']:.4f}, "
            f"Sens@0.5={row['sensitivity_at_0.5']:.4f}, Spec@0.5={row['specificity_at_0.5']:.4f}, "
            f"F1@0.5={row['f1_at_0.5']:.4f}, MCC@0.5={row['mcc_at_0.5']:.4f} "
            f"(TN={row['tn']}, FP={row['fp']}, FN={row['fn']}, TP={row['tp']})"
        )

    lines.append("")
    lines.append("Held-out per-fold results for Step 15 models:")
    for model_name in STEP15_MODELS:
        lines.append(f"[{model_name}]")
        for row in [r for r in results["fold_rows"] if r["model"] == model_name]:
            lines.append(
                f"  Fold {row['fold']}: {row['n_children']} children, {row['n_asd']} ASD, "
                f"AP={row['ap']:.4f}, AUROC={row['auroc']:.4f}, Brier={row['brier']:.4f}, "
                f"fold prevalence AP ref={row['fold_ap_prevalence_reference']:.4f}"
            )

    lines += [
        "",
        "Scientific interpretation and limitations:",
        "1. Source-documented visual quality weighting (visual_quality_only_weighted_late_fusion) vs combined",
        "   visual+audio heuristic weighting (quality_weighted_late_fusion) isolates the effect of OpenFace",
        "   tracking/confidence indicators from the heuristic audio spread proxy.",
        "2. No three-state behavioral-absence claims are made; behavior_proxy_augmented_fusion_lr uses only",
        "   cross-fitted OOF encoded-behavior estimates from training children's annotations.",
        "3. Because all 106 children have both modalities available on the clean cohort, the primary test of",
        "   availability- and quality-conditioned graceful degradation follows in Step 16 (controlled missingness benchmark).",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> Path:
    visual_path = args.visual_input.resolve()
    audio_path = args.audio_input.resolve()
    quality_path = args.quality_input.resolve()
    folds_path = args.folds.resolve()
    step12_oof_path = args.step12_oof.resolve()
    step14_oof_path = args.step14_oof.resolve()
    step14_inner_path = args.step14_inner_oof.resolve()
    protocol_path = args.protocol.resolve()
    output = args.output_dir.resolve()

    if output.exists():
        die(f"Output directory already exists; refusing overwrite: {output}")
    if not protocol_path.is_file():
        die(f"Required Step 15 protocol file not found: {protocol_path}")
    output.parent.mkdir(parents=True, exist_ok=True)

    frame, s12_oof, s14_inner = load_all_inputs(
        visual_path,
        audio_path,
        quality_path,
        folds_path,
        step12_oof_path,
        step14_oof_path,
        step14_inner_path,
        allow_missing=args.allow_missing,
        expected_children=EXPECTED_CHILDREN,
        expected_asd=EXPECTED_ASD,
    )
    results = evaluate_step15_models(
        frame, s12_oof, s14_inner, allow_missing=args.allow_missing
    )

    provenance_paths = {
        "visual_child_features": visual_path,
        "audio_child_features": audio_path,
        "step13_child_quality_indicators": quality_path,
        "fold_assignments": folds_path,
        "step12_multimodal_oof": step12_oof_path,
        "step14_behavior_oof": step14_oof_path,
        "step14_behavior_inner_oof": step14_inner_path,
        "step15_protocol": protocol_path,
        "training_script": Path(__file__).resolve(),
    }
    provenance = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "interpreter": sys.executable,
        "os": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "gate_h4_three_state_absence_verified": False,
        "allow_missing": bool(args.allow_missing),
        "models_evaluated": list(STEP15_MODELS),
        "quality_augmented_early_fusion_columns": results["early_q_cols"],
        "inputs": {
            k: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
            for k, p in provenance_paths.items()
        },
    }

    with tempfile.TemporaryDirectory(prefix=".step15_staging_", dir=output.parent) as tmp:
        stage = Path(tmp)
        results["predictions"].to_csv(stage / "oof_predictions.csv", index=False, float_format="%.17g")
        pd.DataFrame(results["ladder_rows"]).to_csv(
            stage / "full_ladder_comparison.csv", index=False, float_format="%.17g"
        )
        pd.DataFrame(results["fold_rows"]).to_csv(
            stage / "fold_metrics.csv", index=False, float_format="%.17g"
        )
        pd.DataFrame(results["early_q_coef_rows"]).to_csv(
            stage / "quality_augmented_early_fusion_coefficients.csv",
            index=False,
            float_format="%.17g",
        )
        pd.DataFrame(results["beh_meta_coef_rows"]).to_csv(
            stage / "behavior_proxy_fusion_meta_coefficients.csv",
            index=False,
            float_format="%.17g",
        )
        (stage / "metrics.json").write_text(
            json.dumps(
                {
                    "pooled_step15": results["pooled_by_model"],
                    "reference_models": results["reference_models"],
                    "full_ladder": results["ladder_rows"],
                    "per_fold": results["fold_rows"],
                },
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        (stage / "metrics.txt").write_text(make_report(results), encoding="utf-8")
        (stage / "provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        (stage / "environment_packages.txt").write_text(installed_packages(), encoding="utf-8")
        shutil.copy2(protocol_path, stage / "step15_protocol_snapshot.md")
        (stage / "models").mkdir()
        for m_name, m_list in results["models_by_type"].items():
            for fold, m_obj in enumerate(m_list, 1):
                joblib.dump(m_obj, stage / "models" / f"{m_name}_fold_{fold}.joblib")

        hashes = [
            f"{sha256(p)}  {p.relative_to(stage).as_posix()}"
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        ]
        (stage / "ARTIFACT_SHA256SUMS.txt").write_text("\n".join(hashes) + "\n", encoding="utf-8")
        os.replace(stage, output)

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--visual-input", type=Path, default=ROOT / "data/processed/visual_baseline_18m.csv"
    )
    parser.add_argument(
        "--audio-input",
        type=Path,
        default=ROOT / "data/processed/audio_baseline_18m_v1/child_features.csv",
    )
    parser.add_argument(
        "--quality-input",
        type=Path,
        default=ROOT / "data/processed/quality_indicators_18m_v1/child_quality_indicators.csv",
    )
    parser.add_argument(
        "--folds",
        type=Path,
        default=ROOT / "data/results/visual_baseline_18m_v2/fold_assignments.csv",
    )
    parser.add_argument(
        "--step12-oof",
        type=Path,
        default=ROOT / "data/results/multimodal_baselines_18m_v1/oof_predictions.csv",
    )
    parser.add_argument(
        "--step14-oof",
        type=Path,
        default=ROOT / "data/results/behavior_gate_18m_v1/oof_behavior_predictions.csv",
    )
    parser.add_argument(
        "--step14-inner-oof",
        type=Path,
        default=ROOT / "data/results/behavior_gate_18m_v1/inner_oof_behavior_predictions.csv",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "docs/STEP15_QUALITY_CONDITIONED_FUSION_PROTOCOL.md",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/results/quality_conditioned_fusion_18m_v1",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Allow missing modality features for controlled missingness tests",
    )
    args = parser.parse_args()
    try:
        output = run(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Step 15 failed safely: {error}\n")
    print((output / "metrics.txt").read_text(encoding="utf-8"))
    print(f"All Step 15 artifacts saved under: {output}")


if __name__ == "__main__":
    main()
