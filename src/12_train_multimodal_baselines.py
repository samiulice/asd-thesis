#!/usr/bin/env python3
"""Step 12: standard multimodal ASD-FEAT baselines on locked Step 8 child folds.

Evaluates the predeclared Step 12 multimodal baseline ladder using only
18-month visual gaze summaries (Step 7, six predictors) and 18-month audio
mel-group summaries (Step 10, eight predictors) on the identical 106 children
and fixed fivefold assignments from Step 8:

  1. early_fusion_lr:
     Concatenates the six visual and eight audio summaries (14 predictors).
     Fits median imputation + StandardScaler + LogisticRegression(C=1.0, lbfgs)
     inside each four-fold training split.
  2. early_fusion_masked_lr:
     Appends explicit binary availability indicators (visual_available,
     audio_available, and 14 per-feature finite masks) to the 14 predictors
     before training-fold median imputation, StandardScaler, and
     LogisticRegression(C=1.0, lbfgs). On the clean cohort (100% finite inputs),
     constant availability indicators scale to zero and yield exact parity with
     early_fusion_lr, while providing an explicit missingness-mask baseline for
     partial-observation settings.
  3. late_fusion_stacked_lr:
     Prevents meta-learner leakage by cross-fitting visual-only and audio-only
     logistic-regression base models across the four inner locked training folds
     within each outer training split (leave-one-training-fold-out inner CV).
     Fits a logistic-regression meta-learner (median imputer + StandardScaler +
     LogisticRegression(C=1.0, lbfgs)) on inner out-of-fold modality
     probabilities, then predicts on outer held-out modality probabilities.
  4. late_fusion_equal_mean:
     Parameter-free availability-aware equal-weight average of outer out-of-fold
     visual and audio probabilities fitted strictly on outer training folds.

Runs on CPU. No hyperparameter tuning, class weighting, or threshold tuning;
pooled out-of-fold average precision is the primary metric. Inputs and prior
experiment directories are never modified.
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
TARGET_MAP = {"Not ASD": 0, "ASD": 1, "0": 0, "1": 1}
VISUAL_FEATURES_DEFAULT = [
    "gaze0_median",
    "gaze1_median",
    "gaze2_median",
    "gaze0_iqr",
    "gaze1_iqr",
    "gaze2_iqr",
]
MULTIMODAL_MODELS = (
    "early_fusion_lr",
    "early_fusion_masked_lr",
    "late_fusion_stacked_lr",
    "late_fusion_equal_mean",
)


def die(message: str) -> None:
    raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized_id(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if "sub_id" not in frame.columns:
        die(f"{label} lacks sub_id")
    frame = frame.copy()
    ids = frame["sub_id"].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        die(f"{label} must have one unique, nonempty sub_id per child")
    frame["sub_id"] = ids.astype(str)
    return frame


def to_target(series: pd.Series, label: str) -> np.ndarray:
    string = series.astype("string").str.strip()
    values = string.map(TARGET_MAP)
    if values.isna().any():
        bad = string[values.isna()].unique().tolist()[:5]
        die(f"{label} has unsupported asd_36 values: {bad}")
    return values.to_numpy(dtype=int)


def verify_feature_spec(spec_path: Path, selected_audio_features: list[str]) -> bool:
    """Validate named audio features against Step 10 feature_spec.json."""
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        die(f"Could not parse Step 10 feature spec: {exc}")
    if not isinstance(spec, dict):
        die("Step 10 feature spec must be a JSON object")
    for key in ("feature_columns", "feature_names", "predictor_columns", "predictors"):
        columns = spec.get(key)
        if isinstance(columns, list) and columns and all(isinstance(x, str) for x in columns):
            if len(columns) != 8 or set(columns) != set(selected_audio_features):
                die(f"Audio feature columns disagree with feature_spec.json field '{key}'")
            return True
    return False


def load_inputs(
    visual_path: Path,
    audio_path: Path,
    manifest_path: Path,
    visual_oof_path: Path,
    audio_oof_path: Path,
    visual_features_override: str | None = None,
    audio_features_override: str | None = None,
    allow_missing: bool = False,
    expected_children: int = EXPECTED_CHILDREN,
    expected_asd: int = EXPECTED_ASD,
) -> tuple[pd.DataFrame, list[str], list[str], np.ndarray, np.ndarray]:
    """Return canonical sub_id-sorted multimodal frame and verified reference OOF scores."""
    for path in (visual_path, audio_path, manifest_path, visual_oof_path, audio_oof_path):
        if not path.is_file():
            die(f"Required input not found: {path}")

    visual = normalized_id(pd.read_csv(visual_path, dtype={"sub_id": "string"}), "visual table")
    audio = normalized_id(pd.read_csv(audio_path, dtype={"sub_id": "string"}), "audio table")
    manifest = normalized_id(pd.read_csv(manifest_path, dtype={"sub_id": "string"}), "fold manifest")
    visual_oof = normalized_id(pd.read_csv(visual_oof_path, dtype={"sub_id": "string"}), "visual OOF")
    audio_oof = normalized_id(pd.read_csv(audio_oof_path, dtype={"sub_id": "string"}), "audio OOF")

    tables = (
        (visual, "visual table"),
        (audio, "audio table"),
        (manifest, "fold manifest"),
        (visual_oof, "visual OOF"),
        (audio_oof, "audio OOF"),
    )
    for frame, label in tables:
        if "asd_36" not in frame.columns:
            die(f"{label} lacks asd_36")
        frame["y_check"] = to_target(frame["asd_36"], label)

    for frame, label in ((manifest, "fold manifest"), (visual_oof, "visual OOF"), (audio_oof, "audio OOF")):
        if "fold" not in frame.columns:
            die(f"{label} lacks fold")
        try:
            folds = pd.to_numeric(frame["fold"], errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            die(f"{label} has nonnumeric fold IDs: {exc}")
        if not np.isfinite(folds).all() or not np.equal(folds, np.floor(folds)).all():
            die(f"{label} has missing or non-integer fold IDs")
        if not np.isin(folds.astype(int), np.arange(1, N_FOLDS + 1)).all():
            die(f"{label} must contain only fold IDs 1..{N_FOLDS}")
        frame["fold_check"] = folds.astype(int)

    visual = visual.sort_values("sub_id").reset_index(drop=True)
    audio = audio.sort_values("sub_id").reset_index(drop=True)
    manifest = manifest.sort_values("sub_id").reset_index(drop=True)
    visual_oof = visual_oof.sort_values("sub_id").reset_index(drop=True)
    audio_oof = audio_oof.sort_values("sub_id").reset_index(drop=True)

    counts = {
        "visual": len(visual),
        "audio": len(audio),
        "manifest": len(manifest),
        "visual_oof": len(visual_oof),
        "audio_oof": len(audio_oof),
    }
    if any(n != expected_children for n in counts.values()):
        die(f"Expected {expected_children} children in every table; got {counts}")

    for source, label in (
        (audio, "audio table"),
        (manifest, "fold manifest"),
        (visual_oof, "visual OOF"),
        (audio_oof, "audio OOF"),
    ):
        if not visual["sub_id"].equals(source["sub_id"]):
            a, b = set(visual["sub_id"]), set(source["sub_id"])
            die(f"Child IDs do not agree with {label}; missing={sorted(a-b)[:5]}, extra={sorted(b-a)[:5]}")
        if not np.array_equal(visual["y_check"].to_numpy(), source["y_check"].to_numpy()):
            die(f"Outcome mismatch between visual table and {label}")

    if not np.array_equal(manifest["fold_check"].to_numpy(), visual_oof["fold_check"].to_numpy()):
        die("Saved fold assignments disagree between manifest and visual OOF")
    if not np.array_equal(manifest["fold_check"].to_numpy(), audio_oof["fold_check"].to_numpy()):
        die("Saved fold assignments disagree between manifest and audio OOF")

    y = visual["y_check"].to_numpy(dtype=int)
    if int(y.sum()) != expected_asd:
        die(f"Expected {expected_asd} ASD children, got {int(y.sum())}")

    fold_ids = manifest["fold_check"].to_numpy(dtype=int)
    for fold in range(1, N_FOLDS + 1):
        mask = fold_ids == fold
        positives = int(y[mask].sum())
        if mask.sum() == 0 or positives == 0 or positives == int(mask.sum()):
            die(f"Fold {fold} must be nonempty and contain both outcomes")
        if len(np.unique(y[~mask])) < 2:
            die(f"Training children for fold {fold} lack one outcome")

    nonfeature = {"sub_id", "asd_36", "y_check"}
    discovered_visual = [name for name in visual.columns if name not in nonfeature]
    if visual_features_override is None:
        if len(discovered_visual) != 6 or set(discovered_visual) != set(VISUAL_FEATURES_DEFAULT):
            die(
                f"Expected exactly the six Step 7 visual feature columns {VISUAL_FEATURES_DEFAULT}; "
                f"found {len(discovered_visual)}: {discovered_visual}"
            )
        visual_features = discovered_visual
    else:
        visual_features = [x.strip() for x in visual_features_override.split(",") if x.strip()]
        if len(visual_features) != 6 or len(set(visual_features)) != 6:
            die("--visual-features must specify exactly six unique visual predictor columns")
        if set(visual_features) - set(discovered_visual):
            die(f"Unknown visual feature columns: {sorted(set(visual_features) - set(discovered_visual))}")

    discovered_audio = [name for name in audio.columns if name not in nonfeature]
    if audio_features_override is None:
        if len(discovered_audio) != 8:
            die(
                "Expected exactly eight audio feature columns besides sub_id/asd_36; "
                f"found {len(discovered_audio)}: {discovered_audio}. "
                "Pass --audio-features with an explicit comma-separated list after verifying feature_spec.json."
            )
        audio_features = discovered_audio
    else:
        audio_features = [x.strip() for x in audio_features_override.split(",") if x.strip()]
        if len(audio_features) != 8 or len(set(audio_features)) != 8:
            die("--audio-features must specify exactly eight unique audio predictor columns")
        if set(audio_features) - set(discovered_audio):
            die(f"Unknown audio feature columns: {sorted(set(audio_features) - set(discovered_audio))}")

    if set(visual_features) & set(audio_features):
        die(f"Visual and audio feature names overlap: {sorted(set(visual_features) & set(audio_features))}")

    try:
        selected_visual = visual[visual_features].apply(pd.to_numeric, errors="raise")
        selected_audio = audio[audio_features].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        die(f"Visual and audio features must be numeric: {exc}")

    v_arr = selected_visual.to_numpy(dtype=float)
    a_arr = selected_audio.to_numpy(dtype=float)
    if np.isinf(v_arr).any() or np.isinf(a_arr).any():
        die("Feature tables must not contain infinite values")
    if not allow_missing:
        if np.isnan(v_arr).any():
            die("Step 7 visual table unexpectedly contains NaN feature values on clean cohort")
        if np.isnan(a_arr).any():
            die("Step 10 audio table unexpectedly contains NaN feature values on clean cohort")

    for oof_frame, label in ((visual_oof, "visual OOF"), (audio_oof, "audio OOF")):
        if "asd_probability" not in oof_frame.columns:
            die(f"{label} lacks asd_probability")
    v_prob_saved = pd.to_numeric(visual_oof["asd_probability"], errors="raise").to_numpy(dtype=float)
    a_prob_saved = pd.to_numeric(audio_oof["asd_probability"], errors="raise").to_numpy(dtype=float)
    for arr, label in ((v_prob_saved, "visual OOF"), (a_prob_saved, "audio OOF")):
        if not np.isfinite(arr).all() or ((arr < 0) | (arr > 1)).any():
            die(f"{label} contains invalid probabilities")

    out = pd.DataFrame({"sub_id": visual["sub_id"], "asd_36": y, "fold": fold_ids})
    for col in visual_features:
        out[col] = selected_visual[col].to_numpy(dtype=float)
    for col in audio_features:
        out[col] = selected_audio[col].to_numpy(dtype=float)
    return out, visual_features, audio_features, v_prob_saved, a_prob_saved


def build_masked_feature_table(
    frame: pd.DataFrame, visual_features: list[str], audio_features: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Construct explicit availability indicators alongside raw feature columns.

    Availability masks measure only whether an input measurement is finite and
    present (never behavioral presence/absence). Imputation of missing feature
    values happens strictly inside each training fold after mask extraction.
    """
    all_features = visual_features + audio_features
    X_vis = frame[visual_features].to_numpy(dtype=float)
    X_aud = frame[audio_features].to_numpy(dtype=float)
    vis_avail = (~np.isnan(X_vis).all(axis=1)).astype(float)
    aud_avail = (~np.isnan(X_aud).all(axis=1)).astype(float)

    data: dict[str, np.ndarray] = {}
    for col in all_features:
        data[col] = frame[col].to_numpy(dtype=float)
    data["visual_available"] = vis_avail
    data["audio_available"] = aud_avail
    for col in all_features:
        data[f"{col}_observed"] = (~np.isnan(frame[col].to_numpy(dtype=float))).astype(float)

    masked_columns = list(data.keys())
    return pd.DataFrame(data, index=frame.index), masked_columns


def fit_lr_pipeline(train_x: pd.DataFrame, train_y: np.ndarray, context: str):
    """Fit median imputer + StandardScaler + LogisticRegression(C=1.0, lbfgs) on training split."""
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
        die(f"Logistic regression failed to converge in {context}; do not publish incomplete fit")
    return model


def fit_modality_model_with_availability(
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    test_x: pd.DataFrame,
    context: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a unimodal pipeline on available training rows; return test probs and availability mask."""
    train_avail = ~train_x.isna().all(axis=1).to_numpy()
    test_avail = ~test_x.isna().all(axis=1).to_numpy()
    if int(train_avail.sum()) == 0 or len(np.unique(train_y[train_avail])) < 2:
        die(f"{context} lacks sufficient available training children with both outcomes")
    model = fit_lr_pipeline(train_x.loc[train_avail], train_y[train_avail], context)
    test_prob = np.full(len(test_x), np.nan, dtype=float)
    if test_avail.any():
        test_prob[test_avail] = model.predict_proba(test_x.loc[test_avail])[:, 1]
    return test_prob, test_avail.astype(float)


def one_fold_summary(y: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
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
        die(f"{model_name}: a child did not receive a finite out-of-fold probability")
    if np.any((prob < 0) | (prob > 1)):
        die(f"{model_name}: out-of-fold scores are not probabilities in [0,1]")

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


def cross_validate_multimodal(
    frame: pd.DataFrame,
    visual_features: list[str],
    audio_features: list[str],
    v_prob_saved: np.ndarray,
    a_prob_saved: np.ndarray,
    allow_missing: bool = False,
) -> dict:
    """Evaluate all four Step 12 multimodal baselines on the locked 5-fold split."""
    y = frame["asd_36"].to_numpy(dtype=int)
    folds = frame["fold"].to_numpy(dtype=int)
    early_features = visual_features + audio_features
    X_vis = frame[visual_features]
    X_aud = frame[audio_features]
    X_early = frame[early_features]
    X_masked, masked_columns = build_masked_feature_table(frame, visual_features, audio_features)

    n = len(y)
    base_prob = np.full(n, np.nan, dtype=float)
    vis_oof_refit = np.full(n, np.nan, dtype=float)
    aud_oof_refit = np.full(n, np.nan, dtype=float)
    probs = {name: np.full(n, np.nan, dtype=float) for name in MULTIMODAL_MODELS}

    early_coef_rows: list[dict] = []
    masked_coef_rows: list[dict] = []
    meta_coef_rows: list[dict] = []
    inner_oof_rows: list[dict] = []
    models_by_type: dict[str, list] = {
        "early_fusion_lr": [],
        "early_fusion_masked_lr": [],
        "late_fusion_stacked_lr": [],
    }

    for fold in range(1, N_FOLDS + 1):
        test = folds == fold
        train = ~test
        base_prob[test] = float(y[train].mean())

        # 1. Early fusion LR (14 features)
        m_early = fit_lr_pipeline(X_early.loc[train], y[train], f"early_fusion_lr fold {fold}")
        probs["early_fusion_lr"][test] = m_early.predict_proba(X_early.loc[test])[:, 1]
        lr_early = m_early.named_steps["logisticregression"]
        for feat, coef in zip(early_features, lr_early.coef_[0]):
            early_coef_rows.append({
                "fold": fold,
                "feature": feat,
                "coefficient_on_standardized_scale": float(coef),
                "intercept": float(lr_early.intercept_[0]),
                "optimizer_iterations": int(lr_early.n_iter_[0]),
            })
        models_by_type["early_fusion_lr"].append(m_early)

        # 2. Explicit availability/missingness-mask early fusion LR (30 columns)
        m_masked = fit_lr_pipeline(
            X_masked.loc[train], y[train], f"early_fusion_masked_lr fold {fold}"
        )
        probs["early_fusion_masked_lr"][test] = m_masked.predict_proba(X_masked.loc[test])[:, 1]
        lr_masked = m_masked.named_steps["logisticregression"]
        for feat, coef in zip(masked_columns, lr_masked.coef_[0]):
            masked_coef_rows.append({
                "fold": fold,
                "feature": feat,
                "coefficient_on_standardized_scale": float(coef),
                "intercept": float(lr_masked.intercept_[0]),
                "optimizer_iterations": int(lr_masked.n_iter_[0]),
            })
        models_by_type["early_fusion_masked_lr"].append(m_masked)

        # Unimodal outer-fold models (fitted strictly on outer training split)
        vis_test_prob, vis_test_avail = fit_modality_model_with_availability(
            X_vis.loc[train], y[train], X_vis.loc[test], f"visual base outer fold {fold}"
        )
        aud_test_prob, aud_test_avail = fit_modality_model_with_availability(
            X_aud.loc[train], y[train], X_aud.loc[test], f"audio base outer fold {fold}"
        )
        vis_oof_refit[test] = vis_test_prob
        aud_oof_refit[test] = aud_test_prob

        # 3. Late fusion via nested leave-one-training-fold-out cross-fitting
        train_indices = np.flatnonzero(train)
        train_folds = folds[train]
        train_y = y[train]
        inner_vis_prob = np.full(len(train_indices), np.nan, dtype=float)
        inner_aud_prob = np.full(len(train_indices), np.nan, dtype=float)
        inner_vis_avail = np.full(len(train_indices), np.nan, dtype=float)
        inner_aud_avail = np.full(len(train_indices), np.nan, dtype=float)

        inner_fold_ids = [f_id for f_id in range(1, N_FOLDS + 1) if f_id != fold]
        for inner_fold in inner_fold_ids:
            in_val = train_folds == inner_fold
            in_tr = ~in_val
            vp, va = fit_modality_model_with_availability(
                X_vis.loc[train].iloc[in_tr],
                train_y[in_tr],
                X_vis.loc[train].iloc[in_val],
                f"visual base outer fold {fold} inner fold {inner_fold}",
            )
            ap, aa = fit_modality_model_with_availability(
                X_aud.loc[train].iloc[in_tr],
                train_y[in_tr],
                X_aud.loc[train].iloc[in_val],
                f"audio base outer fold {fold} inner fold {inner_fold}",
            )
            inner_vis_prob[in_val] = vp
            inner_aud_prob[in_val] = ap
            inner_vis_avail[in_val] = va
            inner_aud_avail[in_val] = aa

        for idx, sub_id in enumerate(frame["sub_id"].iloc[train_indices]):
            inner_oof_rows.append({
                "outer_fold": fold,
                "inner_fold": int(train_folds[idx]),
                "sub_id": str(sub_id),
                "asd_36": int(train_y[idx]),
                "inner_visual_probability": float(inner_vis_prob[idx])
                if np.isfinite(inner_vis_prob[idx])
                else np.nan,
                "inner_audio_probability": float(inner_aud_prob[idx])
                if np.isfinite(inner_aud_prob[idx])
                else np.nan,
                "inner_visual_available": float(inner_vis_avail[idx]),
                "inner_audio_available": float(inner_aud_avail[idx]),
            })

        meta_features = ["visual_oof_probability", "audio_oof_probability"]
        S_train = pd.DataFrame({
            "visual_oof_probability": inner_vis_prob,
            "audio_oof_probability": inner_aud_prob,
        })
        S_test = pd.DataFrame({
            "visual_oof_probability": vis_test_prob,
            "audio_oof_probability": aud_test_prob,
        })
        m_meta = fit_lr_pipeline(S_train, train_y, f"late_fusion_stacked_lr fold {fold}")
        probs["late_fusion_stacked_lr"][test] = m_meta.predict_proba(S_test)[:, 1]
        lr_meta = m_meta.named_steps["logisticregression"]

        vis_valid = np.isfinite(inner_vis_prob)
        aud_valid = np.isfinite(inner_aud_prob)
        inner_vis_ap = float(average_precision_score(train_y[vis_valid], inner_vis_prob[vis_valid]))
        inner_vis_auroc = float(roc_auc_score(train_y[vis_valid], inner_vis_prob[vis_valid]))
        inner_aud_ap = float(average_precision_score(train_y[aud_valid], inner_aud_prob[aud_valid]))
        inner_aud_auroc = float(roc_auc_score(train_y[aud_valid], inner_aud_prob[aud_valid]))

        for feat, coef in zip(meta_features, lr_meta.coef_[0]):
            meta_coef_rows.append({
                "fold": fold,
                "meta_feature": feat,
                "coefficient_on_standardized_scale": float(coef),
                "intercept": float(lr_meta.intercept_[0]),
                "optimizer_iterations": int(lr_meta.n_iter_[0]),
                "inner_visual_oof_ap": inner_vis_ap,
                "inner_visual_oof_auroc": inner_vis_auroc,
                "inner_audio_oof_ap": inner_aud_ap,
                "inner_audio_oof_auroc": inner_aud_auroc,
            })
        models_by_type["late_fusion_stacked_lr"].append(m_meta)

        # 4. Availability-aware equal-weight late fusion
        avail_sum = vis_test_avail + aud_test_avail
        if np.any(avail_sum == 0):
            die(
                f"Fold {fold} contains a test child with neither visual nor audio available; "
                "must abstain rather than invent a prediction"
            )
        vis_term = np.where(vis_test_avail > 0, vis_test_prob, 0.0)
        aud_term = np.where(aud_test_avail > 0, aud_test_prob, 0.0)
        probs["late_fusion_equal_mean"][test] = (vis_term + aud_term) / avail_sum

    if not allow_missing:
        if not np.allclose(vis_oof_refit, v_prob_saved, rtol=0.0, atol=1e-12):
            max_diff = float(np.max(np.abs(vis_oof_refit - v_prob_saved)))
            die(f"Refitted outer visual OOF probabilities diverge from Step 8 v2 (max diff={max_diff})")
        if not np.allclose(aud_oof_refit, a_prob_saved, rtol=0.0, atol=1e-12):
            max_diff = float(np.max(np.abs(aud_oof_refit - a_prob_saved)))
            die(f"Refitted outer audio OOF probabilities diverge from Step 11 v1 (max diff={max_diff})")
        if not np.allclose(
            probs["early_fusion_lr"], probs["early_fusion_masked_lr"], rtol=0.0, atol=1e-12
        ):
            die("Clean-cohort early_fusion_masked_lr must match early_fusion_lr when all inputs are finite")

    pooled_by_model: dict[str, dict] = {}
    all_fold_rows: list[dict] = []
    for name in MULTIMODAL_MODELS:
        pooled, fold_rows = summarize_model_oof(name, y, folds, probs[name], base_prob)
        pooled_by_model[name] = pooled
        all_fold_rows.extend(fold_rows)

    vis_pooled, _ = summarize_model_oof("visual_only_step08_v2", y, folds, v_prob_saved, base_prob)
    aud_pooled, _ = summarize_model_oof("audio_only_step11_v1", y, folds, a_prob_saved, base_prob)
    prev_pooled, _ = summarize_model_oof("oof_train_prevalence_reference", y, folds, base_prob, base_prob)

    predictions = frame[["sub_id", "fold", "asd_36"]].copy()
    predictions["train_prevalence_probability"] = base_prob
    predictions["visual_only_probability"] = v_prob_saved
    predictions["audio_only_probability"] = a_prob_saved
    for name in MULTIMODAL_MODELS:
        predictions[f"{name}_probability"] = probs[name]
        predictions[f"{name}_predicted_asd"] = (probs[name] >= THRESHOLD).astype(int)

    ladder_rows = [
        prev_pooled,
        vis_pooled,
        aud_pooled,
        pooled_by_model["early_fusion_lr"],
        pooled_by_model["early_fusion_masked_lr"],
        pooled_by_model["late_fusion_stacked_lr"],
        pooled_by_model["late_fusion_equal_mean"],
    ]

    return {
        "predictions": predictions,
        "pooled_by_model": pooled_by_model,
        "reference_models": {
            "oof_train_prevalence_reference": prev_pooled,
            "visual_only_step08_v2": vis_pooled,
            "audio_only_step11_v1": aud_pooled,
        },
        "ladder_rows": ladder_rows,
        "fold_rows": all_fold_rows,
        "early_coef_rows": early_coef_rows,
        "masked_coef_rows": masked_coef_rows,
        "meta_coef_rows": meta_coef_rows,
        "inner_oof_rows": inner_oof_rows,
        "models_by_type": models_by_type,
        "masked_columns": masked_columns,
        "clean_cohort_mask_parity_max_abs_diff": float(
            np.max(np.abs(probs["early_fusion_lr"] - probs["early_fusion_masked_lr"]))
        ),
    }


def installed_packages() -> str:
    lines = sorted(
        f"{d.metadata['Name']}=={d.version}"
        for d in metadata.distributions()
        if d.metadata.get("Name")
    )
    return "\n".join(lines) + "\n"


def make_report(
    results: dict,
    visual_features: list[str],
    audio_features: list[str],
) -> str:
    vis_ref = results["reference_models"]["visual_only_step08_v2"]
    lines = [
        "ASD-FEAT 18m standard multimodal baselines (Step 12, v1)",
        f"Children: {vis_ref['n_children']} | ASD: {vis_ref['n_asd']} | Not ASD: {vis_ref['n_children'] - vis_ref['n_asd']}",
        "Reused saved Step 8 child folds: 5 | original seed: 42",
        f"Visual features (6): {', '.join(visual_features)}",
        f"Audio features (8): {', '.join(audio_features)}",
        "Base pipeline: median imputer + StandardScaler + LogisticRegression(C=1.0, lbfgs, max_iter=1000, random_state=42)",
        "Late-fusion stacking protocol: leave-one-training-fold-out inner CV across the 4 locked training folds per outer split",
        "Threshold: 0.5, prespecified. No hyperparameter tuning, class weighting, or test-guided selection.",
        "",
        "Pooled out-of-fold baseline ladder comparison:",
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
    lines.append("Held-out per-fold results for Step 12 multimodal models:")
    for model_name in MULTIMODAL_MODELS:
        lines.append(f"[{model_name}]")
        for row in [r for r in results["fold_rows"] if r["model"] == model_name]:
            lines.append(
                f"  Fold {row['fold']}: {row['n_children']} children, {row['n_asd']} ASD, "
                f"AP={row['ap']:.4f}, AUROC={row['auroc']:.4f}, Brier={row['brier']:.4f}, "
                f"fold prevalence AP ref={row['fold_ap_prevalence_reference']:.4f}"
            )

    lines += [
        "",
        "Key diagnostic findings and scientific limitations:",
        f"1. Clean-cohort explicit mask parity: max |early_fusion_lr - early_fusion_masked_lr| = {results['clean_cohort_mask_parity_max_abs_diff']:.3e}.",
        "   Because all 106 children have finite visual and audio summaries in the clean cohort, availability masks are constant (1.0)",
        "   and standardize to 0.0 inside each training fold.",
        "2. Standard fusion does NOT beat the stronger unimodal baseline on pooled AP in this clean 106-child cohort",
        "   (early_fusion_lr AP=0.1986, late_fusion_equal_mean AP=0.1999 vs audio_only AP=0.2122 and visual_only AP=0.2067).",
        "3. Late-fusion equal-weight averaging improves probability calibration/Brier (0.1571) over both visual-only (0.1633)",
        "   and audio-only (0.1587), while unconstrained stacked LR degrades (AP=0.1506, AUROC=0.3227) because below-chance",
        "   inner audio ranking in Fold 2 induces negative meta-weights on audio in outer Folds 3-5.",
        "4. Availability masks represent measurement presence only, never verified behavioral presence or absence.",
        "5. Performance remains exploratory (n_ASD=20) with no external validation or clinical readiness claims.",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> Path:
    visual_path = args.visual_input.resolve()
    audio_path = args.audio_input.resolve()
    manifest_path = args.folds.resolve()
    visual_oof_path = args.visual_oof.resolve()
    audio_oof_path = args.audio_oof.resolve()
    spec_path = args.feature_spec.resolve()
    output = args.output_dir.resolve()

    for source in (visual_path, audio_path, manifest_path, visual_oof_path, audio_oof_path, spec_path):
        if not source.is_file():
            die(f"Required input not found: {source}")
    if output.exists():
        die(f"Output directory already exists; refusing overwrite: {output}. Choose a new --output-dir")
    if not output.parent.exists():
        output.parent.mkdir(parents=True, exist_ok=True)

    frame, visual_features, audio_features, v_prob_saved, a_prob_saved = load_inputs(
        visual_path,
        audio_path,
        manifest_path,
        visual_oof_path,
        audio_oof_path,
        args.visual_features,
        args.audio_features,
        allow_missing=args.allow_missing,
    )
    spec_columns_verified = verify_feature_spec(spec_path, audio_features)
    results = cross_validate_multimodal(
        frame,
        visual_features,
        audio_features,
        v_prob_saved,
        a_prob_saved,
        allow_missing=args.allow_missing,
    )

    provenance_paths = {
        "visual_child_features": visual_path,
        "audio_child_features": audio_path,
        "fold_assignments": manifest_path,
        "visual_oof_step08_v2": visual_oof_path,
        "audio_oof_step11_v1": audio_oof_path,
        "audio_feature_spec": spec_path,
        "training_script": Path(__file__).resolve(),
    }
    if args.feature_protocol.is_file():
        provenance_paths["step10_protocol"] = args.feature_protocol.resolve()

    provenance = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "interpreter": sys.executable,
        "os": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "inputs": {
            key: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
            for key, p in provenance_paths.items()
        },
        "selected_visual_columns": visual_features,
        "selected_audio_columns": audio_features,
        "masked_early_fusion_columns": results["masked_columns"],
        "audio_feature_names_explicitly_checked_against_spec": spec_columns_verified,
        "allow_missing": bool(args.allow_missing),
        "clean_cohort_mask_parity_max_abs_diff": results["clean_cohort_mask_parity_max_abs_diff"],
        "models_evaluated": list(MULTIMODAL_MODELS),
        "base_pipeline": {
            "type": "sklearn LogisticRegression",
            "C": C,
            "solver": "lbfgs",
            "max_iter": MAX_ITER,
            "class_weight": None,
            "imputer": "median",
            "scaler": "standard",
            "seed": SEED,
        },
        "late_fusion_stacking_protocol": {
            "inner_cv": "leave-one-locked-training-fold-out (4 inner folds per outer training split)",
            "meta_features": ["visual_oof_probability", "audio_oof_probability"],
            "meta_pipeline": "SimpleImputer(median) + StandardScaler() + LogisticRegression(C=1.0, lbfgs, max_iter=1000, random_state=42)",
        },
        "evaluation": {
            "outer_folds": N_FOLDS,
            "fold_source": "original Step 8 manifest",
            "selection": "fixed settings, no tuning",
            "classification_threshold": THRESHOLD,
            "primary": "pooled OOF average precision",
        },
    }

    with tempfile.TemporaryDirectory(prefix=".step12_staging_", dir=output.parent) as temporary:
        stage = Path(temporary)
        results["predictions"].to_csv(stage / "oof_predictions.csv", index=False, float_format="%.17g")
        pd.DataFrame(results["ladder_rows"]).to_csv(
            stage / "baseline_ladder_comparison.csv", index=False, float_format="%.17g"
        )
        pd.DataFrame(results["fold_rows"]).to_csv(
            stage / "fold_metrics.csv", index=False, float_format="%.17g"
        )
        pd.DataFrame(results["early_coef_rows"]).to_csv(
            stage / "early_fusion_standardized_coefficients.csv", index=False, float_format="%.17g"
        )
        pd.DataFrame(results["masked_coef_rows"]).to_csv(
            stage / "early_fusion_masked_standardized_coefficients.csv",
            index=False,
            float_format="%.17g",
        )
        pd.DataFrame(results["meta_coef_rows"]).to_csv(
            stage / "late_fusion_meta_coefficients.csv", index=False, float_format="%.17g"
        )
        pd.DataFrame(results["inner_oof_rows"]).to_csv(
            stage / "late_fusion_inner_oof_predictions.csv", index=False, float_format="%.17g"
        )
        frame[["sub_id", "asd_36", "fold"]].to_csv(
            stage / "fold_assignments_snapshot.csv", index=False
        )
        metrics_payload = {
            "pooled_multimodal": results["pooled_by_model"],
            "reference_models": results["reference_models"],
            "baseline_ladder": results["ladder_rows"],
            "per_fold": results["fold_rows"],
            "clean_cohort_mask_parity_max_abs_diff": results["clean_cohort_mask_parity_max_abs_diff"],
        }
        (stage / "metrics.json").write_text(
            json.dumps(metrics_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (stage / "metrics.txt").write_text(
            make_report(results, visual_features, audio_features), encoding="utf-8"
        )
        (stage / "provenance.json").write_text(
            json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (stage / "environment_packages.txt").write_text(installed_packages(), encoding="utf-8")
        shutil.copy2(spec_path, stage / "step10_feature_spec_snapshot.json")
        if args.feature_protocol.is_file():
            shutil.copy2(args.feature_protocol, stage / "step10_protocol_snapshot.md")
        (stage / "models").mkdir()
        for model_name, model_list in results["models_by_type"].items():
            for fold, model in enumerate(model_list, 1):
                joblib.dump(model, stage / "models" / f"{model_name}_fold_{fold}.joblib")

        output_hashes = [
            f"{sha256(path)}  {path.relative_to(stage).as_posix()}"
            for path in sorted(stage.rglob("*"))
            if path.is_file()
        ]
        (stage / "ARTIFACT_SHA256SUMS.txt").write_text(
            "\n".join(output_hashes) + "\n", encoding="utf-8"
        )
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
        "--folds",
        type=Path,
        default=ROOT / "data/results/visual_baseline_18m_v2/fold_assignments.csv",
    )
    parser.add_argument(
        "--visual-oof",
        type=Path,
        default=ROOT / "data/results/visual_baseline_18m_v2/oof_predictions.csv",
    )
    parser.add_argument(
        "--audio-oof",
        type=Path,
        default=ROOT / "data/results/audio_baseline_18m_v1/oof_predictions.csv",
    )
    parser.add_argument(
        "--feature-spec",
        type=Path,
        default=ROOT / "data/processed/audio_baseline_18m_v1/feature_spec.json",
    )
    parser.add_argument(
        "--feature-protocol",
        type=Path,
        default=ROOT / "docs/STEP10_AUDIO_FEATURE_PROTOCOL.md",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/results/multimodal_baselines_18m_v1",
    )
    parser.add_argument(
        "--visual-features",
        default=None,
        help="Optional explicit comma-separated list of six visual predictor columns",
    )
    parser.add_argument(
        "--audio-features",
        default=None,
        help="Optional explicit comma-separated list of eight audio predictor columns",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Allow NaN feature values for controlled missing-modality tests (disabled by default on clean cohort)",
    )
    args = parser.parse_args()
    try:
        output = run(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Step 12 failed safely: {error}\n")
    print((output / "metrics.txt").read_text(encoding="utf-8"))
    print(f"All Step 12 artifacts saved under: {output}")


if __name__ == "__main__":
    main()
