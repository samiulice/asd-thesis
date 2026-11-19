#!/usr/bin/env python3
"""Step 16: controlled missing-modality and degradation benchmark (RQ3) on locked Step 8 folds.

Evaluates unimodal, standard multimodal (Step 12), explicit missingness-mask
(Step 12), and quality-/availability-conditioned fusion (Step 15) models across:
  - 2 regimes:
      * test_only_perturbation (clean training split, perturbed held-out test fold)
      * matched_train_test_perturbation (perturbed training split and perturbed test fold)
  - 4 scenarios:
      * audio_missing (controlled audio-only removal)
      * visual_missing (controlled visual-only removal)
      * joint_independent_missing (independent audio + visual removal; explicit abstention
        when both modalities are missing)
      * modality_quality_degradation (training-scaled feature noise + quality attenuation)
  - 5 corruption rates: p in {0.10, 0.20, 0.30, 0.40, 0.50} (plus clean p=0.00 baseline)
  - 20 repeated seeds per condition (seeds 101..120 by default)

Scientific safeguards:
- Perturbation masks depend only on (regime, scenario, rate, seed, fold) and child order,
  NEVER on asd_36 outcomes or expert behavior annotations.
- Every model is evaluated on the exact same perturbed samples for each seed.
- When both modalities are unavailable for a child (a_vis=0 and a_aud=0), availability-aware
  models explicitly abstain (abstain=1, insufficient evidence) rather than inventing a
  confident prediction from imputed constants.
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
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
N_FOLDS = 5
EXPECTED_CHILDREN = 106
EXPECTED_ASD = 20
C = 1.0
MAX_ITER = 1000
MODEL_SEED = 42
MIN_WEIGHT = 0.05
NOISE_MULTIPLIER = 1.5
DEGRADED_QUALITY_ATTENUATION = 0.25
TARGET_MAP = {"Not ASD": 0, "ASD": 1, "0": 0, "1": 1}

DEFAULT_RATES = (0.10, 0.20, 0.30, 0.40, 0.50)
DEFAULT_SEEDS = tuple(range(101, 121))
REGIMES = ("test_only_perturbation", "matched_train_test_perturbation")
SCENARIOS = (
    "audio_missing",
    "visual_missing",
    "joint_independent_missing",
    "modality_quality_degradation",
)
BENCHMARK_MODELS = (
    "visual_only_lr",
    "audio_only_lr",
    "early_fusion_lr",
    "early_fusion_masked_lr",
    "late_fusion_stacked_lr",
    "late_fusion_equal_mean",
    "quality_weighted_late_fusion",
    "visual_quality_only_weighted_late_fusion",
    "quality_augmented_early_fusion_lr",
)
ABSTAINING_MULTIMODAL_MODELS = {
    "early_fusion_masked_lr",
    "late_fusion_equal_mean",
    "quality_weighted_late_fusion",
    "visual_quality_only_weighted_late_fusion",
    "quality_augmented_early_fusion_lr",
}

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


def load_clean_cohort(
    visual_path: Path,
    audio_path: Path,
    quality_path: Path,
    folds_path: Path,
    step12_oof_path: Path,
    step15_oof_path: Path,
    expected_children: int = EXPECTED_CHILDREN,
    expected_asd: int = EXPECTED_ASD,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for p in (visual_path, audio_path, quality_path, folds_path, step12_oof_path, step15_oof_path):
        if not p.is_file():
            die(f"Required input not found: {p}")

    vis = pd.read_csv(visual_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    aud = pd.read_csv(audio_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    qual = pd.read_csv(quality_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    folds = pd.read_csv(folds_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    s12 = pd.read_csv(step12_oof_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    s15 = pd.read_csv(step15_oof_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)

    for df, label in (
        (vis, "visual features"),
        (aud, "audio features"),
        (qual, "quality indicators"),
        (folds, "fold manifest"),
        (s12, "Step 12 OOF"),
        (s15, "Step 15 OOF"),
    ):
        if len(df) != expected_children:
            die(f"{label} expected {expected_children} rows, got {len(df)}")
        if not vis["sub_id"].str.strip().equals(df["sub_id"].str.strip()):
            die(f"sub_id mismatch between visual features and {label}")
        if not np.array_equal(to_target(vis["asd_36"], "visual"), to_target(df["asd_36"], label)):
            die(f"asd_36 mismatch between visual features and {label}")

    y = to_target(vis["asd_36"], "visual")
    if int(y.sum()) != expected_asd:
        die(f"Expected {expected_asd} ASD children, got {int(y.sum())}")

    fold_arr = pd.to_numeric(folds["fold"], errors="raise").to_numpy(dtype=int)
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
        frame[col] = pd.to_numeric(qual[col], errors="raise").to_numpy(dtype=float)

    all_num = frame[VISUAL_FEATURES + AUDIO_FEATURES + VISUAL_QUALITY_COLS + AUDIO_PROXY_COLS].to_numpy(dtype=float)
    if not np.isfinite(all_num).all():
        die("Clean cohort inputs must be finite before controlled perturbations")
    return frame, s12, s15


def deterministic_seed_offset(scenario: str, rate: float, seed: int, fold: int, stream_id: int) -> int:
    payload = f"{scenario}|{rate:.4f}|{seed}|{fold}|{stream_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little")


def sample_fold_perturbation_masks(
    folds: np.ndarray, scenario: str, rate: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sample outcome-independent boolean perturbation masks per fold for (visual, audio).

    Never reads or receives `asd_36`. Within each fold k, selects exactly
    m_k = round(rate * N_k) children without replacement.
    """
    if rate <= 0.0:
        z = np.zeros(len(folds), dtype=bool)
        return z.copy(), z.copy()
    if rate > 1.0:
        die(f"Invalid corruption rate {rate}")

    vis_pert = np.zeros(len(folds), dtype=bool)
    aud_pert = np.zeros(len(folds), dtype=bool)

    for fold in range(1, N_FOLDS + 1):
        idx = np.flatnonzero(folds == fold)
        n_k = len(idx)
        m_k = int(round(rate * n_k))
        if m_k <= 0:
            continue
        m_k = min(m_k, n_k - 1) if n_k > 1 else 0

        if scenario in ("visual_missing", "joint_independent_missing", "modality_quality_degradation"):
            rng_v = np.random.default_rng(deterministic_seed_offset(scenario, rate, seed, fold, 1))
            chosen_v = rng_v.choice(idx, size=m_k, replace=False)
            vis_pert[chosen_v] = True

        if scenario in ("audio_missing", "joint_independent_missing", "modality_quality_degradation"):
            rng_a = np.random.default_rng(deterministic_seed_offset(scenario, rate, seed, fold, 2))
            chosen_a = rng_a.choice(idx, size=m_k, replace=False)
            aud_pert[chosen_a] = True

    return vis_pert, aud_pert


def build_fold_perturbed_data(
    clean_frame: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    vis_pert: np.ndarray,
    aud_pert: np.ndarray,
    regime: str,
    scenario: str,
    rate: float,
    seed: int,
    fold: int,
) -> pd.DataFrame:
    """Apply the specified perturbation to test (or train+test) rows for one outer fold."""
    df = clean_frame.copy()
    active_rows = test_mask if regime == "test_only_perturbation" else (train_mask | test_mask)
    v_targets = active_rows & vis_pert
    a_targets = active_rows & aud_pert

    if scenario in ("audio_missing", "visual_missing", "joint_independent_missing"):
        if np.any(v_targets):
            df.loc[v_targets, VISUAL_FEATURES] = np.nan
            df.loc[v_targets, VISUAL_QUALITY_COLS] = np.nan
        if np.any(a_targets):
            df.loc[a_targets, AUDIO_FEATURES] = np.nan
            df.loc[a_targets, AUDIO_PROXY_COLS] = np.nan
    elif scenario == "modality_quality_degradation":
        # Compute feature standard deviations strictly on clean training children of this fold
        vis_train_std = clean_frame.loc[train_mask, VISUAL_FEATURES].std(ddof=1).to_numpy(dtype=float)
        aud_train_std = clean_frame.loc[train_mask, AUDIO_FEATURES].std(ddof=1).to_numpy(dtype=float)

        rng_noise = np.random.default_rng(
            deterministic_seed_offset(f"{regime}_{scenario}_noise", rate, seed, fold, 3)
        )
        if np.any(v_targets):
            n_v = int(v_targets.sum())
            v_noise = rng_noise.normal(0.0, NOISE_MULTIPLIER * vis_train_std, size=(n_v, len(VISUAL_FEATURES)))
            df.loc[v_targets, VISUAL_FEATURES] = (
                df.loc[v_targets, VISUAL_FEATURES].to_numpy(dtype=float) + v_noise
            )
            for q_col in ("visual_valid_frame_ratio", "visual_c_success_rate_valid", "visual_c_confidence_mean_valid"):
                df.loc[v_targets, q_col] = np.clip(
                    df.loc[v_targets, q_col].to_numpy(dtype=float) * DEGRADED_QUALITY_ATTENUATION,
                    MIN_WEIGHT,
                    1.0,
                )
        if np.any(a_targets):
            n_a = int(a_targets.sum())
            a_noise = rng_noise.normal(0.0, NOISE_MULTIPLIER * aud_train_std, size=(n_a, len(AUDIO_FEATURES)))
            df.loc[a_targets, AUDIO_FEATURES] = (
                df.loc[a_targets, AUDIO_FEATURES].to_numpy(dtype=float) + a_noise
            )
            df.loc[a_targets, "audio_nonzero_iqr_group_fraction_heuristic_proxy"] = np.clip(
                df.loc[a_targets, "audio_nonzero_iqr_group_fraction_heuristic_proxy"].to_numpy(dtype=float)
                * DEGRADED_QUALITY_ATTENUATION,
                MIN_WEIGHT,
                1.0,
            )
    else:
        die(f"Unknown scenario: {scenario}")

    return df


def fit_lr_pipeline(train_x: pd.DataFrame | np.ndarray, train_y: np.ndarray):
    arr = train_x.to_numpy(dtype=float) if isinstance(train_x, pd.DataFrame) else np.asarray(train_x, dtype=float)
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(
            C=C, solver="lbfgs", max_iter=MAX_ITER, class_weight=None, random_state=MODEL_SEED
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(arr, train_y)
    return model


def predict_lr_pipeline(model, eval_x: pd.DataFrame | np.ndarray) -> np.ndarray:
    arr = eval_x.to_numpy(dtype=float) if isinstance(eval_x, pd.DataFrame) else np.asarray(eval_x, dtype=float)
    return model.predict_proba(arr)[:, 1]


def build_masked_early_features(df: pd.DataFrame) -> pd.DataFrame:
    all_feats = VISUAL_FEATURES + AUDIO_FEATURES
    X_vis = df[VISUAL_FEATURES].to_numpy(dtype=float)
    X_aud = df[AUDIO_FEATURES].to_numpy(dtype=float)
    out = df[all_feats].copy()
    out["visual_available"] = (~np.isnan(X_vis).all(axis=1)).astype(float)
    out["audio_available"] = (~np.isnan(X_aud).all(axis=1)).astype(float)
    for col in all_feats:
        out[f"{col}_observed"] = (~np.isnan(df[col].to_numpy(dtype=float))).astype(float)
    return out


def build_quality_augmented_early_features(df: pd.DataFrame) -> pd.DataFrame:
    all_feats = VISUAL_FEATURES + AUDIO_FEATURES
    X_vis = df[VISUAL_FEATURES].to_numpy(dtype=float)
    X_aud = df[AUDIO_FEATURES].to_numpy(dtype=float)
    out = df[all_feats].copy()
    out["visual_available"] = (~np.isnan(X_vis).all(axis=1)).astype(float)
    out["audio_available"] = (~np.isnan(X_aud).all(axis=1)).astype(float)
    for col in VISUAL_QUALITY_COLS + AUDIO_PROXY_COLS:
        out[col] = df[col].to_numpy(dtype=float)
    return out


def compute_reliability_weights(
    df: pd.DataFrame, vis_avail: np.ndarray, aud_avail: np.ndarray, train_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    vis_q_cols = [
        "visual_valid_frame_ratio",
        "visual_c_success_rate_valid",
        "visual_c_confidence_mean_valid",
    ]
    v_mat = df[vis_q_cols].to_numpy(dtype=float).copy()
    for j in range(v_mat.shape[1]):
        col = v_mat[:, j]
        tr_fin = col[train_mask & np.isfinite(col)]
        med = float(np.median(tr_fin)) if len(tr_fin) > 0 else 1.0
        col[~np.isfinite(col)] = med
        v_mat[:, j] = np.clip(col, 0.0, 1.0)
    r_vis = np.where(vis_avail > 0.0, np.clip(np.mean(v_mat, axis=1), MIN_WEIGHT, 1.0), 0.0)

    aud_col = df["audio_nonzero_iqr_group_fraction_heuristic_proxy"].to_numpy(dtype=float).copy()
    tr_afin = aud_col[train_mask & np.isfinite(aud_col)]
    amed = float(np.median(tr_afin)) if len(tr_afin) > 0 else 1.0
    aud_col[~np.isfinite(aud_col)] = amed
    r_aud = np.where(aud_avail > 0.0, np.clip(aud_col, MIN_WEIGHT, 1.0), 0.0)
    return r_vis, r_aud


def fit_unimodal_on_available(
    train_x: pd.DataFrame | np.ndarray,
    train_y: np.ndarray,
    eval_x: pd.DataFrame | np.ndarray,
    fallback_prob: float,
    prefitted_model=None,
) -> tuple[np.ndarray, np.ndarray, object | None]:
    """Fit unimodal LR on available training rows; return (prob_with_fallback, availability_mask, model)."""
    tr_arr = train_x.to_numpy(dtype=float) if isinstance(train_x, pd.DataFrame) else np.asarray(train_x, dtype=float)
    ev_arr = eval_x.to_numpy(dtype=float) if isinstance(eval_x, pd.DataFrame) else np.asarray(eval_x, dtype=float)
    tr_avail = ~np.isnan(tr_arr).all(axis=1)
    ev_avail = ~np.isnan(ev_arr).all(axis=1)
    model = prefitted_model
    if model is None and int(tr_avail.sum()) >= 2 and len(np.unique(train_y[tr_avail])) >= 2:
        model = fit_lr_pipeline(tr_arr[tr_avail], train_y[tr_avail])
    probs = np.full(len(ev_arr), fallback_prob, dtype=float)
    if model is not None and ev_avail.any():
        probs[ev_avail] = predict_lr_pipeline(model, ev_arr[ev_avail])
    return probs, ev_avail.astype(float), model


def build_clean_fold_cache(clean_frame: pd.DataFrame) -> dict[int, dict]:
    """Pre-fit the 5 outer fold models on clean training data once for test_only_perturbation."""
    y = clean_frame["asd_36"].to_numpy(dtype=int)
    folds = clean_frame["fold"].to_numpy(dtype=int)
    X_vis_all = clean_frame[VISUAL_FEATURES].to_numpy(dtype=float)
    X_aud_all = clean_frame[AUDIO_FEATURES].to_numpy(dtype=float)
    X_early_all = clean_frame[VISUAL_FEATURES + AUDIO_FEATURES].to_numpy(dtype=float)
    X_masked_all = build_masked_early_features(clean_frame).to_numpy(dtype=float)
    X_early_q_all = build_quality_augmented_early_features(clean_frame).to_numpy(dtype=float)

    cache: dict[int, dict] = {}
    for fold in range(1, N_FOLDS + 1):
        test = folds == fold
        train = ~test
        train_prev = float(y[train].mean())
        _, _, m_vis = fit_unimodal_on_available(
            X_vis_all[train], y[train], X_vis_all[test], train_prev
        )
        _, _, m_aud = fit_unimodal_on_available(
            X_aud_all[train], y[train], X_aud_all[test], train_prev
        )
        m_early = fit_lr_pipeline(X_early_all[train], y[train])
        m_masked = fit_lr_pipeline(X_masked_all[train], y[train])
        m_eq = fit_lr_pipeline(X_early_q_all[train], y[train])

        train_folds = folds[train]
        train_y = y[train]
        in_vp = np.full(int(train.sum()), train_prev, dtype=float)
        in_ap = np.full(int(train.sum()), train_prev, dtype=float)
        for inner_fold in [f_id for f_id in range(1, N_FOLDS + 1) if f_id != fold]:
            in_val = train_folds == inner_fold
            in_tr = ~in_val
            vp_in, _, _ = fit_unimodal_on_available(
                X_vis_all[train][in_tr],
                train_y[in_tr],
                X_vis_all[train][in_val],
                float(train_y[in_tr].mean()),
            )
            ap_in, _, _ = fit_unimodal_on_available(
                X_aud_all[train][in_tr],
                train_y[in_tr],
                X_aud_all[train][in_val],
                float(train_y[in_tr].mean()),
            )
            in_vp[in_val] = vp_in
            in_ap[in_val] = ap_in
        m_stack = fit_lr_pipeline(np.column_stack([in_vp, in_ap]), train_y)
        cache[fold] = {
            "m_vis": m_vis,
            "m_aud": m_aud,
            "m_early": m_early,
            "m_masked": m_masked,
            "m_eq": m_eq,
            "m_stack": m_stack,
        }
    return cache


def evaluate_single_condition(
    clean_frame: pd.DataFrame,
    regime: str,
    scenario: str,
    rate: float,
    seed: int,
    clean_fold_cache: dict[int, dict] | None = None,
) -> tuple[list[dict], dict]:
    """Run all 9 models on the 5 locked folds for one (regime, scenario, rate, seed)."""
    y = clean_frame["asd_36"].to_numpy(dtype=int)
    folds = clean_frame["fold"].to_numpy(dtype=int)
    n = len(y)

    vis_pert, aud_pert = sample_fold_perturbation_masks(folds, scenario, rate, seed)

    probs = {name: np.full(n, np.nan, dtype=float) for name in BENCHMARK_MODELS}
    abstain_flags = {name: np.zeros(n, dtype=bool) for name in BENCHMARK_MODELS}
    base_prob = np.full(n, np.nan, dtype=float)
    vis_avail_test_all = np.ones(n, dtype=float)
    aud_avail_test_all = np.ones(n, dtype=float)

    use_clean_train = (rate <= 0.0 or regime == "test_only_perturbation") and (
        clean_fold_cache is not None
    )

    for fold in range(1, N_FOLDS + 1):
        test = folds == fold
        train = ~test
        train_prev = float(y[train].mean())
        base_prob[test] = train_prev

        df_fold = (
            clean_frame
            if rate <= 0.0
            else build_fold_perturbed_data(
                clean_frame, train, test, vis_pert, aud_pert, regime, scenario, rate, seed, fold
            )
        )

        X_vis = df_fold[VISUAL_FEATURES].to_numpy(dtype=float)
        X_aud = df_fold[AUDIO_FEATURES].to_numpy(dtype=float)
        X_early = df_fold[VISUAL_FEATURES + AUDIO_FEATURES].to_numpy(dtype=float)
        X_masked = build_masked_early_features(df_fold).to_numpy(dtype=float)
        X_early_q = build_quality_augmented_early_features(df_fold).to_numpy(dtype=float)

        vis_avail_all = (~np.isnan(X_vis).all(axis=1)).astype(float)
        aud_avail_all = (~np.isnan(X_aud).all(axis=1)).astype(float)
        vis_avail_test = vis_avail_all[test]
        aud_avail_test = aud_avail_all[test]
        both_missing_test = (vis_avail_test + aud_avail_test) == 0.0

        vis_avail_test_all[test] = vis_avail_test
        aud_avail_test_all[test] = aud_avail_test

        cached = clean_fold_cache[fold] if use_clean_train else None

        # 1 & 2. Unimodal models
        v_test_p, _, _ = fit_unimodal_on_available(
            X_vis[train],
            y[train],
            X_vis[test],
            train_prev,
            prefitted_model=cached["m_vis"] if cached else None,
        )
        a_test_p, _, _ = fit_unimodal_on_available(
            X_aud[train],
            y[train],
            X_aud[test],
            train_prev,
            prefitted_model=cached["m_aud"] if cached else None,
        )
        probs["visual_only_lr"][test] = v_test_p
        abstain_flags["visual_only_lr"][test] = vis_avail_test == 0.0
        probs["audio_only_lr"][test] = a_test_p
        abstain_flags["audio_only_lr"][test] = aud_avail_test == 0.0

        # 3. Naive early fusion LR (imputes missing values with training medians; never abstains)
        m_early = cached["m_early"] if cached else fit_lr_pipeline(X_early[train], y[train])
        probs["early_fusion_lr"][test] = predict_lr_pipeline(m_early, X_early[test])

        # 4. Masked early fusion LR (trains on non-abstained training rows; abstains when both missing)
        tr_assessable = (vis_avail_all[train] + aud_avail_all[train]) > 0.0
        m_masked = (
            cached["m_masked"]
            if cached
            else fit_lr_pipeline(X_masked[train][tr_assessable], y[train][tr_assessable])
        )
        p_masked = predict_lr_pipeline(m_masked, X_masked[test])
        p_masked[both_missing_test] = train_prev
        probs["early_fusion_masked_lr"][test] = p_masked
        abstain_flags["early_fusion_masked_lr"][test] = both_missing_test

        # 5. Late fusion stacked LR (nested inner CV across the 4 training folds)
        if cached is not None:
            m_stack = cached["m_stack"]
        else:
            train_folds = folds[train]
            train_y = y[train]
            in_vp = np.full(int(train.sum()), train_prev, dtype=float)
            in_ap = np.full(int(train.sum()), train_prev, dtype=float)
            for inner_fold in [f_id for f_id in range(1, N_FOLDS + 1) if f_id != fold]:
                in_val = train_folds == inner_fold
                in_tr = ~in_val
                vp_in, _, _ = fit_unimodal_on_available(
                    X_vis[train][in_tr],
                    train_y[in_tr],
                    X_vis[train][in_val],
                    float(train_y[in_tr].mean()),
                )
                ap_in, _, _ = fit_unimodal_on_available(
                    X_aud[train][in_tr],
                    train_y[in_tr],
                    X_aud[train][in_val],
                    float(train_y[in_tr].mean()),
                )
                in_vp[in_val] = vp_in
                in_ap[in_val] = ap_in
            m_stack = fit_lr_pipeline(np.column_stack([in_vp, in_ap]), train_y)
        probs["late_fusion_stacked_lr"][test] = predict_lr_pipeline(
            m_stack, np.column_stack([v_test_p, a_test_p])
        )

        # 6, 7, 8. Availability- and quality-weighted late fusion models
        r_vis_all, r_aud_all = compute_reliability_weights(
            df_fold, vis_avail_all, aud_avail_all, train
        )
        r_vis_te = r_vis_all[test]
        r_aud_te = r_aud_all[test]

        # Equal mean over available modalities
        avail_sum = vis_avail_test + aud_avail_test
        eq_p = np.where(
            avail_sum > 0.0,
            (vis_avail_test * v_test_p + aud_avail_test * a_test_p)
            / np.where(avail_sum > 0.0, avail_sum, 1.0),
            train_prev,
        )
        probs["late_fusion_equal_mean"][test] = eq_p
        abstain_flags["late_fusion_equal_mean"][test] = both_missing_test

        # Quality weighted (r_vis + r_aud_heur)
        w_vis = vis_avail_test * r_vis_te
        w_aud = aud_avail_test * r_aud_te
        w_sum = w_vis + w_aud
        qw_p = np.where(
            w_sum > 0.0,
            (w_vis * v_test_p + w_aud * a_test_p) / np.where(w_sum > 0.0, w_sum, 1.0),
            train_prev,
        )
        probs["quality_weighted_late_fusion"][test] = qw_p
        abstain_flags["quality_weighted_late_fusion"][test] = both_missing_test

        # Visual-quality-only weighted (r_vis on visual, 1.0 on audio)
        w_vonly = vis_avail_test * r_vis_te
        w_aunit = aud_avail_test * 1.0
        w_vonly_sum = w_vonly + w_aunit
        vq_p = np.where(
            w_vonly_sum > 0.0,
            (w_vonly * v_test_p + w_aunit * a_test_p)
            / np.where(w_vonly_sum > 0.0, w_vonly_sum, 1.0),
            train_prev,
        )
        probs["visual_quality_only_weighted_late_fusion"][test] = vq_p
        abstain_flags["visual_quality_only_weighted_late_fusion"][test] = both_missing_test

        # 9. Quality-augmented early fusion LR (22 features)
        m_eq = (
            cached["m_eq"]
            if cached
            else fit_lr_pipeline(X_early_q[train][tr_assessable], y[train][tr_assessable])
        )
        p_eq = predict_lr_pipeline(m_eq, X_early_q[test])
        p_eq[both_missing_test] = train_prev
        probs["quality_augmented_early_fusion_lr"][test] = p_eq
        abstain_flags["quality_augmented_early_fusion_lr"][test] = both_missing_test

    # Shared assessable mask across multimodal methods: at least one modality available
    assessable_mask = (vis_avail_test_all + aud_avail_test_all) > 0.0
    n_assessable = int(assessable_mask.sum())
    n_asd_assessable = int(y[assessable_mask].sum())
    n_both_missing = int((~assessable_mask).sum())

    rows: list[dict] = []
    for model_name in BENCHMARK_MODELS:
        p_vec = probs[model_name]
        abst = abstain_flags[model_name]
        ap_assess = float(average_precision_score(y[assessable_mask], p_vec[assessable_mask]))
        auroc_assess = float(roc_auc_score(y[assessable_mask], p_vec[assessable_mask]))
        brier_assess = float(brier_score_loss(y[assessable_mask], p_vec[assessable_mask]))

        ap_full = float(average_precision_score(y, p_vec))
        auroc_full = float(roc_auc_score(y, p_vec))
        brier_full = float(brier_score_loss(y, p_vec))

        rows.append({
            "regime": regime,
            "scenario": scenario,
            "corruption_rate": float(rate),
            "seed": int(seed),
            "model": model_name,
            "n_children_total": n,
            "n_assessable_children": n_assessable,
            "n_assessable_asd": n_asd_assessable,
            "n_both_modalities_missing": n_both_missing,
            "n_model_abstained": int(abst.sum()),
            "model_abstention_rate": float(abst.mean()),
            "ap_assessable": ap_assess,
            "auroc_assessable": auroc_assess,
            "brier_assessable": brier_assess,
            "ap_full_cohort_with_prevalence_fallback": ap_full,
            "auroc_full_cohort_with_prevalence_fallback": auroc_full,
            "brier_full_cohort_with_prevalence_fallback": brier_full,
        })

    mask_summary = {
        "regime": regime,
        "scenario": scenario,
        "corruption_rate": float(rate),
        "seed": int(seed),
        "visual_perturbed_children": int(vis_pert.sum()),
        "audio_perturbed_children": int(aud_pert.sum()),
        "both_perturbed_children": int((vis_pert & aud_pert).sum()),
        "assessable_children": n_assessable,
        "both_missing_children": n_both_missing,
    }
    return rows, mask_summary


def aggregate_benchmark_results(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize mean, SD, median, IQR, and paired deltas vs naive early/late fusion across seeds."""
    # Index naive baselines by (regime, scenario, corruption_rate, seed) for paired seed comparisons
    key_cols = ["regime", "scenario", "corruption_rate", "seed"]
    early_ref = seed_df[seed_df["model"] == "early_fusion_lr"].set_index(key_cols)
    equal_ref = seed_df[seed_df["model"] == "late_fusion_equal_mean"].set_index(key_cols)

    summary_rows: list[dict] = []
    group_cols = ["regime", "scenario", "corruption_rate", "model"]
    for (regime, scenario, rate, model), grp in seed_df.groupby(group_cols, sort=True):
        grp_indexed = grp.set_index(key_cols)
        e_aligned = early_ref.reindex(grp_indexed.index)
        eq_aligned = equal_ref.reindex(grp_indexed.index)

        ap = grp_indexed["ap_assessable"].to_numpy(dtype=float)
        auroc = grp_indexed["auroc_assessable"].to_numpy(dtype=float)
        brier = grp_indexed["brier_assessable"].to_numpy(dtype=float)

        delta_ap_vs_early = ap - e_aligned["ap_assessable"].to_numpy(dtype=float)
        delta_brier_vs_early = brier - e_aligned["brier_assessable"].to_numpy(dtype=float)
        delta_ap_vs_equal = ap - eq_aligned["ap_assessable"].to_numpy(dtype=float)
        delta_brier_vs_equal = brier - eq_aligned["brier_assessable"].to_numpy(dtype=float)

        n_seeds = len(ap)
        summary_rows.append({
            "regime": str(regime),
            "scenario": str(scenario),
            "corruption_rate": float(rate),
            "model": str(model),
            "n_seeds": int(n_seeds),
            "mean_assessable_children": float(grp["n_assessable_children"].mean()),
            "mean_both_missing_children": float(grp["n_both_modalities_missing"].mean()),
            "mean_model_abstained_children": float(grp["n_model_abstained"].mean()),
            "ap_mean": float(np.mean(ap)),
            "ap_sd": float(np.std(ap, ddof=1)) if n_seeds > 1 else 0.0,
            "ap_median": float(np.median(ap)),
            "ap_q25": float(np.percentile(ap, 25)),
            "ap_q75": float(np.percentile(ap, 75)),
            "auroc_mean": float(np.mean(auroc)),
            "auroc_sd": float(np.std(auroc, ddof=1)) if n_seeds > 1 else 0.0,
            "brier_mean": float(np.mean(brier)),
            "brier_sd": float(np.std(brier, ddof=1)) if n_seeds > 1 else 0.0,
            "delta_ap_vs_early_fusion_lr_mean": float(np.mean(delta_ap_vs_early)),
            "delta_brier_vs_early_fusion_lr_mean": float(np.mean(delta_brier_vs_early)),
            "delta_ap_vs_late_fusion_equal_mean": float(np.mean(delta_ap_vs_equal)),
            "delta_brier_vs_late_fusion_equal_mean": float(np.mean(delta_brier_vs_equal)),
            "win_rate_ap_vs_early_fusion_lr": float(np.mean(delta_ap_vs_early > 0.0)),
            "win_rate_brier_vs_early_fusion_lr": float(np.mean(delta_brier_vs_early < 0.0)),
        })
    return pd.DataFrame(summary_rows)


def make_report(summary_df: pd.DataFrame, elapsed_seconds: float, n_seeds: int, rates: list[float]) -> str:
    lines = [
        "ASD-FEAT 18m controlled missing-modality and degradation benchmark (Step 16, RQ3, v1)",
        f"Children: {EXPECTED_CHILDREN} | ASD: {EXPECTED_ASD} | Locked folds: {N_FOLDS}",
        f"Regimes: {', '.join(REGIMES)}",
        f"Scenarios: {', '.join(SCENARIOS)}",
        f"Corruption rates: {', '.join(f'{r:.2f}' for r in rates)} | Seeds per condition: {n_seeds}",
        f"Elapsed seconds: {elapsed_seconds:.2f}",
        "",
        "Selected summary at 30% and 50% corruption rates (mean +/- SD across seeds on assessable cohort):",
    ]
    focus_models = (
        "early_fusion_lr",
        "early_fusion_masked_lr",
        "late_fusion_equal_mean",
        "quality_weighted_late_fusion",
        "visual_quality_only_weighted_late_fusion",
    )
    for regime in REGIMES:
        lines.append(f"\n=== Regime: {regime} ===")
        for scenario in SCENARIOS:
            lines.append(f"[{scenario}]")
            for rate in [r for r in rates if np.isclose(r, 0.30) or np.isclose(r, 0.50)] or rates[:2]:
                sub = summary_df[
                    (summary_df["regime"] == regime)
                    & (summary_df["scenario"] == scenario)
                    & np.isclose(summary_df["corruption_rate"], rate)
                    & (summary_df["model"].isin(focus_models))
                ]
                for _, r in sub.iterrows():
                    lines.append(
                        f"  rate={rate:.2f} | {r['model']:40s}: AP={r['ap_mean']:.4f}+/-{r['ap_sd']:.4f}, "
                        f"AUROC={r['auroc_mean']:.4f}+/-{r['auroc_sd']:.4f}, "
                        f"Brier={r['brier_mean']:.4f}+/-{r['brier_sd']:.4f}, "
                        f"dAP_vs_early={r['delta_ap_vs_early_fusion_lr_mean']:+.4f}, "
                        f"abstained={r['mean_model_abstained_children']:.1f}"
                    )

    lines += [
        "",
        "Scientific interpretation and governance notes:",
        "1. Perturbation masks were generated strictly independent of asd_36 and behavior labels.",
        "2. In joint_independent_missing, children missing both visual and audio modalities are explicitly",
        "   flagged as abstained (insufficient evidence) by availability-aware models.",
        "3. Compare test_only_perturbation vs matched_train_test_perturbation to distinguish test-time",
        "   degradation resilience from train-time mask/quality adaptation.",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> Path:
    t0 = time.perf_counter()
    visual_path = args.visual_input.resolve()
    audio_path = args.audio_input.resolve()
    quality_path = args.quality_input.resolve()
    folds_path = args.folds.resolve()
    step12_oof_path = args.step12_oof.resolve()
    step15_oof_path = args.step15_oof.resolve()
    protocol_path = args.protocol.resolve()
    output = args.output_dir.resolve()

    if output.exists():
        die(f"Output directory already exists; refusing overwrite: {output}")
    if not protocol_path.is_file():
        die(f"Required Step 16 protocol file not found: {protocol_path}")
    output.parent.mkdir(parents=True, exist_ok=True)

    rates = [float(x.strip()) for x in args.rates.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if not rates or any(r <= 0.0 or r >= 1.0 for r in rates):
        die("--rates must specify one or more corruption rates in (0, 1)")
    if not seeds or len(set(seeds)) != len(seeds):
        die("--seeds must specify one or more unique integer seeds")

    clean_frame, s12_oof, s15_oof = load_clean_cohort(
        visual_path,
        audio_path,
        quality_path,
        folds_path,
        step12_oof_path,
        step15_oof_path,
        expected_children=EXPECTED_CHILDREN,
        expected_asd=EXPECTED_ASD,
    )

    clean_fold_cache = build_clean_fold_cache(clean_frame)

    # Verify clean (rate=0.0) parity with saved Step 12 and Step 15 results
    clean_rows, clean_mask_info = evaluate_single_condition(
        clean_frame, "clean_reference", "none", 0.0, MODEL_SEED, clean_fold_cache=clean_fold_cache
    )
    clean_by_model = {r["model"]: r for r in clean_rows}
    s12_early_ap = float(
        average_precision_score(clean_frame["asd_36"], s12_oof["early_fusion_lr_probability"])
    )
    s15_vq_ap = float(
        average_precision_score(
            clean_frame["asd_36"], s15_oof["visual_quality_only_weighted_late_fusion_probability"]
        )
    )
    if not np.isclose(clean_by_model["early_fusion_lr"]["ap_assessable"], s12_early_ap, atol=1e-12):
        die("Clean benchmark early_fusion_lr AP diverges from Step 12")
    if not np.isclose(
        clean_by_model["visual_quality_only_weighted_late_fusion"]["ap_assessable"],
        s15_vq_ap,
        atol=1e-12,
    ):
        die("Clean benchmark visual_quality_only_weighted_late_fusion AP diverges from Step 15")

    all_seed_rows: list[dict] = list(clean_rows)
    all_mask_rows: list[dict] = [clean_mask_info]

    for regime in REGIMES:
        for scenario in SCENARIOS:
            for rate in rates:
                for seed in seeds:
                    s_rows, m_info = evaluate_single_condition(
                        clean_frame,
                        regime,
                        scenario,
                        rate,
                        seed,
                        clean_fold_cache=clean_fold_cache,
                    )
                    all_seed_rows.extend(s_rows)
                    all_mask_rows.append(m_info)

    seed_df = pd.DataFrame(all_seed_rows)
    mask_df = pd.DataFrame(all_mask_rows)
    summary_df = aggregate_benchmark_results(seed_df[seed_df["corruption_rate"] > 0.0])
    clean_summary_df = pd.DataFrame(clean_rows)

    elapsed = time.perf_counter() - t0
    report_txt = make_report(summary_df, elapsed, len(seeds), rates)

    provenance = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "python": sys.version,
        "interpreter": sys.executable,
        "os": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "regimes": list(REGIMES),
        "scenarios": list(SCENARIOS),
        "rates": rates,
        "seeds": seeds,
        "models_evaluated": list(BENCHMARK_MODELS),
        "abstaining_multimodal_models": sorted(ABSTAINING_MULTIMODAL_MODELS),
        "clean_parity_verified": True,
        "outcome_independent_masks": True,
        "inputs": {
            "visual_features": {"path": str(visual_path), "sha256": sha256(visual_path)},
            "audio_features": {"path": str(audio_path), "sha256": sha256(audio_path)},
            "quality_indicators": {"path": str(quality_path), "sha256": sha256(quality_path)},
            "fold_assignments": {"path": str(folds_path), "sha256": sha256(folds_path)},
            "step12_oof": {"path": str(step12_oof_path), "sha256": sha256(step12_oof_path)},
            "step15_oof": {"path": str(step15_oof_path), "sha256": sha256(step15_oof_path)},
            "step16_protocol": {"path": str(protocol_path), "sha256": sha256(protocol_path)},
            "script": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        },
    }

    with tempfile.TemporaryDirectory(prefix=".step16_staging_", dir=output.parent) as tmp:
        stage = Path(tmp)
        clean_summary_df.to_csv(stage / "clean_reference_metrics.csv", index=False, float_format="%.17g")
        summary_df.to_csv(stage / "perturbation_summary_metrics.csv", index=False, float_format="%.17g")
        seed_df.to_csv(stage / "perturbation_seed_runs.csv", index=False, float_format="%.17g")
        mask_df.to_csv(stage / "perturbation_mask_audit.csv", index=False, float_format="%.17g")
        (stage / "metrics.json").write_text(
            json.dumps(
                {
                    "clean_reference": clean_rows,
                    "summary_by_condition": summary_df.to_dict(orient="records"),
                },
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        (stage / "metrics.txt").write_text(report_txt, encoding="utf-8")
        (stage / "provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        shutil.copy2(protocol_path, stage / "step16_protocol_snapshot.md")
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
        "--step15-oof",
        type=Path,
        default=ROOT / "data/results/quality_conditioned_fusion_18m_v1/oof_predictions.csv",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "docs/STEP16_ROBUSTNESS_BENCHMARK_PROTOCOL.md",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/results/missingness_benchmark_18m_v1",
    )
    parser.add_argument(
        "--rates",
        default=",".join(f"{r:.2f}" for r in DEFAULT_RATES),
        help="Comma-separated corruption rates in (0, 1)",
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated integer seeds",
    )
    args = parser.parse_args()
    try:
        output = run(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Step 16 failed safely: {error}\n")
    print((output / "metrics.txt").read_text(encoding="utf-8"))
    print(f"All Step 16 artifacts saved under: {output}")


if __name__ == "__main__":
    main()
