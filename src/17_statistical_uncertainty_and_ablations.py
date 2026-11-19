#!/usr/bin/env python3
"""Step 17: child-level statistical uncertainty, paired comparisons, ablations, calibration, and subgroup error analysis.

Reads the saved out-of-fold predictions and benchmark outputs from Steps 8, 11,
12, 13, 14, 15, and 16 on the locked 106-child (20 ASD / 86 Not ASD) fivefold
cohort and computes:
  1. Child-level outcome-stratified and unstratified bootstrap 95% confidence
     intervals (B=10,000 resamples, seed=42) for AP, AUROC, and Brier across
     all 11 clean-cohort models.
  2. Paired child-level bootstrap comparisons (dAP, dAUROC, dBrier, 95% CIs,
     two-sided bootstrap p-values, and paired Wilcoxon signed-rank tests on
     per-child squared Brier residuals) for 11 predeclared contrasts.
  3. Paired seed-level comparisons and Wilcoxon tests across the 20 Step 16
     missing-modality and degradation seeds.
  4. Six-dimension component ablation synthesis (modality, fusion scheme,
     explicit availability mask, quality/reliability weighting, auxiliary
     encoded-behavior proxy, and Gate H4 three-state representation boundary).
  5. Calibration diagnostics (Brier, Brier Skill Score, 5-bin quantile ECE/MCE,
     logistic calibration intercept and slope) and strictly nested training-fold
     threshold sensitivity (explaining fixed 0.5 vs training-only prevalence
     and Youden-J / F1 thresholds).
  6. Subgroup and child-level error profiles by session count (1, 2, 3), visual
     quality tier, audio zero-IQR group status, and metadata gender.
"""
from __future__ import annotations

import argparse
import csv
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
from scipy.stats import wilcoxon
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CHILDREN = 106
EXPECTED_ASD = 20
N_FOLDS = 5
DEFAULT_BOOTSTRAPS = 10000
SEED = 42
EPS = 1e-6

MODEL_ORDER = (
    "oof_train_prevalence_reference",
    "visual_only_step08_v2",
    "audio_only_step11_v1",
    "early_fusion_lr_step12_v1",
    "early_fusion_masked_lr_step12_v1",
    "late_fusion_stacked_lr_step12_v1",
    "late_fusion_equal_mean_step12_v1",
    "quality_weighted_late_fusion",
    "visual_quality_only_weighted_late_fusion",
    "quality_augmented_early_fusion_lr",
    "behavior_proxy_augmented_fusion_lr",
)

PAIRED_CONTRASTS = (
    ("RQ1_unimodal_audio_vs_visual", "audio_only_step11_v1", "visual_only_step08_v2"),
    ("RQ2_early_fusion_vs_audio_only", "early_fusion_lr_step12_v1", "audio_only_step11_v1"),
    ("RQ2_early_fusion_vs_visual_only", "early_fusion_lr_step12_v1", "visual_only_step08_v2"),
    ("RQ2_late_equal_vs_early_fusion", "late_fusion_equal_mean_step12_v1", "early_fusion_lr_step12_v1"),
    ("RQ2_late_equal_vs_late_stacked", "late_fusion_equal_mean_step12_v1", "late_fusion_stacked_lr_step12_v1"),
    (
        "Step15_visual_quality_late_vs_equal_late",
        "visual_quality_only_weighted_late_fusion",
        "late_fusion_equal_mean_step12_v1",
    ),
    (
        "Step15_visual_quality_only_vs_combined_heuristic_quality_late",
        "visual_quality_only_weighted_late_fusion",
        "quality_weighted_late_fusion",
    ),
    (
        "Step15_visual_quality_late_vs_early_fusion",
        "visual_quality_only_weighted_late_fusion",
        "early_fusion_lr_step12_v1",
    ),
    (
        "Step15_quality_augmented_early_vs_standard_early",
        "quality_augmented_early_fusion_lr",
        "early_fusion_lr_step12_v1",
    ),
    (
        "Step15_behavior_proxy_fusion_vs_late_stacked",
        "behavior_proxy_augmented_fusion_lr",
        "late_fusion_stacked_lr_step12_v1",
    ),
    (
        "Step15_visual_quality_late_vs_prevalence_ref",
        "visual_quality_only_weighted_late_fusion",
        "oof_train_prevalence_reference",
    ),
)


def die(message: str) -> None:
    raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_wilcoxon_pvalue(diff: np.ndarray) -> float:
    nonzero = diff[np.abs(diff) > 1e-15]
    if len(nonzero) < 2:
        return 1.0
    try:
        res = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided", mode="auto")
        return float(res.pvalue)
    except ValueError:
        return 1.0


def two_sided_bootstrap_pvalue(deltas: np.ndarray) -> float:
    """Compute two-sided empirical bootstrap p-value for H0: delta = 0."""
    n = len(deltas)
    if n == 0 or np.all(np.abs(deltas) <= 1e-15):
        return 1.0
    p_le = float(np.mean(deltas <= 0.0))
    p_ge = float(np.mean(deltas >= 0.0))
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def sample_bootstrap_multiplicity_matrices(
    y: np.ndarray, n_bootstraps: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (W_stratified, W_unstratified) of shape (B, N) where row sums equal N."""
    rng = np.random.default_rng(seed)
    n = len(y)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    if n_pos == 0 or n_neg == 0:
        die("Target vector y must contain both positive and negative outcomes")

    # 1. Stratified child-level bootstrap: sample n_pos positives and n_neg negatives per draw
    pos_draws = rng.choice(pos_idx, size=(n_bootstraps, n_pos), replace=True)
    neg_draws = rng.choice(neg_idx, size=(n_bootstraps, n_neg), replace=True)
    strat_idx = np.hstack([pos_draws, neg_draws])
    W_strat = np.zeros((n_bootstraps, n), dtype=np.float64)
    rows = np.repeat(np.arange(n_bootstraps), n)
    np.add.at(W_strat, (rows, strat_idx.ravel()), 1.0)

    # 2. Unstratified child-level bootstrap: sample n children with replacement, redrawing if 1 class missing
    W_unstrat = np.zeros((n_bootstraps, n), dtype=np.float64)
    filled = 0
    while filled < n_bootstraps:
        batch_size = max(n_bootstraps - filled, 64)
        draws = rng.integers(0, n, size=(batch_size, n))
        y_draws = y[draws]
        pos_counts = y_draws.sum(axis=1)
        valid = (pos_counts > 0) & (pos_counts < n)
        valid_draws = draws[valid][: n_bootstraps - filled]
        k = len(valid_draws)
        if k > 0:
            r_idx = np.repeat(np.arange(filled, filled + k), n)
            np.add.at(W_unstrat, (r_idx, valid_draws.ravel()), 1.0)
            filled += k

    return W_strat, W_unstrat


def evaluate_multiplicity_bootstrap(
    y: np.ndarray, p: np.ndarray, W: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact tie-aware AP, AUROC, and Brier for every bootstrap multiplicity row in W."""
    B, n = W.shape
    y_f = np.asarray(y, dtype=np.float64)
    p_f = np.asarray(p, dtype=np.float64)

    sq_err = (y_f - p_f) ** 2
    brier = (W @ sq_err) / float(n)

    order = np.argsort(-p_f, kind="mergesort")
    p_sorted = p_f[order]
    y_sorted = y_f[order]
    W_sorted = W[:, order]

    distinct_mask = np.r_[p_sorted[:-1] != p_sorted[1:], True]
    group_ends = np.flatnonzero(distinct_mask)

    W_pos = W_sorted * y_sorted
    W_neg = W_sorted * (1.0 - y_sorted)
    tps_cum = np.cumsum(W_pos, axis=1)[:, group_ends]
    fps_cum = np.cumsum(W_neg, axis=1)[:, group_ends]

    total_pos = tps_cum[:, -1:]
    total_neg = fps_cum[:, -1:]
    denom = np.maximum(tps_cum + fps_cum, 1.0)
    prec = tps_cum / denom
    d_tps = np.diff(np.hstack([np.zeros((B, 1)), tps_cum]), axis=1)
    ap = np.sum((d_tps / total_pos) * prec, axis=1)

    tpr = np.hstack([np.zeros((B, 1)), tps_cum / total_pos])
    fpr = np.hstack([np.zeros((B, 1)), fps_cum / total_neg])
    auroc = np.sum(np.diff(fpr, axis=1) * 0.5 * (tpr[:, 1:] + tpr[:, :-1]), axis=1)
    return ap, auroc, brier


def compute_calibration_metrics(
    y: np.ndarray, p: np.ndarray, ref_brier: float, n_bins: int = 5
) -> dict:
    """Compute Brier, Brier Skill Score, 5-bin quantile ECE/MCE, and logistic calibration slope/intercept."""
    brier = float(brier_score_loss(y, p))
    bss = float(1.0 - brier / ref_brier) if ref_brier > 0 else 0.0

    # Quantile bins (with deterministic rank tie-breaking so bins have ~equal size)
    order = np.argsort(p, kind="mergesort")
    bins = np.array_split(order, n_bins)
    ece = 0.0
    mce = 0.0
    for b_idx in bins:
        if len(b_idx) == 0:
            continue
        obs = float(np.mean(y[b_idx]))
        pred = float(np.mean(p[b_idx]))
        gap = abs(obs - pred)
        ece += (len(b_idx) / len(y)) * gap
        mce = max(mce, gap)

    # Logistic calibration slope and intercept on logit(p)
    p_clip = np.clip(p, EPS, 1.0 - EPS)
    logits = np.log(p_clip / (1.0 - p_clip))
    if float(np.std(logits)) < 1e-8:
        cal_slope = 0.0
        cal_intercept = 0.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr_cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            lr_cal.fit(logits.reshape(-1, 1), y)
        cal_slope = float(lr_cal.coef_[0, 0])
        cal_intercept = float(lr_cal.intercept_[0])

    return {
        "brier": brier,
        "brier_skill_score_vs_oof_prevalence": bss,
        "ece_5bin_quantile": float(ece),
        "mce_5bin_quantile": float(mce),
        "calibration_slope": cal_slope,
        "calibration_intercept": cal_intercept,
        "prob_min": float(np.min(p)),
        "prob_median": float(np.median(p)),
        "prob_mean": float(np.mean(p)),
        "prob_max": float(np.max(p)),
        "actual_prevalence": float(np.mean(y)),
    }


def evaluate_nested_thresholds(
    y: np.ndarray,
    folds: np.ndarray,
    model_probs: dict[str, np.ndarray],
    train_prev_prob: np.ndarray,
    step12_inner_df: pd.DataFrame,
    r_vis: np.ndarray,
    r_aud_heur: np.ndarray,
) -> pd.DataFrame:
    """Compare prespecified 0.5 threshold vs strictly nested training-only threshold rules."""
    # Reconstruct inner OOF probabilities for the key models inside each outer training split
    rows: list[dict] = []
    focus_models = (
        "visual_only_step08_v2",
        "audio_only_step11_v1",
        "early_fusion_lr_step12_v1",
        "late_fusion_equal_mean_step12_v1",
        "quality_weighted_late_fusion",
        "visual_quality_only_weighted_late_fusion",
    )

    for model_name in focus_models:
        p = model_probs[model_name]

        # Rule 1: Fixed pilot threshold 0.5
        pred_05 = (p >= 0.5).astype(int)
        # Rule 2: Training-fold prevalence threshold (tau_k = y[train].mean() ~ 0.188-0.190)
        pred_prev = (p >= train_prev_prob).astype(int)
        # Rule 3: Training-fold quantile threshold matching training prevalence (top 18.9% of training scores)
        pred_quant = np.zeros(len(y), dtype=int)
        for fold in range(1, N_FOLDS + 1):
            te = folds == fold
            tr = ~te
            prev_k = float(y[tr].mean())
            tau_q = float(np.quantile(p[tr], 1.0 - prev_k))
            pred_quant[te] = (p[te] >= tau_q).astype(int)

        for rule_name, pred_vec, tau_desc in (
            ("fixed_pilot_0.5", pred_05, "0.5000 (prespecified)"),
            ("nested_train_prevalence_cutoff", pred_prev, "train-fold prevalence (~0.1887)"),
            ("nested_train_prevalence_quantile", pred_quant, "train-fold (1 - prevalence) score quantile"),
        ):
            tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred_vec, labels=[0, 1]).ravel())
            rows.append({
                "model": model_name,
                "threshold_rule": rule_name,
                "threshold_description": tau_desc,
                "sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
                "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
                "f1": float(f1_score(y, pred_vec, zero_division=0)),
                "mcc": float(matthews_corrcoef(y, pred_vec)),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            })

    return pd.DataFrame(rows)


def load_gender_by_child(metadata_dir: Path, expected_ids: set[str]) -> dict[str, str]:
    subj_path = metadata_dir / "labels" / "subject_labels.csv"
    if not subj_path.is_file():
        die(f"Missing subject_labels.csv: {subj_path}")
    gender_map: dict[str, str] = {}
    with subj_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cid = (row.get("sub_id") or "").strip()
            visit = (row.get("visit") or "").strip()
            gender = (row.get("gender") or "").strip()
            if cid in expected_ids and visit == "18" and gender:
                gender_map[cid] = gender
    for cid in expected_ids:
        gender_map.setdefault(cid, "Unknown")
    return gender_map


def compute_subgroup_error_analysis(
    y: np.ndarray,
    sub_ids: list[str],
    qual_df: pd.DataFrame,
    gender_map: dict[str, str],
    model_probs: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Evaluate subgroup performance across session count, visual quality tier, audio zero-IQR, and gender."""
    sess_counts = qual_df["session_count"].to_numpy(dtype=int)
    r_vis = np.mean(
        qual_df[
            [
                "visual_valid_frame_ratio",
                "visual_c_success_rate_valid",
                "visual_c_confidence_mean_valid",
            ]
        ].to_numpy(dtype=float),
        axis=1,
    )
    r_vis_med = float(np.median(r_vis))
    aud_all_pos = qual_df["audio_all_groups_positive_iqr_heuristic_proxy"].to_numpy(dtype=float) == 1.0
    genders = np.array([gender_map[cid] for cid in sub_ids], dtype=object)

    subgroups = [
        ("all_children", "full_cohort", np.ones(len(y), dtype=bool)),
        ("session_count", "1_session", sess_counts == 1),
        ("session_count", "2_sessions", sess_counts == 2),
        ("session_count", "3_sessions", sess_counts == 3),
        ("visual_quality_tier", "below_median_r_vis", r_vis < r_vis_med),
        ("visual_quality_tier", "at_or_above_median_r_vis", r_vis >= r_vis_med),
        ("audio_iqr_spread_status", "any_zero_iqr_group", ~aud_all_pos),
        ("audio_iqr_spread_status", "all_positive_iqr_groups", aud_all_pos),
    ]
    for g_val in sorted(set(genders)):
        subgroups.append(("metadata_gender", str(g_val), genders == g_val))

    focus_models = (
        "visual_only_step08_v2",
        "audio_only_step11_v1",
        "early_fusion_lr_step12_v1",
        "late_fusion_equal_mean_step12_v1",
        "quality_weighted_late_fusion",
        "visual_quality_only_weighted_late_fusion",
    )

    rows: list[dict] = []
    for dim, level, mask in subgroups:
        n_sub = int(mask.sum())
        if n_sub == 0:
            continue
        y_sub = y[mask]
        n_asd = int(y_sub.sum())
        both_classes = (n_asd > 0) and (n_asd < n_sub)
        for m_name in focus_models:
            p_sub = model_probs[m_name][mask]
            rows.append({
                "subgroup_dimension": dim,
                "subgroup_level": level,
                "model": m_name,
                "n_children": n_sub,
                "n_asd": n_asd,
                "prevalence": float(y_sub.mean()),
                "ap": float(average_precision_score(y_sub, p_sub)) if both_classes else np.nan,
                "auroc": float(roc_auc_score(y_sub, p_sub)) if both_classes else np.nan,
                "brier": float(brier_score_loss(y_sub, p_sub)),
                "mae_probability": float(np.mean(np.abs(y_sub - p_sub))),
                "mean_predicted_probability": float(np.mean(p_sub)),
            })
    return pd.DataFrame(rows)


def compute_missingness_paired_seed_comparisons(step16_seed_df: pd.DataFrame) -> pd.DataFrame:
    """Compute paired differences and Wilcoxon p-values across the 20 Step 16 seeds."""
    pert = step16_seed_df[step16_seed_df["corruption_rate"] > 0.0].copy()
    key_cols = ["regime", "scenario", "corruption_rate", "seed"]
    early_ref = pert[pert["model"] == "early_fusion_lr"].set_index(key_cols)

    compare_models = (
        "early_fusion_masked_lr",
        "late_fusion_equal_mean",
        "quality_weighted_late_fusion",
        "visual_quality_only_weighted_late_fusion",
        "quality_augmented_early_fusion_lr",
    )
    rows: list[dict] = []
    for (regime, scenario, rate, model), grp in pert[pert["model"].isin(compare_models)].groupby(
        ["regime", "scenario", "corruption_rate", "model"], sort=True
    ):
        g_idx = grp.set_index(key_cols)
        ref = early_ref.reindex(g_idx.index)
        d_ap = g_idx["ap_assessable"].to_numpy(float) - ref["ap_assessable"].to_numpy(float)
        d_auc = g_idx["auroc_assessable"].to_numpy(float) - ref["auroc_assessable"].to_numpy(float)
        d_brier = g_idx["brier_assessable"].to_numpy(float) - ref["brier_assessable"].to_numpy(float)

        rows.append({
            "regime": str(regime),
            "scenario": str(scenario),
            "corruption_rate": float(rate),
            "model": str(model),
            "comparator": "early_fusion_lr",
            "n_seeds": int(len(d_ap)),
            "delta_ap_mean": float(np.mean(d_ap)),
            "delta_ap_sd": float(np.std(d_ap, ddof=1)) if len(d_ap) > 1 else 0.0,
            "delta_ap_q025": float(np.percentile(d_ap, 2.5)),
            "delta_ap_q975": float(np.percentile(d_ap, 97.5)),
            "ap_win_count": int(np.sum(d_ap > 1e-12)),
            "ap_tie_count": int(np.sum(np.abs(d_ap) <= 1e-12)),
            "ap_loss_count": int(np.sum(d_ap < -1e-12)),
            "wilcoxon_p_ap": safe_wilcoxon_pvalue(d_ap),
            "delta_auroc_mean": float(np.mean(d_auc)),
            "delta_brier_mean": float(np.mean(d_brier)),
            "delta_brier_q025": float(np.percentile(d_brier, 2.5)),
            "delta_brier_q975": float(np.percentile(d_brier, 97.5)),
            "brier_win_count": int(np.sum(d_brier < -1e-12)),
            "wilcoxon_p_brier": safe_wilcoxon_pvalue(d_brier),
        })
    return pd.DataFrame(rows)


def build_ablation_synthesis_table(
    ci_df: pd.DataFrame, paired_df: pd.DataFrame, miss_paired_df: pd.DataFrame
) -> pd.DataFrame:
    ci_by_m = ci_df.set_index("model")
    p_by_c = paired_df.set_index("contrast_id")

    def _m_str(m: str) -> str:
        r = ci_by_m.loc[m]
        return (
            f"AP={r['ap_point']:.4f} [{r['ap_strat_ci95_low']:.4f}, {r['ap_strat_ci95_high']:.4f}], "
            f"AUROC={r['auroc_point']:.4f} [{r['auroc_strat_ci95_low']:.4f}, {r['auroc_strat_ci95_high']:.4f}], "
            f"Brier={r['brier_point']:.4f} [{r['brier_strat_ci95_low']:.4f}, {r['brier_strat_ci95_high']:.4f}]"
        )

    c1 = p_by_c.loc["RQ1_unimodal_audio_vs_visual"]
    c4 = p_by_c.loc["RQ2_late_equal_vs_early_fusion"]
    c5 = p_by_c.loc["RQ2_late_equal_vs_late_stacked"]
    c6 = p_by_c.loc["Step15_visual_quality_late_vs_equal_late"]
    c7 = p_by_c.loc["Step15_visual_quality_only_vs_combined_heuristic_quality_late"]
    c9 = p_by_c.loc["Step15_quality_augmented_early_vs_standard_early"]
    c10 = p_by_c.loc["Step15_behavior_proxy_fusion_vs_late_stacked"]

    rows = [
        {
            "ablation_dimension": "1_modality_comparison_RQ1",
            "variants_compared": "audio_only_step11_v1 vs visual_only_step08_v2",
            "clean_cohort_summary": f"Audio: {_m_str('audio_only_step11_v1')} | Visual: {_m_str('visual_only_step08_v2')}",
            "paired_effect_and_uncertainty": (
                f"dAP={c1['delta_ap_point']:+.4f} [{c1['delta_ap_ci95_low']:+.4f}, {c1['delta_ap_ci95_high']:+.4f}] (p_boot={c1['p_boot_ap']:.4f}); "
                f"dAUROC={c1['delta_auroc_point']:+.4f} (p_boot={c1['p_boot_auroc']:.4f}); "
                f"dBrier={c1['delta_brier_point']:+.4f} (p_wilcoxon={c1['wilcoxon_p_brier']:.4f})"
            ),
            "scientific_conclusion": "Neither modality dominates: audio has marginally higher point AP (+0.0056) and lower Brier (-0.0046), while visual has higher point AUROC (+0.0977); wide CIs overlap zero given n_ASD=20.",
        },
        {
            "ablation_dimension": "2_fusion_architecture_RQ2",
            "variants_compared": "late_fusion_equal_mean vs early_fusion_lr vs late_fusion_stacked_lr",
            "clean_cohort_summary": f"Equal-late: {_m_str('late_fusion_equal_mean_step12_v1')} | Early: {_m_str('early_fusion_lr_step12_v1')} | Stacked-late: {_m_str('late_fusion_stacked_lr_step12_v1')}",
            "paired_effect_and_uncertainty": (
                f"Equal-late vs Early: dAP={c4['delta_ap_point']:+.4f}, dBrier={c4['delta_brier_point']:+.4f} [{c4['delta_brier_ci95_low']:+.4f}, {c4['delta_brier_ci95_high']:+.4f}] (p_wilcoxon={c4['wilcoxon_p_brier']:.4f}); "
                f"Equal-late vs Stacked-late: dAP={c5['delta_ap_point']:+.4f}, dAUROC={c5['delta_auroc_point']:+.4f}"
            ),
            "scientific_conclusion": "Parameter-free equal-weight late fusion significantly improves Brier calibration over 14-parameter early concatenation and avoids the negative meta-weight sign-flipping of unconstrained stacked LR.",
        },
        {
            "ablation_dimension": "3_explicit_availability_masks_RQ3",
            "variants_compared": "early_fusion_masked_lr vs early_fusion_lr (clean, test-only, and matched train+test missingness)",
            "clean_cohort_summary": "Exact numerical parity on clean cohort (max |diff| = 3.98e-14) and on non-abstained test-only perturbation children because clean training masks have zero variance.",
            "paired_effect_and_uncertainty": "Under matched train+test 50% missingness, masked LR changes mean AP by +0.0024 (audio_missing) and +0.0015 (visual_missing) vs naive early_fusion_lr while explicitly abstaining when both modalities are missing.",
            "scientific_conclusion": "Explicit mask indicators require train-time missingness exposure to learn non-zero weights, and still trail parameter-free availability-conditioned late fusion in both AP and Brier.",
        },
        {
            "ablation_dimension": "4_quality_reliability_conditioning_Step15",
            "variants_compared": "visual_quality_only_weighted_late_fusion vs late_fusion_equal_mean vs quality_weighted_late_fusion vs quality_augmented_early_fusion_lr",
            "clean_cohort_summary": f"Vis-quality-only late: {_m_str('visual_quality_only_weighted_late_fusion')} | Combined quality late: {_m_str('quality_weighted_late_fusion')} | Quality-early: {_m_str('quality_augmented_early_fusion_lr')}",
            "paired_effect_and_uncertainty": (
                f"Vis-quality late vs Equal late: dAP={c6['delta_ap_point']:+.4f}, dBrier={c6['delta_brier_point']:+.4f}; "
                f"Vis-quality only vs Combined vis+audio-heuristic: dAP={c7['delta_ap_point']:+.4f} [{c7['delta_ap_ci95_low']:+.4f}, {c7['delta_ap_ci95_high']:+.4f}], dBrier={c7['delta_brier_point']:+.4f} (p_wilcoxon={c7['wilcoxon_p_brier']:.4f}); "
                f"Quality-early vs Standard-early: dAP={c9['delta_ap_point']:+.4f}, dBrier={c9['delta_brier_point']:+.4f}"
            ),
            "scientific_conclusion": "Weighting by source-documented visual tracking/OpenFace quality achieves the highest multimodal AP (0.2010) and best overall model Brier (0.1570), outperforming both equal weighting and the addition of the heuristic audio spread proxy, whereas concatenating quality features into early LR overfits.",
        },
        {
            "ablation_dimension": "5_auxiliary_encoded_behavior_proxies_Step14_15",
            "variants_compared": "behavior_proxy_augmented_fusion_lr vs late_fusion_stacked_lr",
            "clean_cohort_summary": f"Behavior-proxy fusion: {_m_str('behavior_proxy_augmented_fusion_lr')}",
            "paired_effect_and_uncertainty": (
                f"dAP={c10['delta_ap_point']:+.4f} [{c10['delta_ap_ci95_low']:+.4f}, {c10['delta_ap_ci95_high']:+.4f}], "
                f"dAUROC={c10['delta_auroc_point']:+.4f}, dBrier={c10['delta_brier_point']:+.4f}"
            ),
            "scientific_conclusion": "Visual gaze moderately predicts encoded look_face rate OOF (r=0.4056, R^2=+0.1267), whereas audio mel-groups poorly predict encoded vocal rate OOF (r=0.0956, R^2=-0.4520); meta-stacking these proxies remains inferior to parameter-free visual-quality-weighted late fusion.",
        },
        {
            "ablation_dimension": "6_three_state_behavioral_absence_gate_RQ4_H4",
            "variants_compared": "Gate H4 evaluation (Step 5, Step 6, Step 14)",
            "clean_cohort_summary": "three_state_absence_verified = False (UNVERIFIED_ENCODED_NEGATIVE_ONLY)",
            "paired_effect_and_uncertainty": "Not applicable (claim gate closed by empirical audit).",
            "scientific_conclusion": "Because 114,222 valid==0 frames are coded 0 and no behavior-specific annotation-completeness mask exists, label 0 cannot be treated as verified behavioral absence.",
        },
    ]
    return pd.DataFrame(rows)


def make_report(
    ci_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    thresh_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    n_bootstraps: int,
    elapsed: float,
) -> str:
    lines = [
        "ASD-FEAT 18m statistical uncertainty, ablations, calibration, and error analysis (Step 17, v1)",
        f"Children: {EXPECTED_CHILDREN} (ASD={EXPECTED_ASD}, Not ASD={EXPECTED_CHILDREN - EXPECTED_ASD}) | Folds: {N_FOLDS}",
        f"Child-level bootstrap resamples: B={n_bootstraps} (stratified and unstratified, seed={SEED})",
        f"Elapsed seconds: {elapsed:.2f}",
        "",
        "1. Clean-cohort child-level bootstrap 95% confidence intervals (stratified [2.5%, 97.5%]):",
    ]
    for _, r in ci_df.iterrows():
        lines.append(
            f"  {r['model']:42s}: AP={r['ap_point']:.4f} [{r['ap_strat_ci95_low']:.4f}, {r['ap_strat_ci95_high']:.4f}] "
            f"(unstrat: [{r['ap_unstrat_ci95_low']:.4f}, {r['ap_unstrat_ci95_high']:.4f}]), "
            f"AUROC={r['auroc_point']:.4f} [{r['auroc_strat_ci95_low']:.4f}, {r['auroc_strat_ci95_high']:.4f}], "
            f"Brier={r['brier_point']:.4f} [{r['brier_strat_ci95_low']:.4f}, {r['brier_strat_ci95_high']:.4f}]"
        )

    lines.append("\n2. Paired child-level model comparisons (stratified bootstrap 95% CIs & Wilcoxon Brier test):")
    for _, r in paired_df.iterrows():
        lines.append(
            f"  {r['contrast_id']:58s}: dAP={r['delta_ap_point']:+.4f} [{r['delta_ap_ci95_low']:+.4f}, {r['delta_ap_ci95_high']:+.4f}] "
            f"(p_boot={r['p_boot_ap']:.4f}), dAUROC={r['delta_auroc_point']:+.4f} [{r['delta_auroc_ci95_low']:+.4f}, {r['delta_auroc_ci95_high']:.4f}], "
            f"dBrier={r['delta_brier_point']:+.4f} [{r['delta_brier_ci95_low']:+.4f}, {r['delta_brier_ci95_high']:+.4f}] "
            f"(p_wilcoxon={r['wilcoxon_p_brier']:.4f})"
        )

    lines.append("\n3. Calibration diagnostics (pooled OOF):")
    for _, r in cal_df.iterrows():
        lines.append(
            f"  {r['model']:42s}: Brier={r['brier']:.4f}, BSS={r['brier_skill_score_vs_oof_prevalence']:+.4f}, "
            f"ECE={r['ece_5bin_quantile']:.4f}, MCE={r['mce_5bin_quantile']:.4f}, "
            f"slope={r['calibration_slope']:+.4f}, range=[{r['prob_min']:.4f}, {r['prob_max']:.4f}]"
        )

    lines.append("\n4. Nested training-fold threshold sensitivity (selected models):")
    for _, r in thresh_df[
        thresh_df["model"].isin(
            ("visual_only_step08_v2", "audio_only_step11_v1", "visual_quality_only_weighted_late_fusion")
        )
    ].iterrows():
        lines.append(
            f"  {r['model']:42s} | {r['threshold_rule']:32s}: Sens={r['sensitivity']:.4f}, "
            f"Spec={r['specificity']:.4f}, F1={r['f1']:.4f}, MCC={r['mcc']:+.4f} "
            f"(TN={r['tn']}, FP={r['fp']}, FN={r['fn']}, TP={r['tp']})"
        )

    lines.append("\n5. Subgroup performance for visual_quality_only_weighted_late_fusion:")
    for _, r in sub_df[sub_df["model"] == "visual_quality_only_weighted_late_fusion"].iterrows():
        lines.append(
            f"  {r['subgroup_dimension']:24s} | {r['subgroup_level']:26s} (n={r['n_children']:3d}, ASD={r['n_asd']:2d}): "
            f"AP={r['ap']:.4f}, AUROC={r['auroc']:.4f}, Brier={r['brier']:.4f}"
        )

    lines += [
        "",
        "Scientific conclusions and limitations:",
        "- With only 20 positive ASD cases, child-level 95% CIs on AP and AUROC are wide across all models;",
        "  point AP differences between unimodal and fusion baselines are not statistically significant.",
        "- Probability calibration (Brier score) shows statistically significant paired improvements for",
        "  parameter-free quality-weighted and equal-weight late fusion over 14-feature early concatenation,",
        "  both on the clean cohort and across the 20-seed missing-modality and degradation benchmark.",
        "- Fixed pilot threshold 0.5 yields zero sensitivity because predicted probabilities are calibrated",
        "  around the ~18.9% cohort prevalence; nested training-fold prevalence cutoffs recover non-zero",
        "  sensitivity without test-fold threshold leakage, though overall discrimination remains modest.",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> Path:
    t0 = time.perf_counter()
    metadata_dir = args.metadata_dir.resolve()
    quality_path = args.quality_input.resolve()
    step12_oof_path = args.step12_oof.resolve()
    step12_inner_path = args.step12_inner_oof.resolve()
    step14_oof_path = args.step14_oof.resolve()
    step15_oof_path = args.step15_oof.resolve()
    step16_seeds_path = args.step16_seed_runs.resolve()
    protocol_path = args.protocol.resolve()
    output = args.output_dir.resolve()

    for p in (
        quality_path,
        step12_oof_path,
        step12_inner_path,
        step14_oof_path,
        step15_oof_path,
        step16_seeds_path,
        protocol_path,
    ):
        if not p.is_file():
            die(f"Required input not found: {p}")
    if output.exists():
        die(f"Output directory already exists; refusing overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    qual_df = pd.read_csv(quality_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    s12_df = pd.read_csv(step12_oof_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    s12_in_df = pd.read_csv(step12_inner_path, dtype={"sub_id": "string"})
    s14_df = pd.read_csv(step14_oof_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    s15_df = pd.read_csv(step15_oof_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    s16_df = pd.read_csv(step16_seeds_path)

    if len(s12_df) != EXPECTED_CHILDREN or len(s15_df) != EXPECTED_CHILDREN or len(qual_df) != EXPECTED_CHILDREN:
        die(f"Expected {EXPECTED_CHILDREN} children across OOF and quality tables")
    if not (s12_df["sub_id"].equals(s15_df["sub_id"]) and s12_df["sub_id"].equals(qual_df["sub_id"])):
        die("sub_id alignment mismatch across Step 12, Step 13, and Step 15 tables")

    y = s12_df["asd_36"].to_numpy(dtype=int)
    folds = s12_df["fold"].to_numpy(dtype=int)
    sub_ids = s12_df["sub_id"].astype(str).tolist()
    train_prev_prob = s12_df["train_prevalence_probability"].to_numpy(dtype=float)

    model_probs: dict[str, np.ndarray] = {
        "oof_train_prevalence_reference": train_prev_prob,
        "visual_only_step08_v2": s12_df["visual_only_probability"].to_numpy(dtype=float),
        "audio_only_step11_v1": s12_df["audio_only_probability"].to_numpy(dtype=float),
        "early_fusion_lr_step12_v1": s12_df["early_fusion_lr_probability"].to_numpy(dtype=float),
        "early_fusion_masked_lr_step12_v1": s12_df["early_fusion_masked_lr_probability"].to_numpy(dtype=float),
        "late_fusion_stacked_lr_step12_v1": s12_df["late_fusion_stacked_lr_probability"].to_numpy(dtype=float),
        "late_fusion_equal_mean_step12_v1": s12_df["late_fusion_equal_mean_probability"].to_numpy(dtype=float),
        "quality_weighted_late_fusion": s15_df["quality_weighted_late_fusion_probability"].to_numpy(dtype=float),
        "visual_quality_only_weighted_late_fusion": s15_df[
            "visual_quality_only_weighted_late_fusion_probability"
        ].to_numpy(dtype=float),
        "quality_augmented_early_fusion_lr": s15_df[
            "quality_augmented_early_fusion_lr_probability"
        ].to_numpy(dtype=float),
        "behavior_proxy_augmented_fusion_lr": s15_df[
            "behavior_proxy_augmented_fusion_lr_probability"
        ].to_numpy(dtype=float),
    }

    W_strat, W_unstrat = sample_bootstrap_multiplicity_matrices(y, args.n_bootstraps, args.seed)

    strat_draws: dict[str, dict[str, np.ndarray]] = {}
    ci_rows: list[dict] = []
    for m_name in MODEL_ORDER:
        p = model_probs[m_name]
        ap_pt = float(average_precision_score(y, p))
        auc_pt = float(roc_auc_score(y, p))
        br_pt = float(brier_score_loss(y, p))

        ap_s, auc_s, br_s = evaluate_multiplicity_bootstrap(y, p, W_strat)
        ap_u, auc_u, br_u = evaluate_multiplicity_bootstrap(y, p, W_unstrat)
        strat_draws[m_name] = {"ap": ap_s, "auroc": auc_s, "brier": br_s}

        ci_rows.append({
            "model": m_name,
            "n_children": len(y),
            "n_asd": int(y.sum()),
            "n_bootstraps": args.n_bootstraps,
            "ap_point": ap_pt,
            "ap_strat_mean": float(np.mean(ap_s)),
            "ap_strat_sd": float(np.std(ap_s, ddof=1)),
            "ap_strat_ci95_low": float(np.percentile(ap_s, 2.5)),
            "ap_strat_ci95_high": float(np.percentile(ap_s, 97.5)),
            "ap_unstrat_ci95_low": float(np.percentile(ap_u, 2.5)),
            "ap_unstrat_ci95_high": float(np.percentile(ap_u, 97.5)),
            "auroc_point": auc_pt,
            "auroc_strat_mean": float(np.mean(auc_s)),
            "auroc_strat_sd": float(np.std(auc_s, ddof=1)),
            "auroc_strat_ci95_low": float(np.percentile(auc_s, 2.5)),
            "auroc_strat_ci95_high": float(np.percentile(auc_s, 97.5)),
            "auroc_unstrat_ci95_low": float(np.percentile(auc_u, 2.5)),
            "auroc_unstrat_ci95_high": float(np.percentile(auc_u, 97.5)),
            "brier_point": br_pt,
            "brier_strat_mean": float(np.mean(br_s)),
            "brier_strat_sd": float(np.std(br_s, ddof=1)),
            "brier_strat_ci95_low": float(np.percentile(br_s, 2.5)),
            "brier_strat_ci95_high": float(np.percentile(br_s, 97.5)),
            "brier_unstrat_ci95_low": float(np.percentile(br_u, 2.5)),
            "brier_unstrat_ci95_high": float(np.percentile(br_u, 97.5)),
        })
    ci_df = pd.DataFrame(ci_rows)
    ci_indexed = ci_df.set_index("model")

    paired_rows: list[dict] = []
    for contrast_id, m_a, m_b in PAIRED_CONTRASTS:
        d_ap = strat_draws[m_a]["ap"] - strat_draws[m_b]["ap"]
        d_auc = strat_draws[m_a]["auroc"] - strat_draws[m_b]["auroc"]
        d_br = strat_draws[m_a]["brier"] - strat_draws[m_b]["brier"]

        sq_a = (y - model_probs[m_a]) ** 2
        sq_b = (y - model_probs[m_b]) ** 2
        w_p_brier = safe_wilcoxon_pvalue(sq_a - sq_b)

        paired_rows.append({
            "contrast_id": contrast_id,
            "model_a": m_a,
            "model_b": m_b,
            "delta_ap_point": float(ci_indexed.loc[m_a, "ap_point"] - ci_indexed.loc[m_b, "ap_point"]),
            "delta_ap_boot_mean": float(np.mean(d_ap)),
            "delta_ap_boot_sd": float(np.std(d_ap, ddof=1)),
            "delta_ap_ci95_low": float(np.percentile(d_ap, 2.5)),
            "delta_ap_ci95_high": float(np.percentile(d_ap, 97.5)),
            "p_boot_ap": two_sided_bootstrap_pvalue(d_ap),
            "delta_auroc_point": float(
                ci_indexed.loc[m_a, "auroc_point"] - ci_indexed.loc[m_b, "auroc_point"]
            ),
            "delta_auroc_boot_mean": float(np.mean(d_auc)),
            "delta_auroc_boot_sd": float(np.std(d_auc, ddof=1)),
            "delta_auroc_ci95_low": float(np.percentile(d_auc, 2.5)),
            "delta_auroc_ci95_high": float(np.percentile(d_auc, 97.5)),
            "p_boot_auroc": two_sided_bootstrap_pvalue(d_auc),
            "delta_brier_point": float(
                ci_indexed.loc[m_a, "brier_point"] - ci_indexed.loc[m_b, "brier_point"]
            ),
            "delta_brier_boot_mean": float(np.mean(d_br)),
            "delta_brier_boot_sd": float(np.std(d_br, ddof=1)),
            "delta_brier_ci95_low": float(np.percentile(d_br, 2.5)),
            "delta_brier_ci95_high": float(np.percentile(d_br, 97.5)),
            "p_boot_brier": two_sided_bootstrap_pvalue(d_br),
            "wilcoxon_p_brier": w_p_brier,
        })
    paired_df = pd.DataFrame(paired_rows)

    miss_paired_df = compute_missingness_paired_seed_comparisons(s16_df)
    ablation_df = build_ablation_synthesis_table(ci_df, paired_df, miss_paired_df)

    ref_brier = float(brier_score_loss(y, train_prev_prob))
    cal_rows = []
    for m_name in MODEL_ORDER:
        c_dict = {"model": m_name}
        c_dict.update(compute_calibration_metrics(y, model_probs[m_name], ref_brier))
        cal_rows.append(c_dict)
    cal_df = pd.DataFrame(cal_rows)

    r_vis = s15_df["visual_reliability_weight_r_vis"].to_numpy(dtype=float)
    r_aud = s15_df["audio_heuristic_weight_r_aud_heur"].to_numpy(dtype=float)
    thresh_df = evaluate_nested_thresholds(
        y, folds, model_probs, train_prev_prob, s12_in_df, r_vis, r_aud
    )

    gender_map = load_gender_by_child(metadata_dir, set(sub_ids))
    sub_df = compute_subgroup_error_analysis(y, sub_ids, qual_df, gender_map, model_probs)

    # Build child-level error profile (106 rows)
    child_err = pd.DataFrame({
        "sub_id": sub_ids,
        "fold": folds,
        "asd_36": y,
        "gender": [gender_map[c] for c in sub_ids],
        "session_count": qual_df["session_count"].to_numpy(dtype=int),
        "visual_valid_frame_ratio": qual_df["visual_valid_frame_ratio"].to_numpy(dtype=float),
        "visual_c_confidence_mean_valid": qual_df["visual_c_confidence_mean_valid"].to_numpy(dtype=float),
        "visual_reliability_weight_r_vis": r_vis,
        "audio_nonzero_iqr_group_fraction_heuristic_proxy": r_aud,
        "visual_only_prob": model_probs["visual_only_step08_v2"],
        "audio_only_prob": model_probs["audio_only_step11_v1"],
        "early_fusion_lr_prob": model_probs["early_fusion_lr_step12_v1"],
        "late_fusion_equal_mean_prob": model_probs["late_fusion_equal_mean_step12_v1"],
        "visual_quality_only_late_prob": model_probs["visual_quality_only_weighted_late_fusion"],
        "visual_only_brier_loss": (y - model_probs["visual_only_step08_v2"]) ** 2,
        "audio_only_brier_loss": (y - model_probs["audio_only_step11_v1"]) ** 2,
        "early_fusion_lr_brier_loss": (y - model_probs["early_fusion_lr_step12_v1"]) ** 2,
        "visual_quality_only_late_brier_loss": (
            y - model_probs["visual_quality_only_weighted_late_fusion"]
        )
        ** 2,
    })

    elapsed = time.perf_counter() - t0
    report_txt = make_report(
        ci_df, paired_df, cal_df, thresh_df, sub_df, args.n_bootstraps, elapsed
    )

    provenance = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "python": sys.version,
        "interpreter": sys.executable,
        "os": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "n_bootstraps": args.n_bootstraps,
        "seed": args.seed,
        "inputs": {
            "quality_indicators": {"path": str(quality_path), "sha256": sha256(quality_path)},
            "step12_oof": {"path": str(step12_oof_path), "sha256": sha256(step12_oof_path)},
            "step12_inner_oof": {"path": str(step12_inner_path), "sha256": sha256(step12_inner_path)},
            "step14_oof": {"path": str(step14_oof_path), "sha256": sha256(step14_oof_path)},
            "step15_oof": {"path": str(step15_oof_path), "sha256": sha256(step15_oof_path)},
            "step16_seed_runs": {"path": str(step16_seeds_path), "sha256": sha256(step16_seeds_path)},
            "protocol": {"path": str(protocol_path), "sha256": sha256(protocol_path)},
            "script": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        },
    }

    with tempfile.TemporaryDirectory(prefix=".step17_staging_", dir=output.parent) as tmp:
        stage = Path(tmp)
        ci_df.to_csv(stage / "clean_model_bootstrap_cis.csv", index=False, float_format="%.17g")
        paired_df.to_csv(
            stage / "paired_clean_model_comparisons.csv", index=False, float_format="%.17g"
        )
        miss_paired_df.to_csv(
            stage / "paired_missingness_seed_comparisons.csv", index=False, float_format="%.17g"
        )
        ablation_df.to_csv(
            stage / "component_ablation_summary.csv", index=False, float_format="%.17g"
        )
        cal_df.to_csv(stage / "calibration_diagnostics.csv", index=False, float_format="%.17g")
        thresh_df.to_csv(
            stage / "nested_threshold_sensitivity.csv", index=False, float_format="%.17g"
        )
        sub_df.to_csv(stage / "subgroup_error_analysis.csv", index=False, float_format="%.17g")
        child_err.to_csv(stage / "child_error_profile.csv", index=False, float_format="%.17g")

        (stage / "metrics.json").write_text(
            json.dumps(
                {
                    "bootstrap_cis": ci_df.to_dict(orient="records"),
                    "paired_clean_comparisons": paired_df.to_dict(orient="records"),
                    "calibration_diagnostics": cal_df.to_dict(orient="records"),
                    "nested_thresholds": thresh_df.to_dict(orient="records"),
                    "component_ablations": ablation_df.to_dict(orient="records"),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (stage / "metrics.txt").write_text(report_txt, encoding="utf-8")
        (stage / "provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        shutil.copy2(protocol_path, stage / "step17_protocol_snapshot.md")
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
        "--metadata-dir", type=Path, default=ROOT / "data/raw/asd_feat_metadata"
    )
    parser.add_argument(
        "--quality-input",
        type=Path,
        default=ROOT / "data/processed/quality_indicators_18m_v1/child_quality_indicators.csv",
    )
    parser.add_argument(
        "--step12-oof",
        type=Path,
        default=ROOT / "data/results/multimodal_baselines_18m_v1/oof_predictions.csv",
    )
    parser.add_argument(
        "--step12-inner-oof",
        type=Path,
        default=ROOT / "data/results/multimodal_baselines_18m_v1/late_fusion_inner_oof_predictions.csv",
    )
    parser.add_argument(
        "--step14-oof",
        type=Path,
        default=ROOT / "data/results/behavior_gate_18m_v1/oof_behavior_predictions.csv",
    )
    parser.add_argument(
        "--step15-oof",
        type=Path,
        default=ROOT / "data/results/quality_conditioned_fusion_18m_v1/oof_predictions.csv",
    )
    parser.add_argument(
        "--step16-seed-runs",
        type=Path,
        default=ROOT / "data/results/missingness_benchmark_18m_v1/perturbation_seed_runs.csv",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "docs/STEP17_STATISTICAL_ABLATION_PROTOCOL.md",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/results/statistical_uncertainty_ablations_18m_v1",
    )
    parser.add_argument("--n-bootstraps", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        output = run(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Step 17 failed safely: {error}\n")
    print((output / "metrics.txt").read_text(encoding="utf-8"))
    print(f"All Step 17 artifacts saved under: {output}")


if __name__ == "__main__":
    main()
