#!/usr/bin/env python3
"""Step 18: generate publication-grade figures and summary tables from saved OOF/benchmark artifacts.

Reads only the saved, hash-verified CSV outputs from Steps 12, 13, 15, 16, and
17 on the locked 106-child (20 ASD / 86 Not ASD) fivefold cohort and generates
five multi-panel figures (both 300-DPI PNG and vector PDF) plus a manuscript
table digest in `data/results/publication_figures_18m_v1/`:
  - fig1_clean_pr_and_roc_curves.{png,pdf}
  - fig2_bootstrap_confidence_intervals.{png,pdf}
  - fig3_missingness_degradation_curves.{png,pdf}
  - fig4_calibration_and_confusion_matrices.{png,pdf}
  - fig5_subgroup_quality_and_partner_profiles.{png,pdf}

Uses classic academic publication typography and solid continuous lines for all
model series (reserving a thin gray dashed line strictly for theoretical
reference baselines). Never refits any model or modifies existing input files.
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

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "asd_thesis_mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CHILDREN = 106
EXPECTED_ASD = 20
EXPECTED_SESSIONS = 270
DPI = 300

# Classic academic publication matplotlib rcParams
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "axes.labelcolor": "#111111",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CCCCCC",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# High-contrast, colorblind-safe publication palette
PALETTE = {
    "visual_only_step08_v2": "#1F4E79",
    "visual_only_lr": "#1F4E79",
    "audio_only_step11_v1": "#C55A11",
    "audio_only_lr": "#C55A11",
    "early_fusion_lr_step12_v1": "#7030A0",
    "early_fusion_lr": "#7030A0",
    "early_fusion_masked_lr_step12_v1": "#BF9000",
    "early_fusion_masked_lr": "#BF9000",
    "late_fusion_equal_mean_step12_v1": "#2E75B6",
    "late_fusion_equal_mean": "#2E75B6",
    "quality_weighted_late_fusion": "#008080",
    "visual_quality_only_weighted_late_fusion": "#1B7837",
    "late_fusion_stacked_lr_step12_v1": "#7F7F7F",
    "quality_augmented_early_fusion_lr": "#882255",
    "behavior_proxy_augmented_fusion_lr": "#8C6D31",
    "oof_train_prevalence_reference": "#444444",
}

DISPLAY_NAMES = {
    "oof_train_prevalence_reference": "OOF Train-Prevalence Ref",
    "visual_only_step08_v2": "Visual-Only LR (Step 8)",
    "audio_only_step11_v1": "Audio-Only LR (Step 11)",
    "early_fusion_lr_step12_v1": "Early Fusion LR (Step 12)",
    "early_fusion_masked_lr_step12_v1": "Early Fusion + Masks LR (Step 12)",
    "late_fusion_stacked_lr_step12_v1": "Stacked Late Fusion LR (Step 12)",
    "late_fusion_equal_mean_step12_v1": "Equal-Weight Late Fusion (Step 12)",
    "quality_weighted_late_fusion": "Vis+Audio-Proxy Weighted Late (Step 15)",
    "visual_quality_only_weighted_late_fusion": "Vis-Quality-Only Weighted Late (Step 15)",
    "quality_augmented_early_fusion_lr": "Quality-Augmented Early LR (Step 15)",
    "behavior_proxy_augmented_fusion_lr": "Behavior-Proxy Augmented Fusion (Step 15)",
    "early_fusion_lr": "Early Fusion LR (Naive)",
    "early_fusion_masked_lr": "Early Fusion + Masks LR",
    "late_fusion_equal_mean": "Equal-Weight Late Fusion",
}


def die(message: str) -> None:
    raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def style_axis(ax, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("both", "x", "y"):
        ax.grid(True, axis=grid_axis, color="#E0E0E0", linestyle="-", linewidth=0.6, alpha=0.8)


def save_figure_pair(fig, stage_dir: Path, stem: str, description: str) -> list[dict]:
    png_path = stage_dir / f"{stem}.png"
    pdf_path = stage_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [
        {
            "figure_id": stem,
            "format": "png",
            "filename": png_path.name,
            "bytes": int(png_path.stat().st_size),
            "sha256": sha256(png_path),
            "description": description,
        },
        {
            "figure_id": stem,
            "format": "pdf",
            "filename": pdf_path.name,
            "bytes": int(pdf_path.stat().st_size),
            "sha256": sha256(pdf_path),
            "description": description,
        },
    ]


def plot_fig1_pr_and_roc(
    y: np.ndarray, probs: dict[str, np.ndarray], stage_dir: Path
) -> list[dict]:
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    # All model curves use solid continuous lines ('-') with distinct colors & subtle markers
    curve_models = (
        ("visual_only_step08_v2", 1.7, "s", 16),
        ("audio_only_step11_v1", 1.7, "^", 18),
        ("early_fusion_lr_step12_v1", 1.7, "D", 17),
        ("late_fusion_equal_mean_step12_v1", 1.8, "v", 19),
        ("visual_quality_only_weighted_late_fusion", 2.4, "o", 15),
    )
    prevalence = float(np.mean(y))
    ax_pr.axhline(
        prevalence,
        color="#666666",
        linestyle="--",
        linewidth=1.1,
        label=f"Prevalence Baseline (AP = {prevalence:.4f})",
    )
    ax_roc.plot(
        [0, 1],
        [0, 1],
        color="#666666",
        linestyle="--",
        linewidth=1.1,
        label="Chance Baseline (AUROC = 0.5000)",
    )

    for m_key, lw, marker, mark_step in curve_models:
        p = probs[m_key]
        ap = float(average_precision_score(y, p))
        auroc = float(roc_auc_score(y, p))
        prec, rec, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        color = PALETTE[m_key]
        label_base = DISPLAY_NAMES[m_key]
        # Continuous solid line connection across operating thresholds
        ax_pr.plot(
            rec,
            prec,
            color=color,
            linestyle="-",
            linewidth=lw,
            marker=marker,
            markevery=max(1, len(rec) // mark_step),
            markersize=4.2,
            label=f"{label_base} (AP = {ap:.4f})",
        )
        ax_roc.plot(
            fpr,
            tpr,
            color=color,
            linestyle="-",
            linewidth=lw,
            marker=marker,
            markevery=max(1, len(fpr) // 10),
            markersize=4.2,
            label=f"{label_base} (AUROC = {auroc:.4f})",
        )

    style_axis(ax_pr, "both")
    ax_pr.set_title("(a) Precision-Recall Curves (Pooled Out-of-Fold, N = 106)", fontsize=11, fontweight="bold", pad=8)
    ax_pr.set_xlabel("Recall (Sensitivity)", fontsize=10)
    ax_pr.set_ylabel("Precision (Positive Predictive Value)", fontsize=10)
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.legend(loc="upper right", fontsize=8.3)

    style_axis(ax_roc, "both")
    ax_roc.set_title("(b) ROC Curves (Pooled Out-of-Fold, N = 106)", fontsize=11, fontweight="bold", pad=8)
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10)
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.legend(loc="lower right", fontsize=8.3)

    fig.subplots_adjust(wspace=0.22)
    return save_figure_pair(
        fig,
        stage_dir,
        "fig1_clean_pr_and_roc_curves",
        "Pooled out-of-fold Precision-Recall and ROC curves on the 106-child clean cohort.",
    )


def plot_fig2_bootstrap_cis(ci_df: pd.DataFrame, stage_dir: Path) -> list[dict]:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.2), sharey=True)
    df_plot = ci_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    labels = [DISPLAY_NAMES.get(m, m) for m in df_plot["model"]]

    brier_ref = float(
        df_plot.loc[df_plot["model"] == "oof_train_prevalence_reference", "brier_point"].iloc[0]
    )
    specs = (
        ("ap", "(a) Average Precision (AP)", 20.0 / 106.0, "Prevalence (0.1887)", "AP (95% Stratified Bootstrap CI)"),
        ("auroc", "(b) Area Under ROC Curve (AUROC)", 0.50, "Chance (0.5000)", "AUROC (95% Stratified Bootstrap CI)"),
        ("brier", "(c) Brier Score (Lower is Better)", brier_ref, f"OOF Prev. Ref ({brier_ref:.4f})", "Brier Score (95% Stratified Bootstrap CI)"),
    )

    for ax, (metric, title, ref_val, ref_label, xlabel) in zip(axes, specs):
        pt = df_plot[f"{metric}_point"].to_numpy(float)
        lo = df_plot[f"{metric}_strat_ci95_low"].to_numpy(float)
        hi = df_plot[f"{metric}_strat_ci95_high"].to_numpy(float)
        ax.axvline(ref_val, color="#666666", linestyle="--", linewidth=1.1, label=ref_label)
        for i, m_key in enumerate(df_plot["model"]):
            c = PALETTE.get(m_key, "#333333")
            ax.errorbar(
                pt[i],
                y_pos[i],
                xerr=[[pt[i] - lo[i]], [hi[i] - pt[i]]],
                fmt="o",
                color=c,
                ecolor=c,
                elinewidth=1.8,
                capsize=3.5,
                markersize=5.2,
            )
        style_axis(ax, "x")
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.legend(loc="lower right", fontsize=8.0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9.2)
    fig.subplots_adjust(wspace=0.10)
    return save_figure_pair(
        fig,
        stage_dir,
        "fig2_bootstrap_confidence_intervals",
        "Child-level stratified bootstrap 95% confidence intervals (B=10,000) for AP, AUROC, and Brier.",
    )


def plot_fig3_missingness_curves(
    clean_df: pd.DataFrame, summary_df: pd.DataFrame, stage_dir: Path
) -> list[dict]:
    fig, axes = plt.subplots(2, 4, figsize=(15.6, 7.2), sharex=True)
    scenarios = (
        ("audio_missing", "(a) Audio Modality Removal"),
        ("visual_missing", "(b) Visual Modality Removal"),
        ("joint_independent_missing", "(c) Joint Independent Removal"),
        ("modality_quality_degradation", "(d) Feature Noise & Attenuation"),
    )
    # All model lines are solid ('-') with distinct markers and small horizontal jitter for error bars
    plot_models = (
        ("early_fusion_lr", "s", -0.004),
        ("early_fusion_masked_lr", "^", -0.002),
        ("late_fusion_equal_mean", "D", 0.000),
        ("quality_weighted_late_fusion", "v", 0.002),
        ("visual_quality_only_weighted_late_fusion", "o", 0.004),
    )
    clean_by_m = clean_df.set_index("model")
    sub_reg = summary_df[summary_df["regime"] == "matched_train_test_perturbation"]

    for col_idx, (scen_key, scen_title) in enumerate(scenarios):
        ax_ap = axes[0, col_idx]
        ax_br = axes[1, col_idx]
        scen_df = sub_reg[sub_reg["scenario"] == scen_key]

        ax_ap.axhline(20.0 / 106.0, color="#777777", linestyle="--", linewidth=0.9)
        for m_key, marker, x_off in plot_models:
            m_df = scen_df[scen_df["model"] == m_key].sort_values("corruption_rate")
            rates = np.r_[0.0, m_df["corruption_rate"].to_numpy(float)]
            rates_j = rates + np.r_[0.0, np.repeat(x_off, len(m_df))]
            n_seeds = m_df["n_seeds"].to_numpy(float)

            c_row = clean_by_m.loc[m_key]
            ap_means = np.r_[float(c_row["ap_assessable"]), m_df["ap_mean"].to_numpy(float)]
            ap_ses = np.r_[0.0, m_df["ap_sd"].to_numpy(float) / np.sqrt(n_seeds)]

            br_means = np.r_[float(c_row["brier_assessable"]), m_df["brier_mean"].to_numpy(float)]
            br_ses = np.r_[0.0, m_df["brier_sd"].to_numpy(float) / np.sqrt(n_seeds)]

            color = PALETTE[m_key]
            lbl = DISPLAY_NAMES.get(m_key, m_key)
            lw = 2.1 if m_key == "visual_quality_only_weighted_late_fusion" else 1.5

            ax_ap.errorbar(
                rates_j,
                ap_means,
                yerr=ap_ses,
                linestyle="-",
                marker=marker,
                color=color,
                linewidth=lw,
                elinewidth=0.9,
                capsize=2.2,
                markersize=4.6,
                label=lbl,
            )
            ax_br.errorbar(
                rates_j,
                br_means,
                yerr=br_ses,
                linestyle="-",
                marker=marker,
                color=color,
                linewidth=lw,
                elinewidth=0.9,
                capsize=2.2,
                markersize=4.6,
                label=lbl,
            )

        style_axis(ax_ap, "both")
        style_axis(ax_br, "both")
        ax_ap.set_title(scen_title, fontsize=10.2, fontweight="bold", pad=6)
        ax_ap.set_ylim(0.165, 0.255)
        ax_br.set_ylim(0.150, 0.198)
        ax_br.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax_br.set_xlabel("Corruption Rate p", fontsize=9.5)
        if col_idx == 0:
            ax_ap.set_ylabel("Assessable Cohort AP\n(Mean +/- 1 SE, 20 Seeds)", fontsize=9.5)
            ax_br.set_ylabel("Assessable Cohort Brier\n(Mean +/- 1 SE, Lower Better)", fontsize=9.5)

        if scen_key == "joint_independent_missing":
            ax_br.text(
                0.03,
                0.90,
                "Abstains when both missing:\n9.1/106 (p=0.3), 26.2/106 (p=0.5)",
                transform=ax_br.transAxes,
                fontsize=7.8,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8F8F8", "edgecolor": "#CCCCCC"},
            )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=5,
        fontsize=8.5,
        frameon=True,
    )
    fig.subplots_adjust(hspace=0.18, wspace=0.20, top=0.90)
    return save_figure_pair(
        fig,
        stage_dir,
        "fig3_missingness_degradation_curves",
        "AP and Brier degradation curves (mean +/- 1 SE across 20 seeds) across four missingness/corruption scenarios.",
    )


def plot_fig4_calibration_and_confusion(
    y: np.ndarray,
    probs: dict[str, np.ndarray],
    cal_df: pd.DataFrame,
    thresh_df: pd.DataFrame,
    stage_dir: Path,
) -> list[dict]:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))
    ax_cal, ax_cm1, ax_cm2 = axes

    cal_indexed = cal_df.set_index("model")
    # All model reliability curves use continuous solid lines ('-') with distinct markers
    cal_models = (
        ("early_fusion_lr_step12_v1", "s", 1.6),
        ("visual_only_step08_v2", "^", 1.6),
        ("audio_only_step11_v1", "D", 1.6),
        ("visual_quality_only_weighted_late_fusion", "o", 2.2),
    )
    ax_cal.plot(
        [0, 0.65],
        [0, 0.65],
        color="#666666",
        linestyle="--",
        linewidth=1.1,
        label="Ideal Calibration (y = x)",
    )
    for m_key, marker, lw in cal_models:
        p = probs[m_key]
        order = np.argsort(p, kind="mergesort")
        bins = np.array_split(order, 5)
        mean_p = [float(np.mean(p[b])) for b in bins]
        obs_y = [float(np.mean(y[b])) for b in bins]
        ece = float(cal_indexed.loc[m_key, "ece_5bin_quantile"])
        brier = float(cal_indexed.loc[m_key, "brier"])
        short_lbl = DISPLAY_NAMES[m_key].split(" (Step")[0]
        ax_cal.plot(
            mean_p,
            obs_y,
            linestyle="-",
            marker=marker,
            color=PALETTE[m_key],
            linewidth=lw,
            markersize=5.2,
            label=f"{short_lbl} (Brier={brier:.4f}, ECE={ece:.4f})",
        )
    style_axis(ax_cal, "both")
    ax_cal.set_title("(a) 5-Bin Quantile Reliability Diagram", fontsize=10.5, fontweight="bold", pad=8)
    ax_cal.set_xlabel("Mean Predicted ASD Probability (Quantile Bin)", fontsize=9.5)
    ax_cal.set_ylabel("Observed ASD Fraction (Quantile Bin)", fontsize=9.5)
    ax_cal.set_xlim(0.0, 0.62)
    ax_cal.set_ylim(0.0, 0.62)
    ax_cal.legend(loc="upper left", fontsize=7.6)

    vq_sub = thresh_df[thresh_df["model"] == "visual_quality_only_weighted_late_fusion"].set_index("threshold_rule")
    for ax, rule_key, panel_title in (
        (ax_cm1, "fixed_pilot_0.5", "(b) Vis-Quality Late Fusion @ Fixed 0.5\n(Sens = 0.00, Spec = 1.00, MCC = 0.00)"),
        (
            ax_cm2,
            "nested_train_prevalence_cutoff",
            "(c) Vis-Quality Late Fusion @ Train Prev (~0.189)\n(Sens = 0.50, Spec = 0.55, F1 = 0.29, MCC = +0.04)",
        ),
    ):
        r = vq_sub.loc[rule_key]
        mat = np.array([[int(r["tn"]), int(r["fp"])], [int(r["fn"]), int(r["tp"])]], dtype=int)
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=86)
        for i in range(2):
            for j in range(2):
                val = mat[i, j]
                txt_color = "white" if val > 45 else "#111111"
                tag = ("TN", "FP", "FN", "TP")[i * 2 + j]
                ax.text(j, i, f"{tag}\n{val}", ha="center", va="center", fontsize=11, fontweight="bold", color=txt_color)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred Not ASD (0)", "Pred ASD (1)"], fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Actual Not ASD (0)", "Actual ASD (1)"], fontsize=9)
        ax.set_title(panel_title, fontsize=10.0, fontweight="bold", pad=8)

    fig.subplots_adjust(wspace=0.42)
    return save_figure_pair(
        fig,
        stage_dir,
        "fig4_calibration_and_confusion_matrices",
        "5-bin quantile calibration reliability diagram and confusion matrices at fixed 0.5 vs nested training-prevalence cutoffs.",
    )


def plot_fig5_subgroups_and_quality(
    sub_df: pd.DataFrame, rec_q_df: pd.DataFrame, stage_dir: Path
) -> list[dict]:
    fig, (ax_sub, ax_part, ax_len) = plt.subplots(1, 3, figsize=(15.4, 4.9))

    # Panel A: Subgroup AP and AUROC for visual_quality_only_weighted_late_fusion
    vq_sub = sub_df[
        (sub_df["model"] == "visual_quality_only_weighted_late_fusion")
        & (
            sub_df["subgroup_level"].isin([
                "full_cohort",
                "below_median_r_vis",
                "at_or_above_median_r_vis",
                "any_zero_iqr_group",
                "all_positive_iqr_groups",
                "2_sessions",
                "3_sessions",
            ])
        )
    ].copy()
    label_map = {
        "full_cohort": "All Children (n = 106)",
        "below_median_r_vis": "Low Vis Quality r_vis < Med (n = 53)",
        "at_or_above_median_r_vis": "High Vis Quality r_vis >= Med (n = 53)",
        "any_zero_iqr_group": "Audio Any Zero-IQR Group (n = 20)",
        "all_positive_iqr_groups": "Audio All Pos-IQR Groups (n = 86)",
        "2_sessions": "2 Partner Sessions (n = 30)",
        "3_sessions": "3 Partner Sessions (n = 67)",
    }
    vq_sub["display"] = [label_map[k] for k in vq_sub["subgroup_level"]]
    y_idx = np.arange(len(vq_sub))
    height = 0.36
    ax_sub.barh(
        y_idx + height / 2,
        vq_sub["ap"].to_numpy(float),
        height=height,
        color="#1B7837",
        edgecolor="#111111",
        linewidth=0.5,
        label="Average Precision (AP)",
    )
    ax_sub.barh(
        y_idx - height / 2,
        vq_sub["auroc"].to_numpy(float),
        height=height,
        color="#1F4E79",
        edgecolor="#111111",
        linewidth=0.5,
        label="AUROC",
    )
    ax_sub.axvline(20.0 / 106.0, color="#1B7837", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_sub.axvline(0.50, color="#1F4E79", linestyle="--", linewidth=1.0, alpha=0.8)
    style_axis(ax_sub, "x")
    ax_sub.set_yticks(y_idx)
    ax_sub.set_yticklabels(vq_sub["display"], fontsize=8.6)
    ax_sub.set_xlim(0.0, 0.72)
    ax_sub.set_xlabel("Metric Value", fontsize=9.5)
    ax_sub.set_title("(a) Subgroup Performance\n(Vis-Quality Late Fusion)", fontsize=10.2, fontweight="bold", pad=8)
    ax_sub.legend(loc="lower right", fontsize=8.0)

    # Panel B: Partner visual quality distributions across 270 sessions
    partners = ["Examiner", "Parent1", "Parent2"]
    x_p = np.arange(len(partners))
    w = 0.25
    for offset, col, lbl, clr in (
        (-w, "visual_valid_frame_ratio", "Valid Frame Ratio (valid==1)", "#1F4E79"),
        (0.0, "visual_c_success_rate_valid", "OpenFace C_success (valid==1)", "#1B7837"),
        (w, "visual_c_confidence_mean_valid", "OpenFace C_confidence (valid==1)", "#C55A11"),
    ):
        means = [float(rec_q_df[rec_q_df["partner"] == p][col].mean()) for p in partners]
        ses = [
            float(rec_q_df[rec_q_df["partner"] == p][col].std(ddof=1) / np.sqrt(len(rec_q_df[rec_q_df["partner"] == p])))
            for p in partners
        ]
        ax_part.bar(
            x_p + offset,
            means,
            width=w,
            yerr=ses,
            capsize=3,
            color=clr,
            edgecolor="#111111",
            linewidth=0.5,
            label=lbl,
            alpha=0.92,
        )
    style_axis(ax_part, "y")
    ax_part.set_xticks(x_p)
    ax_part.set_xticklabels(["Examiner (n=92)", "Parent1 (n=103)", "Parent2 (n=75)"], fontsize=8.8)
    ax_part.set_ylim(0.0, 1.05)
    ax_part.set_ylabel("Mean Indicator Value (+/- 1 SE)", fontsize=9.5)
    ax_part.set_title("(b) Source-Documented Visual Quality\nAcross Interaction Partners", fontsize=10.2, fontweight="bold", pad=8)
    ax_part.legend(loc="lower right", fontsize=7.8)

    # Panel C: Cross-modality T / F_total vs T / F_valid ratio distributions (270 recordings)
    ratio_total = (rec_q_df["audio_time_columns"] / rec_q_df["visual_total_frames"]).to_numpy(float)
    ratio_valid = (rec_q_df["audio_time_columns"] / rec_q_df["visual_valid_frames"]).to_numpy(float)
    bp = ax_len.boxplot(
        [ratio_total, ratio_valid],
        tick_labels=["T / Total Frames (F)\n(SD = 0.6069)", "T / Valid Frames (valid==1)\n(Med = 6.6693, SD = 0.0382)"],
        widths=0.42,
        patch_artist=True,
    )
    for patch, clr in zip(bp["boxes"], ("#7030A0", "#2E75B6")):
        patch.set_facecolor(clr)
        patch.set_alpha(0.78)
    ax_len.axhline(200.0 / 30.0, color="#555555", linestyle="--", linewidth=1.1, label="200 Hz / 30 fps = 6.6667")
    style_axis(ax_len, "y")
    ax_len.set_ylabel("Audio Mel Columns per Video Frame", fontsize=9.5)
    ax_len.set_title("(c) Audio-to-Visual Length Ratio\n(270 Recording Sessions)", fontsize=10.2, fontweight="bold", pad=8)
    ax_len.legend(loc="lower right", fontsize=8.0)

    fig.subplots_adjust(wspace=0.34)
    return save_figure_pair(
        fig,
        stage_dir,
        "fig5_subgroup_quality_and_partner_profiles",
        "Subgroup performance by quality/completeness, partner quality profiles, and T/F_valid length correspondence.",
    )


def build_manuscript_tables_markdown(
    ci_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    figure_rows: list[dict],
) -> str:
    cal_idx = cal_df.set_index("model")
    lines = [
        "# Step 18 Manuscript Summary Tables and Figure Manifest",
        "",
        "Generated automatically from hash-verified Step 12–17 artifacts (`src/18_generate_publication_figures.py`).",
        "",
        "## Table 1: Clean-Cohort Out-of-Fold Performance, Child-Level Bootstrap 95% CIs ($B=10{,}000$), and Calibration ($N=106$, `20 ASD`, `86 Not ASD`)",
        "",
        "| Model | Pooled AP `[Strat 95% CI]` | Pooled AUROC `[Strat 95% CI]` | Pooled Brier `[Strat 95% CI]` | 5-Bin ECE | 5-Bin MCE | Cal. Slope |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for _, r in ci_df.iterrows():
        m = str(r["model"])
        c = cal_idx.loc[m]
        lines.append(
            f"| `{m}` | `{r['ap_point']:.4f} [{r['ap_strat_ci95_low']:.4f}, {r['ap_strat_ci95_high']:.4f}]` | "
            f"`{r['auroc_point']:.4f} [{r['auroc_strat_ci95_low']:.4f}, {r['auroc_strat_ci95_high']:.4f}]` | "
            f"`{r['brier_point']:.4f} [{r['brier_strat_ci95_low']:.4f}, {r['brier_strat_ci95_high']:.4f}]` | "
            f"`{c['ece_5bin_quantile']:.4f}` | `{c['mce_5bin_quantile']:.4f}` | `{c['calibration_slope']:+.4f}` |"
        )

    lines += [
        "",
        "## Table 2: Paired Child-Level Model Contrasts ($B=10{,}000$ Stratified Bootstrap & Wilcoxon Signed-Rank Test)",
        "",
        "| Contrast | $\\Delta\\text{AP}$ `[95% CI]` ($p_{\\text{boot}}$) | $\\Delta\\text{AUROC}$ `[95% CI]` | $\\Delta\\text{Brier}$ `[95% CI]` ($p_{\\text{Wilcoxon}}$) |",
        "|---|---|---|---|",
    ]
    for _, r in paired_df.iterrows():
        lines.append(
            f"| `{r['contrast_id']}` | `{r['delta_ap_point']:+.4f} [{r['delta_ap_ci95_low']:+.4f}, {r['delta_ap_ci95_high']:+.4f}]` (`{r['p_boot_ap']:.4f}`) | "
            f"`{r['delta_auroc_point']:+.4f} [{r['delta_auroc_ci95_low']:+.4f}, {r['delta_auroc_ci95_high']:.4f}]` | "
            f"`{r['delta_brier_point']:+.4f} [{r['delta_brier_ci95_low']:+.4f}, {r['delta_brier_ci95_high']:+.4f}]` (`{r['wilcoxon_p_brier']:.4f}`) |"
        )

    lines += [
        "",
        "## Table 3: Six-Dimension Component Ablation Synthesis",
        "",
        "| Dimension | Variants Compared | Paired Finding | Scientific Conclusion |",
        "|---|---|---|---|",
    ]
    for _, r in ablation_df.iterrows():
        lines.append(
            f"| `{r['ablation_dimension']}` | {r['variants_compared']} | {r['paired_effect_and_uncertainty']} | {r['scientific_conclusion']} |"
        )

    lines += [
        "",
        "## Publication Figure Manifest",
        "",
        "| Figure ID | Format | Filename | Size (Bytes) | Description |",
        "|---|---|---|---:|---|",
    ]
    for f_row in figure_rows:
        lines.append(
            f"| `{f_row['figure_id']}` | `{f_row['format']}` | `{f_row['filename']}` | {f_row['bytes']} | {f_row['description']} |"
        )

    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> Path:
    t0 = time.perf_counter()
    rec_q_path = args.recording_quality.resolve()
    step12_oof_path = args.step12_oof.resolve()
    step15_oof_path = args.step15_oof.resolve()
    step16_clean_path = args.step16_clean.resolve()
    step16_summary_path = args.step16_summary.resolve()
    step17_dir = args.step17_dir.resolve()
    protocol_path = args.protocol.resolve()
    output = args.output_dir.resolve()
    overwrite = bool(getattr(args, "overwrite", False))

    req_files = [
        rec_q_path,
        step12_oof_path,
        step15_oof_path,
        step16_clean_path,
        step16_summary_path,
        step17_dir / "clean_model_bootstrap_cis.csv",
        step17_dir / "paired_clean_model_comparisons.csv",
        step17_dir / "component_ablation_summary.csv",
        step17_dir / "calibration_diagnostics.csv",
        step17_dir / "nested_threshold_sensitivity.csv",
        step17_dir / "subgroup_error_analysis.csv",
        protocol_path,
    ]
    for p in req_files:
        if not p.is_file():
            die(f"Required input not found: {p}")
    if output.exists() and not overwrite:
        die(f"Output directory already exists; refusing overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    rec_q_df = pd.read_csv(rec_q_path)
    s12_df = pd.read_csv(step12_oof_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    s15_df = pd.read_csv(step15_oof_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    s16_clean_df = pd.read_csv(step16_clean_path)
    s16_sum_df = pd.read_csv(step16_summary_path)
    ci_df = pd.read_csv(step17_dir / "clean_model_bootstrap_cis.csv")
    paired_df = pd.read_csv(step17_dir / "paired_clean_model_comparisons.csv")
    ablation_df = pd.read_csv(step17_dir / "component_ablation_summary.csv")
    cal_df = pd.read_csv(step17_dir / "calibration_diagnostics.csv")
    thresh_df = pd.read_csv(step17_dir / "nested_threshold_sensitivity.csv")
    sub_df = pd.read_csv(step17_dir / "subgroup_error_analysis.csv")

    if len(s12_df) != EXPECTED_CHILDREN or len(s15_df) != EXPECTED_CHILDREN:
        die(f"Expected {EXPECTED_CHILDREN} children in OOF tables")
    if len(rec_q_df) != EXPECTED_SESSIONS:
        die(f"Expected {EXPECTED_SESSIONS} rows in recording_quality_indicators.csv")

    y = s12_df["asd_36"].to_numpy(dtype=int)
    probs = {
        "oof_train_prevalence_reference": s12_df["train_prevalence_probability"].to_numpy(float),
        "visual_only_step08_v2": s12_df["visual_only_probability"].to_numpy(float),
        "audio_only_step11_v1": s12_df["audio_only_probability"].to_numpy(float),
        "early_fusion_lr_step12_v1": s12_df["early_fusion_lr_probability"].to_numpy(float),
        "early_fusion_masked_lr_step12_v1": s12_df["early_fusion_masked_lr_probability"].to_numpy(float),
        "late_fusion_stacked_lr_step12_v1": s12_df["late_fusion_stacked_lr_probability"].to_numpy(float),
        "late_fusion_equal_mean_step12_v1": s12_df["late_fusion_equal_mean_probability"].to_numpy(float),
        "quality_weighted_late_fusion": s15_df["quality_weighted_late_fusion_probability"].to_numpy(float),
        "visual_quality_only_weighted_late_fusion": s15_df[
            "visual_quality_only_weighted_late_fusion_probability"
        ].to_numpy(float),
        "quality_augmented_early_fusion_lr": s15_df[
            "quality_augmented_early_fusion_lr_probability"
        ].to_numpy(float),
        "behavior_proxy_augmented_fusion_lr": s15_df[
            "behavior_proxy_augmented_fusion_lr_probability"
        ].to_numpy(float),
    }

    with tempfile.TemporaryDirectory(prefix=".step18_staging_", dir=output.parent) as tmp:
        stage = Path(tmp)
        figure_rows: list[dict] = []
        figure_rows.extend(plot_fig1_pr_and_roc(y, probs, stage))
        figure_rows.extend(plot_fig2_bootstrap_cis(ci_df, stage))
        figure_rows.extend(plot_fig3_missingness_curves(s16_clean_df, s16_sum_df, stage))
        figure_rows.extend(plot_fig4_calibration_and_confusion(y, probs, cal_df, thresh_df, stage))
        figure_rows.extend(plot_fig5_subgroups_and_quality(sub_df, rec_q_df, stage))

        pd.DataFrame(figure_rows).to_csv(stage / "figure_manifest.csv", index=False)
        tables_md = build_manuscript_tables_markdown(
            ci_df, paired_df, cal_df, ablation_df, figure_rows
        )
        (stage / "manuscript_summary_tables.md").write_text(tables_md, encoding="utf-8")
        shutil.copy2(protocol_path, stage / "step18_protocol_snapshot.md")

        elapsed = time.perf_counter() - t0
        provenance = {
            "run_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "python": sys.version,
            "interpreter": sys.executable,
            "os": platform.platform(),
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "dpi": DPI,
            "figure_count": len(figure_rows),
            "inputs": {p.name: {"path": str(p), "sha256": sha256(p)} for p in req_files},
            "script": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        }
        (stage / "provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        hashes = [
            f"{sha256(p)}  {p.relative_to(stage).as_posix()}"
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        ]
        (stage / "ARTIFACT_SHA256SUMS.txt").write_text("\n".join(hashes) + "\n", encoding="utf-8")
        if output.exists() and overwrite:
            shutil.rmtree(output)
        os.replace(stage, output)

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recording-quality",
        type=Path,
        default=ROOT / "data/processed/quality_indicators_18m_v1/recording_quality_indicators.csv",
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
        "--step16-clean",
        type=Path,
        default=ROOT / "data/results/missingness_benchmark_18m_v1/clean_reference_metrics.csv",
    )
    parser.add_argument(
        "--step16-summary",
        type=Path,
        default=ROOT / "data/results/missingness_benchmark_18m_v1/perturbation_summary_metrics.csv",
    )
    parser.add_argument(
        "--step17-dir",
        type=Path,
        default=ROOT / "data/results/statistical_uncertainty_ablations_18m_v1",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "docs/STEP18_FIGURES_AND_MANUSCRIPT_PROTOCOL.md",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/results/publication_figures_18m_v1",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace output-dir if it already exists.",
    )
    args = parser.parse_args()
    try:
        output = run(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Step 18 failed safely: {error}\n")
    print(f"Step 18 generated 10 publication figure files (5 PNG + 5 PDF) and summary tables under: {output}")


if __name__ == "__main__":
    main()
