#!/usr/bin/env python3
"""Step 14: conditional behavior-estimator gate and leakage-safe auxiliary OOF estimators.

Performs two linked tasks required by `EXPERIMENT_PLAN.md` Step 14 and `AGENTS.md` Rules 2, 3, 7:
  1. Audits recording-level (270 sessions) and child-level (106 children) encoded
     behavior rates (`look_face`, `vocal`) across all frames, `valid == 1` frames,
     and `valid == 1 & C_ success == 1` frames, formally recording why Gate H4
     (verified behavioral absence) remains UNVERIFIED (`0` is an encoded negative,
     not a verified observed absence).
  2. Fits leakage-safe modality-specific auxiliary estimators of child-level
     encoded positive rates (`look_face_encoded_rate_valid` from Step 7 visual
     gaze summaries; `vocal_encoded_rate_valid` from Step 10 audio mel-group
     summaries) strictly on training children's annotations, producing both
     outer out-of-fold predictions (106 rows) and inner cross-fitted out-of-fold
     predictions (424 rows across the 5 outer training splits) for downstream
     Step 15 ablation without ever feeding held-out children's expert annotations
     into outcome predictions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import sys
import tarfile
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    fallback_site = ROOT / "asd-feat" / ".venv" / "Lib" / "site-packages"
    if fallback_site.is_dir():
        sys.path.append(str(fallback_site.resolve()))
    import pyarrow as pa
    import pyarrow.parquet as pq

N_FOLDS = 5
EXPECTED_CHILDREN = 106
EXPECTED_ASD = 20
EXPECTED_SESSIONS = 270
ALPHA = 1.0
EPSILON = 1e-4
SEED = 42
TARGET_MAP = {"Not ASD": 0, "ASD": 1, "0": 0, "1": 1}
PARQUET_COLS = ("valid", "C_ success", "look_face", "vocal")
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


def die(message: str) -> None:
    raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def logit_clip(p: np.ndarray, eps: float = EPSILON) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_arr = np.clip(np.asarray(z, dtype=float), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_arr))


def load_reference_tables(
    visual_path: Path,
    audio_path: Path,
    folds_path: Path,
    rec_quality_path: Path,
    expected_children: int = EXPECTED_CHILDREN,
    expected_asd: int = EXPECTED_ASD,
    expected_sessions: int = EXPECTED_SESSIONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    for p in (visual_path, audio_path, folds_path, rec_quality_path):
        if not p.is_file():
            die(f"Required input not found: {p}")

    vis = pd.read_csv(visual_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    aud = pd.read_csv(audio_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    folds = pd.read_csv(folds_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    rec_q = pd.read_csv(
        rec_quality_path, dtype={"full_session_stem": "string", "sub_id": "string"}
    ).sort_values("full_session_stem").reset_index(drop=True)

    if len(vis) != expected_children or len(aud) != expected_children or len(folds) != expected_children:
        die(f"Expected {expected_children} children across feature and fold tables")
    if len(rec_q) != expected_sessions:
        die(f"Expected {expected_sessions} rows in Step 13 recording_quality_indicators.csv")
    if not (vis["sub_id"].equals(aud["sub_id"]) and vis["sub_id"].equals(folds["sub_id"])):
        die("Child IDs disagree across visual, audio, and fold tables")

    y_vis = vis["asd_36"].astype(str).str.strip().map(TARGET_MAP).to_numpy(dtype=int)
    y_aud = aud["asd_36"].astype(str).str.strip().map(TARGET_MAP).to_numpy(dtype=int)
    y_fold = folds["asd_36"].astype(str).str.strip().map(TARGET_MAP).to_numpy(dtype=int)
    if not (np.array_equal(y_vis, y_aud) and np.array_equal(y_vis, y_fold)):
        die("asd_36 outcomes disagree across visual, audio, and fold tables")
    if int(y_vis.sum()) != expected_asd:
        die(f"Expected {expected_asd} ASD children, got {int(y_vis.sum())}")

    if set(rec_q["sub_id"].str.strip()) != set(vis["sub_id"].str.strip()):
        die("Step 13 recording quality table child IDs disagree with cohort")

    merged = pd.DataFrame({
        "sub_id": vis["sub_id"].astype(str),
        "fold": folds["fold"].to_numpy(dtype=int),
        "asd_36": y_vis,
    })
    for col in VISUAL_FEATURES:
        if col not in vis.columns:
            die(f"Missing visual feature {col}")
        merged[col] = pd.to_numeric(vis[col], errors="raise").to_numpy(dtype=float)
    for col in AUDIO_FEATURES:
        if col not in aud.columns:
            die(f"Missing audio feature {col}")
        merged[col] = pd.to_numeric(aud[col], errors="raise").to_numpy(dtype=float)
    return merged, rec_q


def scan_parquet_behavior_rates(
    archive_path: Path, expected_stems: set[str]
) -> tuple[dict[str, dict], dict[str, int]]:
    matches: Counter[str] = Counter()
    summaries: dict[str, dict] = {}
    totals = {
        "total_frames": 0,
        "valid_frames": 0,
        "invalid_frames": 0,
        "look_face_pos_total": 0,
        "look_face_pos_when_invalid": 0,
        "look_face_pos_when_c_fail": 0,
        "vocal_pos_total": 0,
        "vocal_pos_when_invalid": 0,
        "vocal_pos_when_c_fail": 0,
    }
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            stem = path.stem
            if (
                not member.isfile()
                or member.size == 0
                or path.suffix.lower() != ".parquet"
                or stem not in expected_stems
            ):
                continue
            matches[stem] += 1
            if matches[stem] > 1:
                die(f"Multiple nonempty Parquet archive members match {stem!r}")
            source = archive.extractfile(member)
            if source is None:
                die(f"Could not open Parquet archive member {member.name!r}")
            with source:
                with pq.ParquetFile(pa.BufferReader(source.read())) as parquet:
                    missing = set(PARQUET_COLS) - set(parquet.schema_arrow.names)
                    if missing:
                        die(f"Missing required Parquet columns in {stem}: {sorted(missing)}")
                    table = parquet.read(columns=list(PARQUET_COLS))

            n_frames = int(table.num_rows)
            if n_frames <= 0:
                die(f"Zero frames in {stem}")
            valid = table["valid"].to_numpy(zero_copy_only=False)
            c_succ = table["C_ success"].to_numpy(zero_copy_only=False)
            lf = table["look_face"].to_numpy(zero_copy_only=False)
            vo = table["vocal"].to_numpy(zero_copy_only=False)

            for arr, name in ((valid, "valid"), (c_succ, "C_ success"), (lf, "look_face"), (vo, "vocal")):
                if not np.isin(arr, [0, 1]).all():
                    die(f"Column {name!r} in {stem} contains values outside {{0, 1}}")

            v_mask = valid == 1
            c_mask = v_mask & (c_succ == 1)
            n_valid = int(v_mask.sum())
            n_c_succ = int(c_mask.sum())
            if n_valid <= 0:
                die(f"Recording {stem} has zero valid==1 frames")

            totals["total_frames"] += n_frames
            totals["valid_frames"] += n_valid
            totals["invalid_frames"] += int((~v_mask).sum())
            totals["look_face_pos_total"] += int((lf == 1).sum())
            totals["look_face_pos_when_invalid"] += int(((lf == 1) & (~v_mask)).sum())
            totals["look_face_pos_when_c_fail"] += int(((lf == 1) & (c_succ == 0)).sum())
            totals["vocal_pos_total"] += int((vo == 1).sum())
            totals["vocal_pos_when_invalid"] += int(((vo == 1) & (~v_mask)).sum())
            totals["vocal_pos_when_c_fail"] += int(((vo == 1) & (c_succ == 0)).sum())

            summaries[stem] = {
                "total_frames": n_frames,
                "valid_frames": n_valid,
                "valid_c_success_frames": n_c_succ,
                "look_face_pos_frames": int((lf == 1).sum()),
                "vocal_pos_frames": int((vo == 1).sum()),
                "look_face_encoded_rate_all": float(np.mean(lf == 1)),
                "look_face_encoded_rate_valid": float(np.mean(lf[v_mask] == 1)),
                "look_face_encoded_rate_c_success": float(np.mean(lf[c_mask] == 1))
                if n_c_succ > 0
                else np.nan,
                "vocal_encoded_rate_all": float(np.mean(vo == 1)),
                "vocal_encoded_rate_valid": float(np.mean(vo[v_mask] == 1)),
                "vocal_encoded_rate_c_success": float(np.mean(vo[c_mask] == 1))
                if n_c_succ > 0
                else np.nan,
            }

    missing_stems = sorted(expected_stems - set(summaries))
    if missing_stems:
        die(f"{len(missing_stems)} sessions missing from Parquet archive: {missing_stems[:5]}")
    return summaries, totals


def build_behavior_target_tables(
    cohort_df: pd.DataFrame, rec_q_df: pd.DataFrame, rec_summaries: dict[str, dict]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rec_rows = []
    for _, r in rec_q_df.iterrows():
        stem = str(r["full_session_stem"]).strip()
        cid = str(r["sub_id"]).strip()
        s = rec_summaries[stem]
        if int(r["visual_total_frames"]) != s["total_frames"] or int(r["visual_valid_frames"]) != s["valid_frames"]:
            die(f"Frame count mismatch with Step 13 for {stem}")
        rec_rows.append({
            "full_session_stem": stem,
            "sub_id": cid,
            "partner": str(r["partner"]).strip(),
            "fold": int(r["fold"]),
            "asd_36": int(r["asd_36"]),
            **s,
        })
    rec_beh_df = pd.DataFrame(rec_rows).sort_values("full_session_stem").reset_index(drop=True)

    rate_cols = [
        "look_face_encoded_rate_all",
        "look_face_encoded_rate_valid",
        "look_face_encoded_rate_c_success",
        "vocal_encoded_rate_all",
        "vocal_encoded_rate_valid",
        "vocal_encoded_rate_c_success",
    ]
    child_rows = []
    for _, c_row in cohort_df.iterrows():
        cid = str(c_row["sub_id"])
        sub = rec_beh_df[rec_beh_df["sub_id"] == cid]
        row = {
            "sub_id": cid,
            "fold": int(c_row["fold"]),
            "asd_36": int(c_row["asd_36"]),
            "session_count": int(len(sub)),
            "look_face_pos_frames_sum": int(sub["look_face_pos_frames"].sum()),
            "vocal_pos_frames_sum": int(sub["vocal_pos_frames"].sum()),
        }
        for col in rate_cols:
            row[col] = float(sub[col].mean())
        child_rows.append(row)
    child_beh_df = pd.DataFrame(child_rows).sort_values("sub_id").reset_index(drop=True)
    return rec_beh_df, child_beh_df


def fit_predict_logit_ridge(
    train_x: pd.DataFrame,
    train_rate: np.ndarray,
    test_x: pd.DataFrame,
    context: str,
) -> tuple[np.ndarray, np.ndarray, object]:
    """Fit bounded logit-Ridge on available training rows; return test predictions and train-mean ref."""
    train_avail = ~train_x.isna().all(axis=1).to_numpy()
    test_avail = ~test_x.isna().all(axis=1).to_numpy()
    if int(train_avail.sum()) < 2:
        die(f"{context} has fewer than 2 available training children")
    z_train = logit_clip(train_rate[train_avail])
    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=ALPHA, random_state=SEED),
    )
    pipe.fit(train_x.loc[train_avail], z_train)
    train_mean_rate = float(np.mean(train_rate[train_avail]))
    pred = np.full(len(test_x), train_mean_rate, dtype=float)
    if test_avail.any():
        pred[test_avail] = sigmoid(pipe.predict(test_x.loc[test_avail]))
    ref = np.full(len(test_x), train_mean_rate, dtype=float)
    return pred, ref, pipe


def evaluate_rate_predictions(actual: np.ndarray, pred: np.ndarray, ref_mean: np.ndarray) -> dict:
    err = pred - actual
    ref_err = ref_mean - actual
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ref_rmse = float(np.sqrt(np.mean(ref_err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot_oof = float(np.sum(ref_err ** 2))
    r2_vs_train_mean = float(1.0 - ss_res / ss_tot_oof) if ss_tot_oof > 0 else 0.0
    if np.std(actual) > 0 and np.std(pred) > 0:
        r_pearson = float(pearsonr(actual, pred)[0])
        r_spearman = float(spearmanr(actual, pred)[0])
    else:
        r_pearson = 0.0
        r_spearman = 0.0
    return {
        "n_children": int(len(actual)),
        "actual_mean": float(np.mean(actual)),
        "predicted_mean": float(np.mean(pred)),
        "mae": mae,
        "rmse": rmse,
        "train_mean_reference_rmse": ref_rmse,
        "oof_r2_vs_train_mean": r2_vs_train_mean,
        "pearson_r": r_pearson,
        "spearman_rho": r_spearman,
    }


def cross_validate_behavior_estimators(
    cohort_df: pd.DataFrame, child_beh_df: pd.DataFrame
) -> dict:
    """Cross-fit visual->look_face and audio->vocal auxiliary estimators (outer + inner CV)."""
    if not cohort_df["sub_id"].equals(child_beh_df["sub_id"]):
        die("sub_id alignment mismatch between cohort features and behavior targets")

    folds = cohort_df["fold"].to_numpy(dtype=int)
    y_asd = cohort_df["asd_36"].to_numpy(dtype=int)
    lf_target = child_beh_df["look_face_encoded_rate_valid"].to_numpy(dtype=float)
    vo_target = child_beh_df["vocal_encoded_rate_valid"].to_numpy(dtype=float)

    X_vis = cohort_df[VISUAL_FEATURES]
    X_aud = cohort_df[AUDIO_FEATURES]

    n = len(cohort_df)
    lf_oof = np.full(n, np.nan, dtype=float)
    lf_ref = np.full(n, np.nan, dtype=float)
    vo_oof = np.full(n, np.nan, dtype=float)
    vo_ref = np.full(n, np.nan, dtype=float)

    fold_rows: list[dict] = []
    coef_rows: list[dict] = []
    inner_rows: list[dict] = []
    models: dict[str, list] = {"look_face_visual_ridge": [], "vocal_audio_ridge": []}

    for fold in range(1, N_FOLDS + 1):
        test = folds == fold
        train = ~test

        lf_p, lf_r, m_lf = fit_predict_logit_ridge(
            X_vis.loc[train], lf_target[train], X_vis.loc[test], f"look_face outer fold {fold}"
        )
        vo_p, vo_r, m_vo = fit_predict_logit_ridge(
            X_aud.loc[train], vo_target[train], X_aud.loc[test], f"vocal outer fold {fold}"
        )
        lf_oof[test] = lf_p
        lf_ref[test] = lf_r
        vo_oof[test] = vo_p
        vo_ref[test] = vo_r
        models["look_face_visual_ridge"].append(m_lf)
        models["vocal_audio_ridge"].append(m_vo)

        for name, target_arr, p_arr, r_arr in (
            ("look_face_encoded_rate_valid", lf_target[test], lf_p, lf_r),
            ("vocal_encoded_rate_valid", vo_target[test], vo_p, vo_r),
        ):
            m = evaluate_rate_predictions(target_arr, p_arr, r_arr)
            m.update({"behavior_target": name, "fold": fold})
            fold_rows.append(m)

        ridge_lf = m_lf.named_steps["ridge"]
        for feat, coef in zip(VISUAL_FEATURES, ridge_lf.coef_):
            coef_rows.append({
                "fold": fold,
                "estimator": "look_face_visual_ridge",
                "feature": feat,
                "coefficient_on_standardized_scale": float(coef),
                "intercept": float(ridge_lf.intercept_),
            })
        ridge_vo = m_vo.named_steps["ridge"]
        for feat, coef in zip(AUDIO_FEATURES, ridge_vo.coef_):
            coef_rows.append({
                "fold": fold,
                "estimator": "vocal_audio_ridge",
                "feature": feat,
                "coefficient_on_standardized_scale": float(coef),
                "intercept": float(ridge_vo.intercept_),
            })

        # Inner leave-one-training-fold-out cross-fitting for downstream Step 15
        train_idx = np.flatnonzero(train)
        train_folds = folds[train]
        lf_tr = lf_target[train]
        vo_tr = vo_target[train]
        in_lf_pred = np.full(len(train_idx), np.nan, dtype=float)
        in_vo_pred = np.full(len(train_idx), np.nan, dtype=float)

        for inner_fold in [f_id for f_id in range(1, N_FOLDS + 1) if f_id != fold]:
            in_val = train_folds == inner_fold
            in_tr = ~in_val
            p_lf_in, _, _ = fit_predict_logit_ridge(
                X_vis.loc[train].iloc[in_tr],
                lf_tr[in_tr],
                X_vis.loc[train].iloc[in_val],
                f"look_face outer {fold} inner {inner_fold}",
            )
            p_vo_in, _, _ = fit_predict_logit_ridge(
                X_aud.loc[train].iloc[in_tr],
                vo_tr[in_tr],
                X_aud.loc[train].iloc[in_val],
                f"vocal outer {fold} inner {inner_fold}",
            )
            in_lf_pred[in_val] = p_lf_in
            in_vo_pred[in_val] = p_vo_in

        for i_pos, global_i in enumerate(train_idx):
            inner_rows.append({
                "outer_fold": fold,
                "inner_fold": int(train_folds[i_pos]),
                "sub_id": str(cohort_df["sub_id"].iloc[global_i]),
                "asd_36": int(y_asd[global_i]),
                "inner_oof_pred_look_face_encoded_rate": float(in_lf_pred[i_pos]),
                "inner_oof_pred_vocal_encoded_rate": float(in_vo_pred[i_pos]),
            })

    if not (np.isfinite(lf_oof).all() and np.isfinite(vo_oof).all()):
        die("Auxiliary behavior estimators produced nonfinite OOF predictions")

    pooled_lf = evaluate_rate_predictions(lf_target, lf_oof, lf_ref)
    pooled_vo = evaluate_rate_predictions(vo_target, vo_oof, vo_ref)

    oof_df = pd.DataFrame({
        "sub_id": cohort_df["sub_id"].astype(str),
        "fold": folds,
        "asd_36": y_asd,
        "oof_pred_look_face_encoded_rate": lf_oof,
        "oof_pred_vocal_encoded_rate": vo_oof,
        "train_mean_ref_look_face_encoded_rate": lf_ref,
        "train_mean_ref_vocal_encoded_rate": vo_ref,
        "actual_look_face_encoded_rate_valid_diagnostic_only": lf_target,
        "actual_vocal_encoded_rate_valid_diagnostic_only": vo_target,
    })

    return {
        "oof_df": oof_df,
        "inner_df": pd.DataFrame(inner_rows),
        "fold_df": pd.DataFrame(fold_rows),
        "coef_df": pd.DataFrame(coef_rows),
        "pooled": {
            "look_face_encoded_rate_valid": pooled_lf,
            "vocal_encoded_rate_valid": pooled_vo,
        },
        "models": models,
    }


def run(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    t0 = time.perf_counter()
    parquet_archive = args.parquet_archive.resolve()
    visual_path = args.visual_input.resolve()
    audio_path = args.audio_input.resolve()
    folds_path = args.folds.resolve()
    rec_quality_path = args.recording_quality.resolve()
    protocol_path = args.protocol.resolve()
    processed_dir = args.processed_dir.resolve()
    results_dir = args.results_dir.resolve()
    audit_dir = args.audit_dir.resolve()

    raw_dir = (ROOT / "data" / "raw").resolve()
    for dest in (processed_dir, results_dir, audit_dir):
        if dest == raw_dir or raw_dir in dest.parents:
            die(f"Refusing to write inside data/raw: {dest}")
        if dest.exists():
            die(f"Destination directory already exists; refusing overwrite: {dest}")
    if len({processed_dir, results_dir, audit_dir}) != 3:
        die("Output directories (--processed-dir, --results-dir, --audit-dir) must be distinct")
    if not protocol_path.is_file():
        die(f"Required Step 14 protocol file not found: {protocol_path}")

    cohort_df, rec_q_df = load_reference_tables(
        visual_path,
        audio_path,
        folds_path,
        rec_quality_path,
        expected_children=EXPECTED_CHILDREN,
        expected_asd=EXPECTED_ASD,
        expected_sessions=EXPECTED_SESSIONS,
    )
    expected_stems = set(rec_q_df["full_session_stem"].str.strip())
    rec_summaries, frame_totals = scan_parquet_behavior_rates(parquet_archive, expected_stems)
    rec_beh_df, child_beh_df = build_behavior_target_tables(cohort_df, rec_q_df, rec_summaries)
    cv_res = cross_validate_behavior_estimators(cohort_df, child_beh_df)
    elapsed = time.perf_counter() - t0

    zero_lf_recs = int((rec_beh_df["look_face_pos_frames"] == 0).sum())
    zero_vo_recs = int((rec_beh_df["vocal_pos_frames"] == 0).sum())
    zero_lf_children = int((child_beh_df["look_face_pos_frames_sum"] == 0).sum())
    zero_vo_children = int((child_beh_df["vocal_pos_frames_sum"] == 0).sum())

    gate_decision = {
        "gate_id": "Step14_RQ4_H4_behavioral_absence_gate",
        "three_state_absence_verified": False,
        "gate_status": "UNVERIFIED_ENCODED_NEGATIVE_ONLY",
        "decision": "RESTRICT_CLAIMS_TO_AVAILABILITY_QUALITY_AND_ENCODED_BEHAVIOR_PROXY",
        "empirical_reasons": [
            f"All {frame_totals['invalid_frames']} frames with valid==0 have look_face==0 and vocal==0 ({frame_totals['look_face_pos_when_invalid']} and {frame_totals['vocal_pos_when_invalid']} positives when valid==0).",
            f"{frame_totals['look_face_pos_when_c_fail']} look_face==1 frames and {frame_totals['vocal_pos_when_c_fail']} vocal==1 frames occur when OpenFace C_ success==0, showing C_ success is not an annotation-completeness mask.",
            f"{zero_lf_recs}/{len(rec_beh_df)} recordings ({zero_lf_children}/{len(child_beh_df)} children) have 0 look_face==1 frames and {zero_vo_recs}/{len(rec_beh_df)} recordings ({zero_vo_children}/{len(child_beh_df)} children) have 0 vocal==1 frames without any independent annotation-coverage log.",
        ],
    }

    p_lf = cv_res["pooled"]["look_face_encoded_rate_valid"]
    p_vo = cv_res["pooled"]["vocal_encoded_rate_valid"]

    report_lines = [
        "ASD-FEAT 18m Step 14 conditional behavior-estimator gate and auxiliary OOF estimators",
        f"Children: {len(child_beh_df)} (ASD={int(child_beh_df['asd_36'].sum())}, Not ASD={int((child_beh_df['asd_36'] == 0).sum())}) | Recordings: {len(rec_beh_df)}",
        f"Elapsed seconds: {elapsed:.2f}",
        "",
        "1. Formal RQ4 / H4 feasibility gate determination:",
        f"  three_state_absence_verified: {gate_decision['three_state_absence_verified']}",
        f"  gate_status: {gate_decision['gate_status']}",
        f"  Total frames: {frame_totals['total_frames']} | valid==1: {frame_totals['valid_frames']} | valid==0: {frame_totals['invalid_frames']}",
        f"  look_face==1 frames: {frame_totals['look_face_pos_total']} (when valid==0: {frame_totals['look_face_pos_when_invalid']}; when C_ success==0: {frame_totals['look_face_pos_when_c_fail']})",
        f"  vocal==1 frames: {frame_totals['vocal_pos_total']} (when valid==0: {frame_totals['vocal_pos_when_invalid']}; when C_ success==0: {frame_totals['vocal_pos_when_c_fail']})",
        f"  Zero-positive recordings: look_face={zero_lf_recs}/{len(rec_beh_df)}, vocal={zero_vo_recs}/{len(rec_beh_df)}",
        f"  Zero-positive children: look_face={zero_lf_children}/{len(child_beh_df)}, vocal={zero_vo_children}/{len(child_beh_df)}",
        "",
        "2. Out-of-fold auxiliary encoded-behavior estimator performance (trained on training folds only):",
        f"  [look_face_encoded_rate_valid from 6 visual gaze features]",
        f"    Actual mean={p_lf['actual_mean']:.4f} | OOF predicted mean={p_lf['predicted_mean']:.4f}",
        f"    MAE={p_lf['mae']:.4f} | RMSE={p_lf['rmse']:.4f} (train-mean ref RMSE={p_lf['train_mean_reference_rmse']:.4f})",
        f"    OOF R^2 vs train mean={p_lf['oof_r2_vs_train_mean']:.4f} | Pearson r={p_lf['pearson_r']:.4f} | Spearman rho={p_lf['spearman_rho']:.4f}",
        f"  [vocal_encoded_rate_valid from 8 audio mel-group features]",
        f"    Actual mean={p_vo['actual_mean']:.4f} | OOF predicted mean={p_vo['predicted_mean']:.4f}",
        f"    MAE={p_vo['mae']:.4f} | RMSE={p_vo['rmse']:.4f} (train-mean ref RMSE={p_vo['train_mean_reference_rmse']:.4f})",
        f"    OOF R^2 vs train mean={p_vo['oof_r2_vs_train_mean']:.4f} | Pearson r={p_vo['pearson_r']:.4f} | Spearman rho={p_vo['spearman_rho']:.4f}",
        "",
        "3. Scientific limitations and Step 15 rules:",
        "  - Expert label 0 remains an encoded negative; three-state behavioral absence is NOT verified.",
        "  - Held-out children's expert annotations are never used as predictors; Step 15 uses only inner/outer OOF estimates.",
    ]
    report_txt = "\n".join(report_lines) + "\n"

    summary_md = "\n".join([
        "# Step 14: Conditional Behavior-Estimator Gate & Auxiliary OOF Estimators",
        "",
        "Completed November 18, 2026 (`src/14_evaluate_behavior_estimator_gate.py`, protocol: `docs/STEP14_BEHAVIOR_GATE_PROTOCOL.md`).",
        "",
        "## 1. Formal Gate Decision (`RQ4 / H4`)",
        "- **Status:** `UNVERIFIED_ENCODED_NEGATIVE_ONLY` (`three_state_absence_verified = False`).",
        f"- **Empirical Evidence:** Across `{frame_totals['total_frames']:,}` total frames in the 270 sessions, all `{frame_totals['invalid_frames']:,}` `valid == 0` frames are coded `0` for both `look_face` and `vocal`, while `{frame_totals['look_face_pos_when_c_fail']:,}` `look_face == 1` frames and `{frame_totals['vocal_pos_when_c_fail']:,}` `vocal == 1` frames occur when `C_ success == 0`. Furthermore, `{zero_lf_recs}/270` recordings have zero `look_face == 1` frames and `{zero_vo_recs}/270` recordings (`{zero_vo_children}/106` children) have zero `vocal == 1` frames without any independent annotation-completeness log.",
        "- **Consequence for Step 15:** Do **not** claim three-state behavioral-absence disentanglement. Restrict Step 15 claims to availability-/quality-conditioned fusion and evaluate OOF auxiliary encoded-behavior estimates strictly as an exploratory ablation.",
        "",
        "## 2. Out-of-Fold Auxiliary Encoded-Behavior Estimators (Bounded Logit-Ridge)",
        f"- **Visual $\\to$ `look_face_encoded_rate_valid`:** Pearson $r = {p_lf['pearson_r']:.4f}$, Spearman $\\rho = {p_lf['spearman_rho']:.4f}$, MAE $= {p_lf['mae']:.4f}$, RMSE $= {p_lf['rmse']:.4f}$ (train-mean ref RMSE $= {p_lf['train_mean_reference_rmse']:.4f}$, OOF $R^2 = {p_lf['oof_r2_vs_train_mean']:.4f}$).",
        f"- **Audio $\\to$ `vocal_encoded_rate_valid`:** Pearson $r = {p_vo['pearson_r']:.4f}$, Spearman $\\rho = {p_vo['spearman_rho']:.4f}$, MAE $= {p_vo['mae']:.4f}$, RMSE $= {p_vo['rmse']:.4f}$ (train-mean ref RMSE $= {p_vo['train_mean_reference_rmse']:.4f}$, OOF $R^2 = {p_vo['oof_r2_vs_train_mean']:.4f}$).",
    ]) + "\n"

    for d in (processed_dir, results_dir, audit_dir):
        d.parent.mkdir(parents=True, exist_ok=True)

    with (
        tempfile.TemporaryDirectory(prefix=".step14_proc_", dir=processed_dir.parent) as t_proc,
        tempfile.TemporaryDirectory(prefix=".step14_res_", dir=results_dir.parent) as t_res,
        tempfile.TemporaryDirectory(prefix=".step14_aud_", dir=audit_dir.parent) as t_aud,
    ):
        s_proc, s_res, s_aud = Path(t_proc), Path(t_res), Path(t_aud)

        child_beh_df.to_csv(
            s_proc / "child_encoded_behavior_targets.csv", index=False, float_format="%.17g"
        )
        rec_beh_df.to_csv(
            s_proc / "recording_encoded_behavior_targets.csv", index=False, float_format="%.17g"
        )
        (s_proc / "behavior_gate_spec.json").write_text(
            json.dumps(
                {
                    "version": "behavior_gate_18m_v1",
                    "gate_decision": gate_decision,
                    "warning": "Actual encoded behavior rates are training-fold supervision / audit targets ONLY. Never use held-out children's actual behavior rates as inputs to outcome models.",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        shutil.copy2(protocol_path, s_proc / "step14_protocol_snapshot.md")
        proc_hashes = [
            f"{sha256(p)}  {p.relative_to(s_proc).as_posix()}"
            for p in sorted(s_proc.rglob("*"))
            if p.is_file()
        ]
        (s_proc / "ARTIFACT_SHA256SUMS.txt").write_text("\n".join(proc_hashes) + "\n", encoding="utf-8")

        cv_res["oof_df"].to_csv(
            s_res / "oof_behavior_predictions.csv", index=False, float_format="%.17g"
        )
        cv_res["inner_df"].to_csv(
            s_res / "inner_oof_behavior_predictions.csv", index=False, float_format="%.17g"
        )
        cv_res["fold_df"].to_csv(s_res / "fold_metrics.csv", index=False, float_format="%.17g")
        cv_res["coef_df"].to_csv(
            s_res / "standardized_coefficients.csv", index=False, float_format="%.17g"
        )
        (s_res / "metrics.json").write_text(
            json.dumps(
                {
                    "gate_decision": gate_decision,
                    "pooled_auxiliary_estimators": cv_res["pooled"],
                    "per_fold": cv_res["fold_df"].to_dict(orient="records"),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (s_res / "metrics.txt").write_text(report_txt, encoding="utf-8")
        (s_res / "provenance.json").write_text(
            json.dumps(
                {
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_seconds": elapsed,
                    "python": sys.version,
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scikit_learn": sklearn.__version__,
                    "pyarrow": pa.__version__,
                    "gate_decision": gate_decision,
                    "inputs": {
                        "parquet_archive": {"path": str(parquet_archive), "sha256": sha256(parquet_archive)},
                        "visual_features": {"path": str(visual_path), "sha256": sha256(visual_path)},
                        "audio_features": {"path": str(audio_path), "sha256": sha256(audio_path)},
                        "fold_assignments": {"path": str(folds_path), "sha256": sha256(folds_path)},
                        "recording_quality": {"path": str(rec_quality_path), "sha256": sha256(rec_quality_path)},
                        "protocol": {"path": str(protocol_path), "sha256": sha256(protocol_path)},
                        "script": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (s_res / "models").mkdir()
        for name, m_list in cv_res["models"].items():
            for fold, m_obj in enumerate(m_list, 1):
                joblib.dump(m_obj, s_res / "models" / f"{name}_fold_{fold}.joblib")
        res_hashes = [
            f"{sha256(p)}  {p.relative_to(s_res).as_posix()}"
            for p in sorted(s_res.rglob("*"))
            if p.is_file()
        ]
        (s_res / "ARTIFACT_SHA256SUMS.txt").write_text("\n".join(res_hashes) + "\n", encoding="utf-8")

        (s_aud / "audit.txt").write_text(report_txt, encoding="utf-8")
        (s_aud / "summary.md").write_text(summary_md, encoding="utf-8")
        aud_hashes = [
            f"{sha256(p)}  {p.relative_to(s_aud).as_posix()}"
            for p in sorted(s_aud.rglob("*"))
            if p.is_file()
        ]
        (s_aud / "ARTIFACT_SHA256SUMS.txt").write_text("\n".join(aud_hashes) + "\n", encoding="utf-8")

        os.replace(s_proc, processed_dir)
        os.replace(s_res, results_dir)
        os.replace(s_aud, audit_dir)

    return processed_dir, results_dir, audit_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet-archive", type=Path, default=ROOT / "data/raw/parquet_files.tar.gz"
    )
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
        "--recording-quality",
        type=Path,
        default=ROOT / "data/processed/quality_indicators_18m_v1/recording_quality_indicators.csv",
    )
    parser.add_argument(
        "--protocol", type=Path, default=ROOT / "docs/STEP14_BEHAVIOR_GATE_PROTOCOL.md"
    )
    parser.add_argument(
        "--processed-dir", type=Path, default=ROOT / "data/processed/behavior_gate_18m_v1"
    )
    parser.add_argument(
        "--results-dir", type=Path, default=ROOT / "data/results/behavior_gate_18m_v1"
    )
    parser.add_argument(
        "--audit-dir", type=Path, default=ROOT / "data/audits/behavior_gate_18m_step14_20261118"
    )
    args = parser.parse_args()
    try:
        proc_dir, res_dir, aud_dir = run(args)
    except (ValueError, OSError, KeyError, tarfile.TarError, pa.ArrowException) as error:
        parser.exit(1, f"Step 14 failed safely: {error}\n")
    print((aud_dir / "audit.txt").read_text(encoding="utf-8"))
    print(f"Step 14 processed targets saved under: {proc_dir}")
    print(f"Step 14 OOF behavior predictions saved under: {res_dir}")
    print(f"Step 14 audit report saved under: {aud_dir}")


if __name__ == "__main__":
    main()
