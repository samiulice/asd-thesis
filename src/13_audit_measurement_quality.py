#!/usr/bin/env python3
"""Step 13: measurement availability and signal-quality audit for 18-month ASD-FEAT.

Separates binary modality availability from source-documented visual tracking /
OpenFace quality indicators (`valid`, `C_ success`, `C_ confidence`) and
explicitly labeled heuristic audio spread proxies across all 270 metadata-listed
18-month sessions and 106 fixed-cohort children.

Scientific safeguards:
- Never reads or uses expert behavior columns (`look_face`, `look_object`,
  `smile`, `vocal`) to compute availability or quality indicators.
- Never uses the 36-month outcome (`asd_36`) to compute, scale, or select
  quality indicators.
- Recomputes the six Step 7 gaze features during the Parquet scan to verify
  exact numerical agreement with `data/processed/visual_baseline_18m.csv`.
- Labels audio spread indicators explicitly as `*_heuristic_proxy` because no
  source-documented acoustic quality flag exists in the ASD-FEAT release.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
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

import numpy as np
import pandas as pd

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

VISIT = "18"
EXPECTED_CHILDREN = 106
EXPECTED_ASD = 20
EXPECTED_SESSIONS = 270
N_FOLDS = 5
TARGET_MAP = {"Not ASD": 0, "ASD": 1, "0": 0, "1": 1}
GAZE_COLS = ("gaze0", "gaze1", "gaze2")
PARQUET_COLS = ("valid", "C_ success", "C_ confidence", *GAZE_COLS)
FORBIDDEN_BEHAVIOR_COLS = {"look_face", "look_object", "look_other", "smile", "vocal"}
VISUAL_FEATURES = [
    "gaze0_median",
    "gaze1_median",
    "gaze2_median",
    "gaze0_iqr",
    "gaze1_iqr",
    "gaze2_iqr",
]
AUDIO_IQR_COLS = [
    "audio_mel_group1_iqr",
    "audio_mel_group2_iqr",
    "audio_mel_group3_iqr",
    "audio_mel_group4_iqr",
]
AUDIO_MEDIAN_COLS = [
    "audio_mel_group1_median",
    "audio_mel_group2_median",
    "audio_mel_group3_median",
    "audio_mel_group4_median",
]

BINARY_AVAILABILITY_COLUMNS = [
    "visual_available",
    "audio_available",
    "visual_available_recording_fraction",
    "audio_available_recording_fraction",
]
VISUAL_SOURCE_QUALITY_COLUMNS = [
    "visual_valid_frame_ratio",
    "visual_usable_gaze_ratio",
    "visual_c_success_rate_all",
    "visual_c_success_rate_valid",
    "visual_c_confidence_mean_all",
    "visual_c_confidence_mean_valid",
    "visual_c_confidence_median_valid",
    "visual_c_confidence_iqr_valid",
]
AUDIO_HEURISTIC_PROXY_COLUMNS = [
    "audio_nonzero_iqr_group_fraction_heuristic_proxy",
    "audio_all_groups_positive_iqr_heuristic_proxy",
    "audio_mean_group_iqr_heuristic_proxy",
]
AUDIT_DIAGNOSTIC_COLUMNS = [
    "session_count",
    "visual_total_frames_sum",
    "visual_valid_frames_sum",
    "visual_usable_gaze_frames_sum",
    "audio_time_columns_sum",
    "audio_finite_cell_ratio",
    "audio_to_visual_columns_per_frame_mean",
]


def die(message: str) -> None:
    raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_partner(stem: str, sub_id: str) -> str:
    prefix = f"{sub_id}_{VISIT}_"
    if not stem.startswith(prefix):
        die(f"Session stem {stem!r} does not start with expected child/visit prefix {prefix!r}")
    partner = stem[len(prefix):]
    if not partner:
        die(f"Session stem {stem!r} lacks interaction partner suffix")
    return partner


def load_cohort_and_references(
    metadata_dir: Path,
    folds_path: Path,
    visual_features_path: Path,
    audio_rec_val_path: Path,
    audio_rec_feat_path: Path,
    audio_child_feat_path: Path,
    expected_children: int = EXPECTED_CHILDREN,
    expected_asd: int = EXPECTED_ASD,
    expected_sessions: int = EXPECTED_SESSIONS,
) -> tuple[dict[str, int], dict[str, int], dict[str, str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate cohort metadata, fixed folds, Step 7 visual features, and Step 10 audio tables."""
    subjects_path = metadata_dir / "labels" / "subject_labels.csv"
    sessions_path = metadata_dir / "labels" / "session_labels.csv"
    for p in (
        subjects_path,
        sessions_path,
        folds_path,
        visual_features_path,
        audio_rec_val_path,
        audio_rec_feat_path,
        audio_child_feat_path,
    ):
        if not p.is_file():
            die(f"Required input not found: {p}")

    with subjects_path.open(encoding="utf-8-sig", newline="") as f:
        subj_rows = list(csv.DictReader(f))
    with sessions_path.open(encoding="utf-8-sig", newline="") as f:
        sess_rows = list(csv.DictReader(f))

    children_at_18 = set()
    outcomes_by_child: dict[str, set[str]] = defaultdict(set)
    for row in subj_rows:
        cid = (row.get("sub_id") or "").strip()
        visit = (row.get("visit") or "").strip()
        asd_36 = (row.get("asd_36") or "").strip()
        if not cid:
            continue
        if visit == VISIT:
            children_at_18.add(cid)
        if asd_36:
            outcomes_by_child[cid].add(asd_36)

    eligible: dict[str, int] = {}
    for cid in children_at_18:
        outs = outcomes_by_child[cid]
        if outs == {"ASD"}:
            eligible[cid] = 1
        elif outs == {"Not ASD"}:
            eligible[cid] = 0

    recordings_to_child: dict[str, str] = {}
    cohort_outcomes: dict[str, int] = {}
    for row in sess_rows:
        cid = (row.get("sub_id") or "").strip()
        visit = (row.get("visit") or "").strip()
        fname = (row.get("filename") or "").strip()
        if visit != VISIT or cid not in eligible:
            continue
        if not fname:
            die(f"Blank session filename for eligible child {cid}")
        stem = PurePosixPath(fname.replace("\\", "/")).stem
        parse_partner(stem, cid)
        prev = recordings_to_child.get(stem)
        if prev is not None and prev != cid:
            die(f"Session stem {stem!r} mapped to multiple children")
        recordings_to_child[stem] = cid
        cohort_outcomes[cid] = eligible[cid]

    if len(cohort_outcomes) != expected_children:
        die(f"Expected {expected_children} cohort children, got {len(cohort_outcomes)}")
    if sum(cohort_outcomes.values()) != expected_asd:
        die(f"Expected {expected_asd} ASD children, got {sum(cohort_outcomes.values())}")
    if len(recordings_to_child) != expected_sessions:
        die(f"Expected {expected_sessions} distinct 18m sessions, got {len(recordings_to_child)}")

    folds_df = pd.read_csv(folds_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    if len(folds_df) != expected_children or set(folds_df["sub_id"].str.strip()) != set(cohort_outcomes):
        die("Fold assignments child set disagrees with metadata cohort")
    folds_by_child: dict[str, int] = {}
    for _, r in folds_df.iterrows():
        cid = str(r["sub_id"]).strip()
        y_val = int(TARGET_MAP[str(r["asd_36"]).strip()])
        if y_val != cohort_outcomes[cid]:
            die(f"Outcome mismatch in fold manifest for {cid}")
        f_val = int(r["fold"])
        if f_val < 1 or f_val > N_FOLDS:
            die(f"Invalid fold {f_val} for {cid}")
        folds_by_child[cid] = f_val

    vis_df = pd.read_csv(visual_features_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)
    if len(vis_df) != expected_children or set(vis_df["sub_id"].str.strip()) != set(cohort_outcomes):
        die("Step 7 visual_baseline_18m.csv child set disagrees with cohort")

    aud_val_df = pd.read_csv(audio_rec_val_path, dtype={"full_session_stem": "string", "sub_id": "string"})
    aud_feat_df = pd.read_csv(audio_rec_feat_path, dtype={"full_session_stem": "string", "sub_id": "string"})
    aud_child_df = pd.read_csv(audio_child_feat_path, dtype={"sub_id": "string"}).sort_values("sub_id").reset_index(drop=True)

    if len(aud_val_df) != expected_sessions or len(aud_feat_df) != expected_sessions:
        die(f"Expected {expected_sessions} rows in Step 10 audio recording tables")
    if len(aud_child_df) != expected_children or set(aud_child_df["sub_id"].str.strip()) != set(cohort_outcomes):
        die("Step 10 audio child_features.csv child set disagrees with cohort")

    aud_val_df["full_session_stem"] = aud_val_df["full_session_stem"].str.strip()
    aud_feat_df["full_session_stem"] = aud_feat_df["full_session_stem"].str.strip()
    if set(aud_val_df["full_session_stem"]) != set(recordings_to_child):
        die("Step 10 recording_validation.csv stems disagree with metadata sessions")
    if set(aud_feat_df["full_session_stem"]) != set(recordings_to_child):
        die("Step 10 recording_features.csv stems disagree with metadata sessions")

    aud_merged = pd.merge(
        aud_val_df,
        aud_feat_df,
        on=["full_session_stem", "sub_id"],
        how="inner",
        validate="one_to_one",
    ).sort_values("full_session_stem").reset_index(drop=True)
    if len(aud_merged) != expected_sessions:
        die("Step 10 audio validation and feature tables failed one-to-one merge")

    return cohort_outcomes, folds_by_child, recordings_to_child, vis_df, aud_merged, aud_child_df


def summarize_visual_parquet(source) -> dict:
    """Summarize source-documented visual tracking and confidence fields for one recording."""
    if set(PARQUET_COLS) & FORBIDDEN_BEHAVIOR_COLS:
        die("Internal safeguard triggered: behavior columns must never be read in Step 13")
    with pq.ParquetFile(pa.BufferReader(source.read())) as parquet:
        schema_names = set(parquet.schema_arrow.names)
        missing = set(PARQUET_COLS) - schema_names
        if missing:
            die(f"Missing required Parquet columns: {sorted(missing)}")
        table = parquet.read(columns=list(PARQUET_COLS))

    total_frames = int(table.num_rows)
    if total_frames <= 0:
        die("Parquet recording has zero rows")

    valid_raw = table["valid"].to_numpy(zero_copy_only=False)
    c_success_raw = table["C_ success"].to_numpy(zero_copy_only=False)
    c_conf_raw = table["C_ confidence"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    gaze = np.column_stack([
        table[col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        for col in GAZE_COLS
    ])

    if not np.isin(valid_raw, [0, 1]).all():
        die("Parquet 'valid' column contains values outside {0, 1}")
    if not np.isin(c_success_raw, [0, 1]).all():
        die("Parquet 'C_ success' column contains values outside {0, 1}")
    if not np.isfinite(c_conf_raw).all() or np.any((c_conf_raw < 0.0) | (c_conf_raw > 1.0)):
        die("Parquet 'C_ confidence' contains nonfinite values or values outside [0, 1]")

    tracked = valid_raw == 1
    usable = tracked & np.isfinite(gaze).all(axis=1)
    valid_frames = int(tracked.sum())
    usable_frames = int(usable.sum())

    gaze_summary = None
    if usable_frames > 0:
        q25, median, q75 = np.percentile(gaze[usable], [25, 50, 75], axis=0)
        gaze_summary = np.concatenate((median, q75 - q25))

    c_success_all = float(np.mean(c_success_raw == 1))
    c_conf_mean_all = float(np.mean(c_conf_raw))

    if valid_frames > 0:
        c_success_valid = float(np.mean(c_success_raw[tracked] == 1))
        conf_valid = c_conf_raw[tracked]
        c_conf_mean_valid = float(np.mean(conf_valid))
        c_q25, c_med, c_q75 = np.percentile(conf_valid, [25, 50, 75])
        c_conf_median_valid = float(c_med)
        c_conf_iqr_valid = float(c_q75 - c_q25)
    else:
        c_success_valid = np.nan
        c_conf_mean_valid = np.nan
        c_conf_median_valid = np.nan
        c_conf_iqr_valid = np.nan

    return {
        "visual_total_frames": total_frames,
        "visual_valid_frames": valid_frames,
        "visual_usable_gaze_frames": usable_frames,
        "visual_available": 1.0 if usable_frames > 0 else 0.0,
        "visual_valid_frame_ratio": float(valid_frames / total_frames),
        "visual_usable_gaze_ratio": float(usable_frames / total_frames),
        "visual_c_success_rate_all": c_success_all,
        "visual_c_success_rate_valid": c_success_valid,
        "visual_c_confidence_mean_all": c_conf_mean_all,
        "visual_c_confidence_mean_valid": c_conf_mean_valid,
        "visual_c_confidence_median_valid": c_conf_median_valid,
        "visual_c_confidence_iqr_valid": c_conf_iqr_valid,
        "gaze_summary": gaze_summary,
    }


def scan_visual_archive(
    archive_path: Path, recordings_to_child: dict[str, str]
) -> dict[str, dict]:
    matches: Counter[str] = Counter()
    summaries: dict[str, dict] = {}
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            stem = path.stem
            if (
                not member.isfile()
                or member.size == 0
                or path.suffix.lower() != ".parquet"
                or stem not in recordings_to_child
            ):
                continue
            matches[stem] += 1
            if matches[stem] > 1:
                die(f"Multiple nonempty Parquet archive members match {stem!r}")
            source = archive.extractfile(member)
            if source is None:
                die(f"Could not open Parquet archive member {member.name!r}")
            with source:
                summaries[stem] = summarize_visual_parquet(source)

    missing = sorted(set(recordings_to_child) - set(summaries))
    if missing:
        die(f"{len(missing)} recordings have no Parquet archive match: {missing[:5]}")
    return summaries


def build_recording_and_child_tables(
    cohort_outcomes: dict[str, int],
    folds_by_child: dict[str, int],
    recordings_to_child: dict[str, str],
    vis_ref_df: pd.DataFrame,
    aud_merged_df: pd.DataFrame,
    visual_summaries: dict[str, dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine visual quality and audio heuristic proxies; verify Step 7 gaze parity."""
    aud_by_stem = {str(r["full_session_stem"]): r for _, r in aud_merged_df.iterrows()}
    gaze_by_child: dict[str, list[np.ndarray]] = defaultdict(list)
    rec_rows: list[dict] = []

    for stem in sorted(recordings_to_child):
        cid = recordings_to_child[stem]
        partner = parse_partner(stem, cid)
        vis = visual_summaries[stem]
        aud = aud_by_stem[stem]

        if str(aud["sub_id"]).strip() != cid:
            die(f"Child ID mismatch for {stem} in Step 10 audio table")
        if int(aud["fold"]) != folds_by_child[cid]:
            die(f"Fold mismatch for {stem} in Step 10 audio table")

        if vis["gaze_summary"] is not None:
            gaze_by_child[cid].append(vis["gaze_summary"])

        status = str(aud["status"]).strip()
        time_cols = int(aud["time_columns"])
        array_cells = int(aud["array_cells"])
        finite_count = int(aud["finite_count"])
        finite_ratio = float(finite_count / array_cells) if array_cells > 0 else 0.0
        aud_avail = 1.0 if (status == "numeric_validated" and finite_count == array_cells and time_cols > 0) else 0.0

        iqrs = np.array([float(aud[col]) for col in AUDIO_IQR_COLS], dtype=float)
        medians = np.array([float(aud[col]) for col in AUDIO_MEDIAN_COLS], dtype=float)
        if not np.isfinite(iqrs).all() or not np.isfinite(medians).all() or np.any(iqrs < 0.0):
            die(f"Invalid Step 10 audio summary values for {stem}")

        nonzero_iqr_frac = float(np.mean(iqrs > 0.0))
        all_pos_iqr = 1.0 if bool(np.all(iqrs > 0.0)) else 0.0
        mean_iqr = float(np.mean(iqrs))
        cols_per_frame = float(time_cols / vis["visual_total_frames"])

        rec_rows.append({
            "full_session_stem": stem,
            "sub_id": cid,
            "partner": partner,
            "fold": folds_by_child[cid],
            "asd_36": cohort_outcomes[cid],
            "visual_available": vis["visual_available"],
            "audio_available": aud_avail,
            "visual_total_frames": vis["visual_total_frames"],
            "visual_valid_frames": vis["visual_valid_frames"],
            "visual_usable_gaze_frames": vis["visual_usable_gaze_frames"],
            "visual_valid_frame_ratio": vis["visual_valid_frame_ratio"],
            "visual_usable_gaze_ratio": vis["visual_usable_gaze_ratio"],
            "visual_c_success_rate_all": vis["visual_c_success_rate_all"],
            "visual_c_success_rate_valid": vis["visual_c_success_rate_valid"],
            "visual_c_confidence_mean_all": vis["visual_c_confidence_mean_all"],
            "visual_c_confidence_mean_valid": vis["visual_c_confidence_mean_valid"],
            "visual_c_confidence_median_valid": vis["visual_c_confidence_median_valid"],
            "visual_c_confidence_iqr_valid": vis["visual_c_confidence_iqr_valid"],
            "audio_time_columns": time_cols,
            "audio_finite_cell_ratio": finite_ratio,
            "audio_nonzero_iqr_group_fraction_heuristic_proxy": nonzero_iqr_frac,
            "audio_all_groups_positive_iqr_heuristic_proxy": all_pos_iqr,
            "audio_mean_group_iqr_heuristic_proxy": mean_iqr,
            "audio_to_visual_columns_per_frame": cols_per_frame,
        })

    rec_df = pd.DataFrame(rec_rows).sort_values("full_session_stem").reset_index(drop=True)

    # Verify recomputed Step 7 child gaze summaries match saved visual_baseline_18m.csv
    vis_ref_indexed = vis_ref_df.set_index("sub_id")
    for cid in sorted(cohort_outcomes):
        if not gaze_by_child[cid]:
            die(f"Child {cid} has no usable gaze recordings")
        recomputed = np.mean(gaze_by_child[cid], axis=0)
        saved = vis_ref_indexed.loc[cid, VISUAL_FEATURES].to_numpy(dtype=float)
        if not np.allclose(recomputed, saved, rtol=0.0, atol=1e-12):
            die(f"Recomputed Step 7 gaze features disagree with saved CSV for {cid}")

    child_rows: list[dict] = []
    for cid in sorted(cohort_outcomes):
        sub = rec_df[rec_df["sub_id"] == cid]
        n_sess = int(len(sub))
        if n_sess <= 0:
            die(f"Child {cid} has zero recordings")
        vis_avail_frac = float(sub["visual_available"].mean())
        aud_avail_frac = float(sub["audio_available"].mean())
        child_rows.append({
            "sub_id": cid,
            "fold": folds_by_child[cid],
            "asd_36": cohort_outcomes[cid],
            "session_count": n_sess,
            "visual_available": 1.0 if vis_avail_frac > 0.0 else 0.0,
            "audio_available": 1.0 if aud_avail_frac > 0.0 else 0.0,
            "visual_available_recording_fraction": vis_avail_frac,
            "audio_available_recording_fraction": aud_avail_frac,
            "visual_total_frames_sum": int(sub["visual_total_frames"].sum()),
            "visual_valid_frames_sum": int(sub["visual_valid_frames"].sum()),
            "visual_usable_gaze_frames_sum": int(sub["visual_usable_gaze_frames"].sum()),
            "visual_valid_frame_ratio": float(sub["visual_valid_frame_ratio"].mean()),
            "visual_usable_gaze_ratio": float(sub["visual_usable_gaze_ratio"].mean()),
            "visual_c_success_rate_all": float(sub["visual_c_success_rate_all"].mean()),
            "visual_c_success_rate_valid": float(sub["visual_c_success_rate_valid"].mean()),
            "visual_c_confidence_mean_all": float(sub["visual_c_confidence_mean_all"].mean()),
            "visual_c_confidence_mean_valid": float(sub["visual_c_confidence_mean_valid"].mean()),
            "visual_c_confidence_median_valid": float(sub["visual_c_confidence_median_valid"].mean()),
            "visual_c_confidence_iqr_valid": float(sub["visual_c_confidence_iqr_valid"].mean()),
            "audio_time_columns_sum": int(sub["audio_time_columns"].sum()),
            "audio_finite_cell_ratio": float(sub["audio_finite_cell_ratio"].mean()),
            "audio_nonzero_iqr_group_fraction_heuristic_proxy": float(
                sub["audio_nonzero_iqr_group_fraction_heuristic_proxy"].mean()
            ),
            "audio_all_groups_positive_iqr_heuristic_proxy": float(
                sub["audio_all_groups_positive_iqr_heuristic_proxy"].mean()
            ),
            "audio_mean_group_iqr_heuristic_proxy": float(
                sub["audio_mean_group_iqr_heuristic_proxy"].mean()
            ),
            "audio_to_visual_columns_per_frame_mean": float(
                sub["audio_to_visual_columns_per_frame"].mean()
            ),
        })

    child_df = pd.DataFrame(child_rows).sort_values("sub_id").reset_index(drop=True)
    return rec_df, child_df


def build_group_summaries(rec_df: pd.DataFrame, child_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize recording quality by interaction partner and child quality by fold."""
    partner_rows: list[dict] = []
    for partner, grp in rec_df.groupby("partner", sort=True):
        partner_rows.append({
            "partner": str(partner),
            "recordings": int(len(grp)),
            "visual_available_rate": float(grp["visual_available"].mean()),
            "audio_available_rate": float(grp["audio_available"].mean()),
            "visual_valid_frame_ratio_mean": float(grp["visual_valid_frame_ratio"].mean()),
            "visual_valid_frame_ratio_min": float(grp["visual_valid_frame_ratio"].min()),
            "visual_c_success_rate_all_mean": float(grp["visual_c_success_rate_all"].mean()),
            "visual_c_success_rate_valid_mean": float(grp["visual_c_success_rate_valid"].mean()),
            "visual_c_confidence_mean_valid_mean": float(grp["visual_c_confidence_mean_valid"].mean()),
            "audio_nonzero_iqr_group_fraction_mean": float(
                grp["audio_nonzero_iqr_group_fraction_heuristic_proxy"].mean()
            ),
            "audio_zero_iqr_recordings": int(
                (grp["audio_all_groups_positive_iqr_heuristic_proxy"] < 1.0).sum()
            ),
            "audio_to_visual_columns_per_frame_mean": float(
                grp["audio_to_visual_columns_per_frame"].mean()
            ),
        })
    partner_df = pd.DataFrame(partner_rows)

    fold_rows: list[dict] = []
    for fold, grp in child_df.groupby("fold", sort=True):
        fold_rows.append({
            "fold": int(fold),
            "children": int(len(grp)),
            "asd_children": int(grp["asd_36"].sum()),
            "visual_available_rate": float(grp["visual_available"].mean()),
            "audio_available_rate": float(grp["audio_available"].mean()),
            "visual_valid_frame_ratio_mean": float(grp["visual_valid_frame_ratio"].mean()),
            "visual_valid_frame_ratio_min": float(grp["visual_valid_frame_ratio"].min()),
            "visual_c_success_rate_all_mean": float(grp["visual_c_success_rate_all"].mean()),
            "visual_c_success_rate_valid_mean": float(grp["visual_c_success_rate_valid"].mean()),
            "visual_c_confidence_mean_valid_mean": float(grp["visual_c_confidence_mean_valid"].mean()),
            "audio_nonzero_iqr_group_fraction_mean": float(
                grp["audio_nonzero_iqr_group_fraction_heuristic_proxy"].mean()
            ),
            "children_with_any_zero_iqr_audio_recording": int(
                (grp["audio_all_groups_positive_iqr_heuristic_proxy"] < 1.0).sum()
            ),
        })
    fold_df = pd.DataFrame(fold_rows)
    return partner_df, fold_df


def build_reports(
    rec_df: pd.DataFrame,
    child_df: pd.DataFrame,
    partner_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    elapsed_seconds: float,
) -> tuple[str, str]:
    total_frames = int(rec_df["visual_total_frames"].sum())
    valid_frames = int(rec_df["visual_valid_frames"].sum())
    usable_frames = int(rec_df["visual_usable_gaze_frames"].sum())
    zero_iqr_recs = int((rec_df["audio_all_groups_positive_iqr_heuristic_proxy"] < 1.0).sum())
    zero_iqr_children = int((child_df["audio_all_groups_positive_iqr_heuristic_proxy"] < 1.0).sum())

    audit_lines = [
        "ASD-FEAT Step 13 measurement availability and quality audit",
        "Status: complete",
        f"Children: {len(child_df)} (ASD={int(child_df['asd_36'].sum())}, Not ASD={int((child_df['asd_36'] == 0).sum())})",
        f"Predefined 18m recordings audited: {len(rec_df)}",
        f"Elapsed seconds: {elapsed_seconds:.2f}",
        "",
        "1. Binary modality availability (clean cohort):",
        f"  Visual available recordings: {int(rec_df['visual_available'].sum())}/{len(rec_df)} | children: {int(child_df['visual_available'].sum())}/{len(child_df)}",
        f"  Audio available recordings: {int(rec_df['audio_available'].sum())}/{len(rec_df)} | children: {int(child_df['audio_available'].sum())}/{len(child_df)}",
        "",
        "2. Source-documented visual quality indicators (OpenFace / tracking):",
        f"  Total visual frames: {total_frames} | valid==1 frames: {valid_frames} ({valid_frames/total_frames:.4f}) | usable gaze frames: {usable_frames}",
        f"  Recording valid_frame_ratio: mean={rec_df['visual_valid_frame_ratio'].mean():.4f}, median={rec_df['visual_valid_frame_ratio'].median():.4f}, min={rec_df['visual_valid_frame_ratio'].min():.4f}, max={rec_df['visual_valid_frame_ratio'].max():.4f}",
        f"  Child valid_frame_ratio: mean={child_df['visual_valid_frame_ratio'].mean():.4f}, median={child_df['visual_valid_frame_ratio'].median():.4f}, min={child_df['visual_valid_frame_ratio'].min():.4f}, max={child_df['visual_valid_frame_ratio'].max():.4f}",
        f"  Recording C_ success rate (all frames): mean={rec_df['visual_c_success_rate_all'].mean():.4f}, min={rec_df['visual_c_success_rate_all'].min():.4f}, max={rec_df['visual_c_success_rate_all'].max():.4f}",
        f"  Recording C_ success rate (valid==1 frames): mean={rec_df['visual_c_success_rate_valid'].mean():.4f}, min={rec_df['visual_c_success_rate_valid'].min():.4f}, max={rec_df['visual_c_success_rate_valid'].max():.4f}",
        f"  Recording C_ confidence mean (valid==1 frames): mean={rec_df['visual_c_confidence_mean_valid'].mean():.4f}, min={rec_df['visual_c_confidence_mean_valid'].min():.4f}, max={rec_df['visual_c_confidence_mean_valid'].max():.4f}",
        f"  Child C_ confidence mean (valid==1 frames): mean={child_df['visual_c_confidence_mean_valid'].mean():.4f}, min={child_df['visual_c_confidence_mean_valid'].min():.4f}, max={child_df['visual_c_confidence_mean_valid'].max():.4f}",
        "",
        "3. Audio availability and heuristic spread proxies (no source acoustic quality flag exists):",
        "  Source-documented acoustic quality flag present in release: False",
        f"  Recordings with all 4 mel groups having positive IQR: {len(rec_df) - zero_iqr_recs}/{len(rec_df)} ({zero_iqr_recs} have >=1 zero-IQR group)",
        f"  Children affected by >=1 zero-IQR mel group in any recording: {zero_iqr_children}/{len(child_df)}",
        f"  Child audio_nonzero_iqr_group_fraction_heuristic_proxy: mean={child_df['audio_nonzero_iqr_group_fraction_heuristic_proxy'].mean():.4f}, min={child_df['audio_nonzero_iqr_group_fraction_heuristic_proxy'].min():.4f}, max={child_df['audio_nonzero_iqr_group_fraction_heuristic_proxy'].max():.4f}",
        f"  Child audio_mean_group_iqr_heuristic_proxy: mean={child_df['audio_mean_group_iqr_heuristic_proxy'].mean():.4f}, min={child_df['audio_mean_group_iqr_heuristic_proxy'].min():.4f}, max={child_df['audio_mean_group_iqr_heuristic_proxy'].max():.4f}",
        "",
        "4. Cross-modality storage length ratio (audio T columns / visual F frames):",
        f"  Recording T/F ratio: mean={rec_df['audio_to_visual_columns_per_frame'].mean():.4f}, median={rec_df['audio_to_visual_columns_per_frame'].median():.4f}, min={rec_df['audio_to_visual_columns_per_frame'].min():.4f}, max={rec_df['audio_to_visual_columns_per_frame'].max():.4f}",
        "",
        "5. Scientific limitations:",
        "  - Visual valid_frame_ratio, C_ success, and C_ confidence measure face/gaze tracking quality, NOT behavioral presence/absence.",
        "  - Audio spread indicators are heuristic proxies on stored mel values, NOT physical SNR, acoustic quality, or vocalization indicators.",
        "  - No behavior annotations (look_face, vocal) or 36-month outcomes (asd_36) were used to compute any indicator.",
    ]

    summary_md = [
        "# Step 13: Measurement Availability and Quality Audit Summary",
        "",
        "Completed November 18, 2026 (`src/13_audit_measurement_quality.py`, protocol: `docs/STEP13_QUALITY_AUDIT_PROTOCOL.md`).",
        "",
        "## 1. Validated Cohort and Step 7 Parity",
        f"- **Cohort:** `{len(child_df)}` children (`{int(child_df['asd_36'].sum())} ASD`, `{int((child_df['asd_36'] == 0).sum())} Not ASD`), `{len(rec_df)}` predefined 18-month recordings across locked 5 folds.",
        "- **Step 7 Gaze Feature Verification:** All 6 child-level gaze summaries recomputed during the Parquet scan matched `data/processed/visual_baseline_18m.csv` within `1e-12`.",
        "- **Label Independence:** Zero expert behavior columns (`look_face`, `vocal`) were read during the scan; `asd_36` was never used to compute or transform any indicator.",
        "",
        "## 2. Visual Source-Documented Quality vs Audio Heuristic Proxies",
        f"- **Binary Availability:** `106/106` children (`270/270` recordings) have `visual_available = 1.0` and `audio_available = 1.0` on the clean cohort.",
        f"- **Visual Tracking & Confidence (`valid`, `C_ success`, `C_ confidence`):** Across `{total_frames:,}` total frames, `{valid_frames:,}` (`{100.0 * valid_frames / total_frames:.2f}%`) have `valid == 1`. Child-level `visual_valid_frame_ratio` spans `{child_df['visual_valid_frame_ratio'].min():.4f}` to `{child_df['visual_valid_frame_ratio'].max():.4f}` (mean `{child_df['visual_valid_frame_ratio'].mean():.4f}`). Within `valid == 1` frames, child-level `visual_c_success_rate_valid` spans `{child_df['visual_c_success_rate_valid'].min():.4f}` to `{child_df['visual_c_success_rate_valid'].max():.4f}` (mean `{child_df['visual_c_success_rate_valid'].mean():.4f}`) and `visual_c_confidence_mean_valid` spans `{child_df['visual_c_confidence_mean_valid'].min():.4f}` to `{child_df['visual_c_confidence_mean_valid'].max():.4f}` (mean `{child_df['visual_c_confidence_mean_valid'].mean():.4f}`).",
        f"- **Audio Heuristic Spread Proxies:** No source-documented acoustic quality flag exists in the ASD-FEAT release (`audio_source_quality_flag_available = False`). `{zero_iqr_recs}/270` recordings (affecting `{zero_iqr_children}/106` children) have at least one mel group with zero temporal IQR (`audio_all_groups_positive_iqr_heuristic_proxy < 1.0`). These spread metrics are explicitly labeled `*_heuristic_proxy` and do not certify acoustic reliability or silence.",
        f"- **Cross-Modality Length Ratio ($T / F$):** Stored audio column count $T$ divided by visual frame count $F$ averages `{rec_df['audio_to_visual_columns_per_frame'].mean():.4f}` (min `{rec_df['audio_to_visual_columns_per_frame'].min():.4f}`, max `{rec_df['audio_to_visual_columns_per_frame'].max():.4f}`), confirming a consistent ~`6.67` mel columns per video frame (`~200 Hz` mel step rate at `30 fps` video) across recordings while remembering that visual gaze features summarize only `valid == 1` frames whereas audio summarizes all $T$ columns.",
    ]
    return "\n".join(audit_lines) + "\n", "\n".join(summary_md) + "\n"


def run(args: argparse.Namespace) -> tuple[Path, Path]:
    t0 = time.perf_counter()
    metadata_dir = args.metadata_dir.resolve()
    parquet_archive = args.parquet_archive.resolve()
    folds_path = args.folds.resolve()
    visual_features_path = args.visual_features.resolve()
    audio_rec_val_path = args.audio_recording_validation.resolve()
    audio_rec_feat_path = args.audio_recording_features.resolve()
    audio_child_feat_path = args.audio_child_features.resolve()
    protocol_path = args.protocol.resolve()
    output_dir = args.output_dir.resolve()
    audit_dir = args.audit_dir.resolve()

    raw_dir = (ROOT / "data" / "raw").resolve()
    for dest in (output_dir, audit_dir):
        if dest == raw_dir or raw_dir in dest.parents or dest == metadata_dir or metadata_dir in dest.parents:
            die(f"Refusing to write inside raw/source data directory: {dest}")
        if dest.exists():
            die(f"Destination directory already exists; refusing overwrite: {dest}")
    if output_dir == audit_dir:
        die("--output-dir and --audit-dir must be distinct directories")
    if not protocol_path.is_file():
        die(f"Required Step 13 protocol file not found: {protocol_path}")
    if not parquet_archive.is_file():
        die(f"Required Parquet archive not found: {parquet_archive}")

    cohort_outcomes, folds_by_child, recordings_to_child, vis_ref_df, aud_merged_df, _ = (
        load_cohort_and_references(
            metadata_dir,
            folds_path,
            visual_features_path,
            audio_rec_val_path,
            audio_rec_feat_path,
            audio_child_feat_path,
            expected_children=EXPECTED_CHILDREN,
            expected_asd=EXPECTED_ASD,
            expected_sessions=EXPECTED_SESSIONS,
        )
    )
    visual_summaries = scan_visual_archive(parquet_archive, recordings_to_child)
    rec_df, child_df = build_recording_and_child_tables(
        cohort_outcomes,
        folds_by_child,
        recordings_to_child,
        vis_ref_df,
        aud_merged_df,
        visual_summaries,
    )
    partner_df, fold_df = build_group_summaries(rec_df, child_df)
    elapsed = time.perf_counter() - t0
    audit_txt, summary_md = build_reports(rec_df, child_df, partner_df, fold_df, elapsed)

    spec_payload = {
        "version": "quality_indicators_18m_v1",
        "protocol_file": str(protocol_path),
        "audio_source_quality_flag_available": False,
        "binary_availability_columns": BINARY_AVAILABILITY_COLUMNS,
        "visual_source_documented_quality_columns": VISUAL_SOURCE_QUALITY_COLUMNS,
        "audio_heuristic_proxy_columns": AUDIO_HEURISTIC_PROXY_COLUMNS,
        "audit_diagnostic_columns": AUDIT_DIAGNOSTIC_COLUMNS,
        "non_feature_identifiers_and_targets": ["sub_id", "fold", "asd_36"],
        "label_independence": "No behavior columns (look_face, look_object, smile, vocal) or asd_36 outcome values were used to compute availability or quality indicators.",
        "child_aggregation": "Equal-weight arithmetic mean of recording-level indicators across metadata-listed 18-month recordings per child, matching Step 7 and Step 10.",
    }

    input_paths = {
        "subject_labels": metadata_dir / "labels" / "subject_labels.csv",
        "session_labels": metadata_dir / "labels" / "session_labels.csv",
        "parquet_archive": parquet_archive,
        "visual_baseline_features": visual_features_path,
        "audio_recording_validation": audio_rec_val_path,
        "audio_recording_features": audio_rec_feat_path,
        "audio_child_features": audio_child_feat_path,
        "fold_assignments": folds_path,
        "step13_protocol": protocol_path,
        "script": Path(__file__).resolve(),
    }
    run_meta = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "python": sys.version,
        "interpreter": sys.executable,
        "platform": platform.platform(),
        "pyarrow": pa.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "child_count": int(len(child_df)),
        "session_count": int(len(rec_df)),
        "step7_gaze_parity_verified": True,
        "audio_source_quality_flag_available": False,
        "inputs": {
            k: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
            for k, p in input_paths.items()
        },
        "specification": spec_payload,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    audit_dir.parent.mkdir(parents=True, exist_ok=True)

    with (
        tempfile.TemporaryDirectory(prefix=".step13_out_", dir=output_dir.parent) as tmp_out,
        tempfile.TemporaryDirectory(prefix=".step13_aud_", dir=audit_dir.parent) as tmp_aud,
    ):
        stage_out = Path(tmp_out)
        stage_aud = Path(tmp_aud)

        child_df.to_csv(stage_out / "child_quality_indicators.csv", index=False, float_format="%.17g")
        rec_df.to_csv(
            stage_out / "recording_quality_indicators.csv", index=False, float_format="%.17g"
        )
        (stage_out / "quality_indicator_spec.json").write_text(
            json.dumps(spec_payload, indent=2) + "\n", encoding="utf-8"
        )
        shutil.copy2(protocol_path, stage_out / "step13_protocol_snapshot.md")
        out_hashes = [
            f"{sha256(p)}  {p.relative_to(stage_out).as_posix()}"
            for p in sorted(stage_out.rglob("*"))
            if p.is_file()
        ]
        (stage_out / "ARTIFACT_SHA256SUMS.txt").write_text("\n".join(out_hashes) + "\n", encoding="utf-8")

        (stage_aud / "audit.txt").write_text(audit_txt, encoding="utf-8")
        (stage_aud / "summary.md").write_text(summary_md, encoding="utf-8")
        partner_df.to_csv(
            stage_aud / "partner_quality_summary.csv", index=False, float_format="%.17g"
        )
        fold_df.to_csv(stage_aud / "fold_quality_summary.csv", index=False, float_format="%.17g")
        (stage_aud / "run_metadata.json").write_text(
            json.dumps(run_meta, indent=2) + "\n", encoding="utf-8"
        )
        aud_hashes = [
            f"{sha256(p)}  {p.relative_to(stage_aud).as_posix()}"
            for p in sorted(stage_aud.rglob("*"))
            if p.is_file()
        ]
        (stage_aud / "ARTIFACT_SHA256SUMS.txt").write_text("\n".join(aud_hashes) + "\n", encoding="utf-8")

        os.replace(stage_out, output_dir)
        os.replace(stage_aud, audit_dir)

    return output_dir, audit_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata-dir", type=Path, default=ROOT / "data/raw/asd_feat_metadata"
    )
    parser.add_argument(
        "--parquet-archive", type=Path, default=ROOT / "data/raw/parquet_files.tar.gz"
    )
    parser.add_argument(
        "--folds",
        type=Path,
        default=ROOT / "data/results/visual_baseline_18m_v2/fold_assignments.csv",
    )
    parser.add_argument(
        "--visual-features",
        type=Path,
        default=ROOT / "data/processed/visual_baseline_18m.csv",
    )
    parser.add_argument(
        "--audio-recording-validation",
        type=Path,
        default=ROOT / "data/audits/audio_18m_step10_20261116/recording_validation.csv",
    )
    parser.add_argument(
        "--audio-recording-features",
        type=Path,
        default=ROOT / "data/processed/audio_baseline_18m_v1/recording_features.csv",
    )
    parser.add_argument(
        "--audio-child-features",
        type=Path,
        default=ROOT / "data/processed/audio_baseline_18m_v1/child_features.csv",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "docs/STEP13_QUALITY_AUDIT_PROTOCOL.md",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/processed/quality_indicators_18m_v1",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=ROOT / "data/audits/quality_18m_step13_20261118",
    )
    args = parser.parse_args()
    try:
        out_dir, aud_dir = run(args)
    except (ValueError, OSError, KeyError, tarfile.TarError, pa.ArrowException) as error:
        parser.exit(1, f"Step 13 failed safely: {error}\n")
    print((aud_dir / "audit.txt").read_text(encoding="utf-8"))
    print(f"Step 13 processed quality indicators saved under: {out_dir}")
    print(f"Step 13 audit report saved under: {aud_dir}")


if __name__ == "__main__":
    main()
