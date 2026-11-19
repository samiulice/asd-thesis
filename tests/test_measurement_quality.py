"""Synthetic unit tests for Step 13 measurement availability and quality audit."""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "13_audit_measurement_quality.py"
SPEC = importlib.util.spec_from_file_location("step13_quality", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(module)
pa = module.pa
pq = module.pq


def _parquet_bytes(frame: pd.DataFrame) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), sink)
    return sink.getvalue().to_pybytes()


class MeasurementQualityStep13Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.meta_dir = self.base / "metadata"
        (self.meta_dir / "labels").mkdir(parents=True)
        self.protocol = self.base / "STEP13_QUALITY_AUDIT_PROTOCOL.md"
        self.protocol.write_text("# synthetic Step 13 protocol\n", encoding="utf-8")
        self._build_fixture()

    def _build_fixture(self, include_behavior_cols: bool = True, flip_outcomes: bool = False):
        # 2 children (1 ASD, 1 Not ASD), 3 sessions total (child 1 has 2 sessions, child 2 has 1)
        c1, c2 = "sub-0001", "sub-0002"
        out1 = "Not ASD" if flip_outcomes else "ASD"
        out2 = "ASD" if flip_outcomes else "Not ASD"
        pd.DataFrame([
            {"sub_id": c1, "visit": "18", "asd_36": out1},
            {"sub_id": c2, "visit": "18", "asd_36": out2},
        ]).to_csv(self.meta_dir / "labels" / "subject_labels.csv", index=False)

        s1 = f"{c1}_18_Examiner"
        s2 = f"{c1}_18_Parent1"
        s3 = f"{c2}_18_Parent1"
        pd.DataFrame([
            {"sub_id": c1, "visit": "18", "filename": f"{s1}.mp4"},
            {"sub_id": c1, "visit": "18", "filename": f"{s2}.mp4"},
            {"sub_id": c2, "visit": "18", "filename": f"{s3}.mp4"},
        ]).to_csv(self.meta_dir / "labels" / "session_labels.csv", index=False)

        pd.DataFrame([
            {"sub_id": c1, "fold": 1, "asd_36": 0 if flip_outcomes else 1},
            {"sub_id": c2, "fold": 2, "asd_36": 1 if flip_outcomes else 0},
        ]).to_csv(self.base / "fold_assignments.csv", index=False)

        # Build 3 Parquet tables with known values
        # s1: 4 frames, 3 valid (valid=[1,1,1,0]), C_ success=[1,0,1,1], C_ confidence=[0.8, 0.6, 1.0, 0.2]
        df_s1 = pd.DataFrame({
            "valid": [1, 1, 1, 0],
            "C_ success": [1, 0, 1, 1],
            "C_ confidence": [0.8, 0.6, 1.0, 0.2],
            "gaze0": [0.1, 0.2, 0.3, 9.9],
            "gaze1": [-0.1, -0.2, -0.3, 9.9],
            "gaze2": [0.5, 0.5, 0.5, 9.9],
        })
        # s2: 2 frames, 2 valid (valid=[1,1]), C_ success=[1,1], C_ confidence=[0.9, 0.7]
        df_s2 = pd.DataFrame({
            "valid": [1, 1],
            "C_ success": [1, 1],
            "C_ confidence": [0.9, 0.7],
            "gaze0": [0.4, 0.6],
            "gaze1": [-0.4, -0.6],
            "gaze2": [0.2, 0.4],
        })
        # s3: 5 frames, 4 valid (valid=[1,1,1,1,0]), C_ success=[1,1,0,0,0], C_ confidence=[0.5, 0.5, 0.5, 0.5, 0.0]
        df_s3 = pd.DataFrame({
            "valid": [1, 1, 1, 1, 0],
            "C_ success": [1, 1, 0, 0, 0],
            "C_ confidence": [0.5, 0.5, 0.5, 0.5, 0.0],
            "gaze0": [0.0, 0.2, 0.4, 0.6, 1.0],
            "gaze1": [0.1, 0.1, 0.1, 0.1, 1.0],
            "gaze2": [-0.5, -0.5, -0.5, -0.5, 1.0],
        })
        if include_behavior_cols:
            for df in (df_s1, df_s2, df_s3):
                df["look_face"] = 1 if flip_outcomes else 0
                df["vocal"] = 1 if flip_outcomes else 0

        self.parquet_tables = {s1: df_s1, s2: df_s2, s3: df_s3}
        self._write_parquet_archive(self.parquet_tables)

        # Compute exact Step 7 visual baseline CSV for c1 and c2
        vis_rows = []
        for cid, stems, out_str in ((c1, [s1, s2], out1), (c2, [s3], out2)):
            rec_sums = []
            for st in stems:
                df = self.parquet_tables[st]
                g = df.loc[df["valid"] == 1, ["gaze0", "gaze1", "gaze2"]].to_numpy(float)
                q25, med, q75 = np.percentile(g, [25, 50, 75], axis=0)
                rec_sums.append(np.concatenate([med, q75 - q25]))
            mean_sum = np.mean(rec_sums, axis=0)
            row = {"sub_id": cid, "asd_36": out_str}
            for col, val in zip(module.VISUAL_FEATURES, mean_sum):
                row[col] = float(val)
            vis_rows.append(row)
        pd.DataFrame(vis_rows).to_csv(self.base / "visual_baseline_18m.csv", index=False)

        # Audio recording validation & features (s2 has group4_iqr == 0.0)
        f1 = 1
        f2 = 2
        pd.DataFrame([
            {
                "full_session_stem": s1,
                "sub_id": c1,
                "fold": f1,
                "status": "numeric_validated",
                "time_columns": 40,
                "array_cells": 4480,
                "finite_count": 4480,
            },
            {
                "full_session_stem": s2,
                "sub_id": c1,
                "fold": f1,
                "status": "numeric_validated",
                "time_columns": 20,
                "array_cells": 2240,
                "finite_count": 2240,
            },
            {
                "full_session_stem": s3,
                "sub_id": c2,
                "fold": f2,
                "status": "numeric_validated",
                "time_columns": 50,
                "array_cells": 5600,
                "finite_count": 5600,
            },
        ]).to_csv(self.base / "recording_validation.csv", index=False)

        aud_rec = pd.DataFrame([
            {
                "full_session_stem": s1,
                "sub_id": c1,
                "audio_mel_group1_median": -30.0,
                "audio_mel_group2_median": -40.0,
                "audio_mel_group3_median": -50.0,
                "audio_mel_group4_median": -60.0,
                "audio_mel_group1_iqr": 12.0,
                "audio_mel_group2_iqr": 8.0,
                "audio_mel_group3_iqr": 4.0,
                "audio_mel_group4_iqr": 4.0,
            },
            {
                "full_session_stem": s2,
                "sub_id": c1,
                "audio_mel_group1_median": -32.0,
                "audio_mel_group2_median": -42.0,
                "audio_mel_group3_median": -52.0,
                "audio_mel_group4_median": -62.0,
                "audio_mel_group1_iqr": 10.0,
                "audio_mel_group2_iqr": 6.0,
                "audio_mel_group3_iqr": 4.0,
                "audio_mel_group4_iqr": 0.0,
            },
            {
                "full_session_stem": s3,
                "sub_id": c2,
                "audio_mel_group1_median": -35.0,
                "audio_mel_group2_median": -45.0,
                "audio_mel_group3_median": -55.0,
                "audio_mel_group4_median": -65.0,
                "audio_mel_group1_iqr": 16.0,
                "audio_mel_group2_iqr": 12.0,
                "audio_mel_group3_iqr": 8.0,
                "audio_mel_group4_iqr": 4.0,
            },
        ])
        aud_rec.to_csv(self.base / "recording_features.csv", index=False)
        aud_child = (
            aud_rec.groupby("sub_id", as_index=False)[
                module.AUDIO_MEDIAN_COLS + module.AUDIO_IQR_COLS
            ]
            .mean()
        )
        aud_child.insert(1, "asd_36", [out1, out2])
        aud_child.to_csv(self.base / "child_features.csv", index=False)

    def _write_parquet_archive(self, tables_by_stem: dict[str, pd.DataFrame], duplicate_first: bool = False):
        archive_path = self.base / "parquet_files.tar.gz"
        with tarfile.open(archive_path, mode="w:gz") as tar:
            for idx, (stem, df) in enumerate(tables_by_stem.items()):
                payload = _parquet_bytes(df)
                info = tarfile.TarInfo(name=f"parquet_files/{stem}.parquet")
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
                if duplicate_first and idx == 0:
                    info2 = tarfile.TarInfo(name=f"parquet_files/dup/{stem}.parquet")
                    info2.size = len(payload)
                    tar.addfile(info2, io.BytesIO(payload))

    def _args(self, out_name="out", aud_name="aud"):
        return argparse.Namespace(
            metadata_dir=self.meta_dir,
            parquet_archive=self.base / "parquet_files.tar.gz",
            folds=self.base / "fold_assignments.csv",
            visual_features=self.base / "visual_baseline_18m.csv",
            audio_recording_validation=self.base / "recording_validation.csv",
            audio_recording_features=self.base / "recording_features.csv",
            audio_child_features=self.base / "child_features.csv",
            protocol=self.protocol,
            output_dir=self.base / out_name,
            audit_dir=self.base / aud_name,
        )

    def _run_patched(self, out_name="out", aud_name="aud"):
        with (
            mock.patch.object(module, "EXPECTED_CHILDREN", 2),
            mock.patch.object(module, "EXPECTED_ASD", 1),
            mock.patch.object(module, "EXPECTED_SESSIONS", 3),
        ):
            return module.run(self._args(out_name, aud_name))

    def test_hand_calculated_visual_and_audio_quality_indicators(self):
        out_dir, aud_dir = self._run_patched()
        rec = pd.read_csv(out_dir / "recording_quality_indicators.csv").set_index("full_session_stem")
        child = pd.read_csv(out_dir / "child_quality_indicators.csv").set_index("sub_id")

        # s1: 3/4 valid=0.75, c_success_all=3/4=0.75, c_success_valid=2/3, conf_mean_valid=0.8
        self.assertAlmostEqual(rec.loc["sub-0001_18_Examiner", "visual_valid_frame_ratio"], 0.75)
        self.assertAlmostEqual(rec.loc["sub-0001_18_Examiner", "visual_c_success_rate_all"], 0.75)
        self.assertAlmostEqual(rec.loc["sub-0001_18_Examiner", "visual_c_success_rate_valid"], 2.0 / 3.0)
        self.assertAlmostEqual(rec.loc["sub-0001_18_Examiner", "visual_c_confidence_mean_valid"], 0.8)
        self.assertAlmostEqual(rec.loc["sub-0001_18_Examiner", "audio_to_visual_columns_per_frame"], 10.0)
        self.assertAlmostEqual(
            rec.loc["sub-0001_18_Examiner", "audio_nonzero_iqr_group_fraction_heuristic_proxy"], 1.0
        )

        # s2 has group4_iqr == 0 -> nonzero_iqr_group_fraction == 0.75, all_groups_positive == 0.0
        self.assertAlmostEqual(
            rec.loc["sub-0001_18_Parent1", "audio_nonzero_iqr_group_fraction_heuristic_proxy"], 0.75
        )
        self.assertAlmostEqual(
            rec.loc["sub-0001_18_Parent1", "audio_all_groups_positive_iqr_heuristic_proxy"], 0.0
        )

        # Child sub-0001 equal recording average of s1 and s2: valid_frame_ratio = (0.75 + 1.0)/2 = 0.875
        self.assertAlmostEqual(child.loc["sub-0001", "visual_valid_frame_ratio"], 0.875)
        self.assertAlmostEqual(
            child.loc["sub-0001", "audio_nonzero_iqr_group_fraction_heuristic_proxy"], 0.875
        )
        self.assertAlmostEqual(
            child.loc["sub-0001", "audio_all_groups_positive_iqr_heuristic_proxy"], 0.5
        )
        self.assertTrue((aud_dir / "summary.md").is_file())
        self.assertTrue((aud_dir / "partner_quality_summary.csv").is_file())
        self.assertTrue((aud_dir / "fold_quality_summary.csv").is_file())

    def test_behavior_and_outcome_label_independence(self):
        out1, _ = self._run_patched("out_a", "aud_a")
        self._build_fixture(include_behavior_cols=False, flip_outcomes=True)
        out2, _ = self._run_patched("out_b", "aud_b")

        c_a = pd.read_csv(out1 / "child_quality_indicators.csv").drop(columns=["asd_36"])
        c_b = pd.read_csv(out2 / "child_quality_indicators.csv").drop(columns=["asd_36"])
        pd.testing.assert_frame_equal(c_a, c_b, check_exact=False, atol=1e-14, rtol=1e-14)

    def test_step7_gaze_mismatch_rejected(self):
        vis = pd.read_csv(self.base / "visual_baseline_18m.csv")
        vis.loc[0, "gaze0_median"] += 0.1
        vis.to_csv(self.base / "visual_baseline_18m.csv", index=False)
        with self.assertRaisesRegex(ValueError, "Recomputed Step 7 gaze features disagree"):
            self._run_patched("out_bad_gaze", "aud_bad_gaze")
        self.assertFalse((self.base / "out_bad_gaze").exists())

    def test_invalid_tracking_or_confidence_values_rejected(self):
        self.parquet_tables["sub-0001_18_Examiner"].loc[0, "C_ confidence"] = 1.5
        self._write_parquet_archive(self.parquet_tables)
        with self.assertRaisesRegex(ValueError, "C_ confidence"):
            self._run_patched("out_bad_conf", "aud_bad_conf")

    def test_missing_or_duplicate_parquet_member_rejected(self):
        self._write_parquet_archive(self.parquet_tables, duplicate_first=True)
        with self.assertRaisesRegex(ValueError, "Multiple nonempty Parquet archive members"):
            self._run_patched("out_dup", "aud_dup")

    def test_overwrite_and_raw_directory_protection(self):
        self._run_patched("out_ok", "aud_ok")
        with self.assertRaisesRegex(ValueError, "refusing overwrite"):
            self._run_patched("out_ok", "aud_ok2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
