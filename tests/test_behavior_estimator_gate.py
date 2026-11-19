"""Synthetic unit tests for Step 14 conditional behavior-estimator gate and auxiliary OOF estimators."""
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

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "14_evaluate_behavior_estimator_gate.py"
SPEC = importlib.util.spec_from_file_location("step14_gate", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(module)
pa = module.pa
pq = module.pq


def _parquet_bytes(frame: pd.DataFrame) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), sink)
    return sink.getvalue().to_pybytes()


class BehaviorGateStep14Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.protocol = self.base / "STEP14_BEHAVIOR_GATE_PROTOCOL.md"
        self.protocol.write_text("# synthetic Step 14 protocol\n", encoding="utf-8")
        self._build_fixture()

    def _build_fixture(self, perturb_fold1_behavior: bool = False):
        rng = np.random.default_rng(1414)
        n_children = 10
        ids = [f"sub-{i:04d}" for i in range(n_children)]
        folds = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=int)
        y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=int)

        vis_df = pd.DataFrame({"sub_id": ids, "asd_36": ["ASD" if v else "Not ASD" for v in y]})
        for col in module.VISUAL_FEATURES:
            vis_df[col] = rng.normal(0.0, 1.0, size=n_children)
        vis_df.to_csv(self.base / "visual_baseline_18m.csv", index=False)

        aud_df = pd.DataFrame({"sub_id": ids, "asd_36": ["ASD" if v else "Not ASD" for v in y]})
        for col in module.AUDIO_FEATURES:
            aud_df[col] = rng.normal(-35.0, 4.0, size=n_children)
        aud_df.to_csv(self.base / "child_features.csv", index=False)

        pd.DataFrame({"sub_id": ids, "fold": folds, "asd_36": y}).to_csv(
            self.base / "fold_assignments.csv", index=False
        )

        rec_q_rows = []
        parquet_tables = {}
        for idx, cid in enumerate(ids):
            stem = f"{cid}_18_Examiner"
            # 10 frames per recording: 8 valid==1, 2 valid==0
            lf = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
            vo = [1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
            if perturb_fold1_behavior and folds[idx] == 1:
                lf = [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
                vo = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
            df_p = pd.DataFrame({
                "valid": [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
                "C_ success": [1, 0, 1, 1, 1, 1, 1, 1, 0, 1],
                "look_face": lf,
                "vocal": vo,
            })
            parquet_tables[stem] = df_p
            rec_q_rows.append({
                "full_session_stem": stem,
                "sub_id": cid,
                "partner": "Examiner",
                "fold": int(folds[idx]),
                "asd_36": int(y[idx]),
                "visual_total_frames": 10,
                "visual_valid_frames": 8,
            })

        pd.DataFrame(rec_q_rows).to_csv(
            self.base / "recording_quality_indicators.csv", index=False
        )
        self._write_archive(parquet_tables)

    def _write_archive(self, tables: dict[str, pd.DataFrame]):
        with tarfile.open(self.base / "parquet_files.tar.gz", mode="w:gz") as tar:
            for stem, df in tables.items():
                payload = _parquet_bytes(df)
                info = tarfile.TarInfo(name=f"parquet_files/{stem}.parquet")
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))

    def _args(self, suffix="a"):
        return argparse.Namespace(
            parquet_archive=self.base / "parquet_files.tar.gz",
            visual_input=self.base / "visual_baseline_18m.csv",
            audio_input=self.base / "child_features.csv",
            folds=self.base / "fold_assignments.csv",
            recording_quality=self.base / "recording_quality_indicators.csv",
            protocol=self.protocol,
            processed_dir=self.base / f"proc_{suffix}",
            results_dir=self.base / f"res_{suffix}",
            audit_dir=self.base / f"aud_{suffix}",
        )

    def _run_patched(self, suffix="a"):
        with (
            mock.patch.object(module, "EXPECTED_CHILDREN", 10),
            mock.patch.object(module, "EXPECTED_ASD", 5),
            mock.patch.object(module, "EXPECTED_SESSIONS", 10),
        ):
            return module.run(self._args(suffix))

    def test_gate_decision_and_complete_oof_outputs(self):
        proc_dir, res_dir, aud_dir = self._run_patched("ok")
        metrics = json.loads((res_dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertFalse(metrics["gate_decision"]["three_state_absence_verified"])
        self.assertEqual(
            metrics["gate_decision"]["gate_status"], "UNVERIFIED_ENCODED_NEGATIVE_ONLY"
        )
        oof = pd.read_csv(res_dir / "oof_behavior_predictions.csv")
        self.assertEqual(len(oof), 10)
        self.assertTrue(oof["oof_pred_look_face_encoded_rate"].between(0.0, 1.0).all())
        self.assertTrue(oof["oof_pred_vocal_encoded_rate"].between(0.0, 1.0).all())

        inner = pd.read_csv(res_dir / "inner_oof_behavior_predictions.csv")
        self.assertEqual(len(inner), 10 * 4)
        self.assertTrue((aud_dir / "summary.md").is_file())
        self.assertTrue((proc_dir / "child_encoded_behavior_targets.csv").is_file())

    def test_held_out_behavior_annotations_never_leak_into_fold_predictions(self):
        # Changing Fold 1's actual behavior annotations must have ZERO effect on Fold 1's OOF predictions!
        _, res1, _ = self._run_patched("base")
        oof1 = pd.read_csv(res1 / "oof_behavior_predictions.csv")

        self._build_fixture(perturb_fold1_behavior=True)
        _, res2, _ = self._run_patched("perturbed")
        oof2 = pd.read_csv(res2 / "oof_behavior_predictions.csv")

        f1_a = oof1[oof1["fold"] == 1]
        f1_b = oof2[oof2["fold"] == 1]
        np.testing.assert_allclose(
            f1_a["oof_pred_look_face_encoded_rate"].to_numpy(),
            f1_b["oof_pred_look_face_encoded_rate"].to_numpy(),
            rtol=0.0,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            f1_a["oof_pred_vocal_encoded_rate"].to_numpy(),
            f1_b["oof_pred_vocal_encoded_rate"].to_numpy(),
            rtol=0.0,
            atol=1e-14,
        )

    def test_overwrite_protection(self):
        self._run_patched("dup")
        with self.assertRaisesRegex(ValueError, "refusing overwrite"):
            self._run_patched("dup")


if __name__ == "__main__":
    unittest.main(verbosity=2)
