"""Synthetic unit tests for Step 15 quality- and availability-conditioned multimodal fusion."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "15_train_quality_conditioned_fusion.py"
SPEC = importlib.util.spec_from_file_location("step15_fusion", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(module)


def _compute_oof(df: pd.DataFrame, cols: list[str], y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    prob = np.full(len(y), np.nan, dtype=float)
    for f in range(1, 6):
        te = folds == f
        tr = ~te
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42),
        )
        pipe.fit(df.loc[tr, cols], y[tr])
        prob[te] = pipe.predict_proba(df.loc[te, cols])[:, 1]
    return prob


class QualityConditionedFusionStep15Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.protocol = self.base / "STEP15_QUALITY_CONDITIONED_FUSION_PROTOCOL.md"
        self.protocol.write_text("# synthetic Step 15 protocol\n", encoding="utf-8")
        self._build_fixture()

    def _build_fixture(self):
        rng = np.random.default_rng(1515)
        n = 106
        y = np.zeros(n, dtype=int)
        y[:20] = 1
        ids = [f"synthetic-{i:04d}" for i in range(n)]
        labels = ["ASD" if z == 1 else "Not ASD" for z in y]

        fold = np.empty(n, dtype=int)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for f, (_, test) in enumerate(splitter.split(np.zeros((n, 1)), y), 1):
            fold[test] = f
        self.manifest = pd.DataFrame({"sub_id": ids, "fold": fold, "asd_36": y})

        vis_data = {"sub_id": ids, "asd_36": labels}
        for i, col in enumerate(module.VISUAL_FEATURES):
            vis_data[col] = rng.normal(0.0, 1.0, size=n) + (0.25 * y if i == 0 else 0.0)
        self.visual = pd.DataFrame(vis_data)

        aud_data = {"sub_id": ids, "asd_36": labels}
        for i, col in enumerate(module.AUDIO_FEATURES):
            aud_data[col] = rng.normal(-35.0, 5.0, size=n) + (0.20 * y if i == 0 else 0.0)
        self.audio = pd.DataFrame(aud_data)

        qual_data = {
            "sub_id": ids,
            "fold": fold,
            "asd_36": y,
            "visual_valid_frame_ratio": rng.uniform(0.75, 1.0, size=n),
            "visual_c_success_rate_valid": rng.uniform(0.50, 0.98, size=n),
            "visual_c_confidence_mean_valid": rng.uniform(0.50, 0.92, size=n),
            "visual_c_confidence_iqr_valid": rng.uniform(0.05, 0.40, size=n),
            "audio_nonzero_iqr_group_fraction_heuristic_proxy": rng.choice(
                [0.75, 1.0], size=n, p=[0.2, 0.8]
            ),
            "audio_mean_group_iqr_heuristic_proxy": rng.uniform(2.0, 14.0, size=n),
        }
        self.quality = pd.DataFrame(qual_data)

        vis_p = _compute_oof(self.visual, module.VISUAL_FEATURES, y, fold)
        aud_p = _compute_oof(self.audio, module.AUDIO_FEATURES, y, fold)
        early_df = pd.concat(
            [self.visual[module.VISUAL_FEATURES], self.audio[module.AUDIO_FEATURES]], axis=1
        )
        early_p = _compute_oof(
            early_df, module.VISUAL_FEATURES + module.AUDIO_FEATURES, y, fold
        )
        self.step12_oof = pd.DataFrame({
            "sub_id": ids,
            "fold": fold,
            "asd_36": y,
            "visual_only_probability": vis_p,
            "audio_only_probability": aud_p,
            "early_fusion_lr_probability": early_p,
            "early_fusion_masked_lr_probability": early_p,
            "late_fusion_stacked_lr_probability": 0.5 * (vis_p + aud_p),
            "late_fusion_equal_mean_probability": 0.5 * (vis_p + aud_p),
        })

        self.step14_oof = pd.DataFrame({
            "sub_id": ids,
            "fold": fold,
            "asd_36": y,
            "oof_pred_look_face_encoded_rate": rng.uniform(0.05, 0.30, size=n),
            "oof_pred_vocal_encoded_rate": rng.uniform(0.05, 0.25, size=n),
            "actual_look_face_encoded_rate_valid_diagnostic_only": rng.uniform(0.0, 0.5, size=n),
            "actual_vocal_encoded_rate_valid_diagnostic_only": rng.uniform(0.0, 0.5, size=n),
        })

        inner_rows = []
        for outer_f in range(1, 6):
            for idx in range(n):
                if fold[idx] != outer_f:
                    inner_rows.append({
                        "outer_fold": outer_f,
                        "inner_fold": int(fold[idx]),
                        "sub_id": ids[idx],
                        "asd_36": int(y[idx]),
                        "inner_oof_pred_look_face_encoded_rate": float(
                            self.step14_oof.loc[idx, "oof_pred_look_face_encoded_rate"]
                        ),
                        "inner_oof_pred_vocal_encoded_rate": float(
                            self.step14_oof.loc[idx, "oof_pred_vocal_encoded_rate"]
                        ),
                    })
        self.step14_inner = pd.DataFrame(inner_rows)
        self.write_sources()

    def write_sources(self):
        self.visual.to_csv(self.base / "visual_features.csv", index=False)
        self.audio.to_csv(self.base / "audio_features.csv", index=False)
        self.quality.to_csv(self.base / "quality_indicators.csv", index=False)
        self.manifest.to_csv(self.base / "fold_assignments.csv", index=False)
        self.step12_oof.to_csv(self.base / "step12_oof.csv", index=False)
        self.step14_oof.to_csv(self.base / "step14_oof.csv", index=False)
        self.step14_inner.to_csv(self.base / "step14_inner.csv", index=False)

    def args(self, out_name="step15_out", allow_missing=False):
        return argparse.Namespace(
            visual_input=self.base / "visual_features.csv",
            audio_input=self.base / "audio_features.csv",
            quality_input=self.base / "quality_indicators.csv",
            folds=self.base / "fold_assignments.csv",
            step12_oof=self.base / "step12_oof.csv",
            step14_oof=self.base / "step14_oof.csv",
            step14_inner_oof=self.base / "step14_inner.csv",
            protocol=self.protocol,
            output_dir=self.base / out_name,
            allow_missing=allow_missing,
        )

    def test_complete_outputs_and_quality_weighting_math(self):
        p = module.run(self.args())
        self.assertTrue((p / "metrics.json").is_file())
        self.assertTrue((p / "full_ladder_comparison.csv").is_file())
        self.assertEqual(len(list((p / "models").glob("*_fold_*.joblib"))), 10)

        preds = pd.read_csv(p / "oof_predictions.csv")
        self.assertEqual(len(preds), 106)
        for name in module.STEP15_MODELS:
            self.assertTrue(preds[f"{name}_probability"].between(0.0, 1.0).all())

        # Verify exact quality_weighted_late_fusion formula
        r_vis = preds["visual_reliability_weight_r_vis"].to_numpy()
        r_aud = preds["audio_heuristic_weight_r_aud_heur"].to_numpy()
        v_p = preds["visual_only_probability"].to_numpy()
        a_p = preds["audio_only_probability"].to_numpy()
        expected_q_late = (r_vis * v_p + r_aud * a_p) / (r_vis + r_aud)
        np.testing.assert_allclose(
            preds["quality_weighted_late_fusion_probability"].to_numpy(),
            expected_q_late,
            rtol=0.0,
            atol=1e-14,
        )

        # Verify visual_quality_only_weighted_late_fusion formula (audio weight == 1.0)
        expected_vonly_late = (r_vis * v_p + 1.0 * a_p) / (r_vis + 1.0)
        np.testing.assert_allclose(
            preds["visual_quality_only_weighted_late_fusion_probability"].to_numpy(),
            expected_vonly_late,
            rtol=0.0,
            atol=1e-14,
        )

    def test_actual_diagnostic_behavior_columns_never_used(self):
        p1 = module.run(self.args("out_a"))
        one = pd.read_csv(p1 / "oof_predictions.csv")

        # Corrupt the diagnostic actual behavior rate columns in step14_oof.csv
        self.step14_oof["actual_look_face_encoded_rate_valid_diagnostic_only"] = 0.999
        self.step14_oof["actual_vocal_encoded_rate_valid_diagnostic_only"] = 0.999
        self.write_sources()

        p2 = module.run(self.args("out_b"))
        two = pd.read_csv(p2 / "oof_predictions.csv")
        pd.testing.assert_frame_equal(one, two, check_exact=False, atol=1e-14, rtol=1e-14)

    def test_partial_modality_missingness_and_both_missing_abstention(self):
        self.audio.loc[0, module.AUDIO_FEATURES] = np.nan
        self.visual.loc[1, module.VISUAL_FEATURES] = np.nan
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "Clean cohort unexpectedly contains nonfinite"):
            module.run(self.args("missing_denied", allow_missing=False))

        p = module.run(self.args("missing_allowed", allow_missing=True))
        preds = pd.read_csv(p / "oof_predictions.csv")
        # Child 0 has no audio -> quality_weighted_late_fusion must equal visual_only_probability
        self.assertAlmostEqual(
            float(preds.loc[0, "quality_weighted_late_fusion_probability"]),
            float(preds.loc[0, "visual_only_probability"]),
            places=12,
        )
        # Child 1 has no visual -> quality_weighted_late_fusion must equal audio_only_probability
        self.assertAlmostEqual(
            float(preds.loc[1, "quality_weighted_late_fusion_probability"]),
            float(preds.loc[1, "audio_only_probability"]),
            places=12,
        )

        # Both missing -> must abstain safely
        self.visual.loc[0, module.VISUAL_FEATURES] = np.nan
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "neither visual nor audio available; must abstain"):
            module.run(self.args("both_missing", allow_missing=True))

    def test_overwrite_denied(self):
        module.run(self.args("dup"))
        with self.assertRaisesRegex(ValueError, "refusing overwrite"):
            module.run(self.args("dup"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
