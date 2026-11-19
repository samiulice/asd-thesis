"""Synthetic unit tests for Step 17 statistical uncertainty, ablations, calibration, and error analysis."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "17_statistical_uncertainty_and_ablations.py"
SPEC = importlib.util.spec_from_file_location("step17_stats", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(module)


class StatisticalStep17Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.meta_dir = self.base / "meta"
        (self.meta_dir / "labels").mkdir(parents=True)
        self.protocol = self.base / "STEP17_STATISTICAL_ABLATION_PROTOCOL.md"
        self.protocol.write_text("# synthetic Step 17 protocol\n", encoding="utf-8")
        self._build_fixture()

    def _build_fixture(self):
        rng = np.random.default_rng(1717)
        n = 106
        y = np.zeros(n, dtype=int)
        y[:20] = 1
        ids = [f"sub-{i:04d}" for i in range(n)]
        folds = np.array([(i % 5) + 1 for i in range(n)], dtype=int)

        pd.DataFrame({
            "sub_id": ids,
            "visit": ["18"] * n,
            "gender": ["Male" if i % 2 == 0 else "Female" for i in range(n)],
            "asd_36": ["ASD" if z else "Not ASD" for z in y],
        }).to_csv(self.meta_dir / "labels" / "subject_labels.csv", index=False)

        pd.DataFrame({
            "sub_id": ids,
            "fold": folds,
            "asd_36": y,
            "session_count": [(i % 3) + 1 for i in range(n)],
            "visual_valid_frame_ratio": rng.uniform(0.75, 1.0, size=n),
            "visual_c_success_rate_valid": rng.uniform(0.55, 0.98, size=n),
            "visual_c_confidence_mean_valid": rng.uniform(0.55, 0.92, size=n),
            "audio_all_groups_positive_iqr_heuristic_proxy": rng.choice([0.0, 1.0], size=n, p=[0.2, 0.8]),
        }).to_csv(self.base / "quality_indicators.csv", index=False)

        vis_p = np.clip(0.18 + 0.08 * y + rng.normal(0.0, 0.08, size=n), 0.02, 0.95)
        aud_p = np.clip(0.18 + 0.06 * y + rng.normal(0.0, 0.08, size=n), 0.02, 0.95)
        early_p = np.clip(0.18 + 0.07 * y + rng.normal(0.0, 0.12, size=n), 0.02, 0.95)
        eq_p = 0.5 * (vis_p + aud_p)
        base_p = np.repeat(0.188, n)

        pd.DataFrame({
            "sub_id": ids,
            "fold": folds,
            "asd_36": y,
            "train_prevalence_probability": base_p,
            "visual_only_probability": vis_p,
            "audio_only_probability": aud_p,
            "early_fusion_lr_probability": early_p,
            "early_fusion_masked_lr_probability": early_p,
            "late_fusion_stacked_lr_probability": 0.4 * vis_p + 0.6 * aud_p,
            "late_fusion_equal_mean_probability": eq_p,
        }).to_csv(self.base / "step12_oof.csv", index=False)

        pd.DataFrame({
            "outer_fold": [1] * n,
            "inner_fold": folds,
            "sub_id": ids,
            "asd_36": y,
            "inner_visual_probability": vis_p,
            "inner_audio_probability": aud_p,
        }).to_csv(self.base / "step12_inner.csv", index=False)

        pd.DataFrame({
            "sub_id": ids,
            "fold": folds,
            "asd_36": y,
            "oof_pred_look_face_encoded_rate": rng.uniform(0.05, 0.30, size=n),
            "oof_pred_vocal_encoded_rate": rng.uniform(0.05, 0.25, size=n),
        }).to_csv(self.base / "step14_oof.csv", index=False)

        r_vis = rng.uniform(0.65, 0.95, size=n)
        r_aud = rng.choice([0.75, 1.0], size=n)
        pd.DataFrame({
            "sub_id": ids,
            "fold": folds,
            "asd_36": y,
            "visual_reliability_weight_r_vis": r_vis,
            "audio_heuristic_weight_r_aud_heur": r_aud,
            "quality_weighted_late_fusion_probability": (r_vis * vis_p + r_aud * aud_p) / (r_vis + r_aud),
            "visual_quality_only_weighted_late_fusion_probability": (r_vis * vis_p + aud_p) / (r_vis + 1.0),
            "quality_augmented_early_fusion_lr_probability": early_p * 0.95,
            "behavior_proxy_augmented_fusion_lr_probability": eq_p * 0.98,
        }).to_csv(self.base / "step15_oof.csv", index=False)

        seed_rows = []
        for s in (101, 102, 103):
            for m in (
                "early_fusion_lr",
                "early_fusion_masked_lr",
                "late_fusion_equal_mean",
                "quality_weighted_late_fusion",
                "visual_quality_only_weighted_late_fusion",
                "quality_augmented_early_fusion_lr",
            ):
                seed_rows.append({
                    "regime": "test_only_perturbation",
                    "scenario": "audio_missing",
                    "corruption_rate": 0.30,
                    "seed": s,
                    "model": m,
                    "ap_assessable": 0.21 + (0.01 if "late" in m else 0.0) + 0.001 * (s - 100),
                    "auroc_assessable": 0.54 + (0.01 if "late" in m else 0.0),
                    "brier_assessable": 0.158 if "late" in m else 0.173,
                })
        pd.DataFrame(seed_rows).to_csv(self.base / "step16_seeds.csv", index=False)

    def _args(self, out_name="step17_out", n_boot=200):
        return argparse.Namespace(
            metadata_dir=self.meta_dir,
            quality_input=self.base / "quality_indicators.csv",
            step12_oof=self.base / "step12_oof.csv",
            step12_inner_oof=self.base / "step12_inner.csv",
            step14_oof=self.base / "step14_oof.csv",
            step15_oof=self.base / "step15_oof.csv",
            step16_seed_runs=self.base / "step16_seeds.csv",
            protocol=self.protocol,
            output_dir=self.base / out_name,
            n_bootstraps=n_boot,
            seed=42,
        )

    def test_vectorized_multiplicity_bootstrap_matches_sklearn_exactly(self):
        rng = np.random.default_rng(99)
        y = np.array([1] * 20 + [0] * 86, dtype=int)
        for p in (rng.uniform(0.01, 0.99, size=106), np.array([0.19] * 22 + [0.188] * 84)):
            draws = np.vstack([
                np.r_[
                    rng.choice(20, size=20, replace=True),
                    rng.choice(np.arange(20, 106), size=86, replace=True),
                ]
                for _ in range(100)
            ])
            W = np.zeros((100, 106), dtype=np.float64)
            rows = np.repeat(np.arange(100), 106)
            np.add.at(W, (rows, draws.ravel()), 1.0)

            ap_v, auc_v, br_v = module.evaluate_multiplicity_bootstrap(y, p, W)
            ap_s = np.array([average_precision_score(y[d], p[d]) for d in draws])
            auc_s = np.array([roc_auc_score(y[d], p[d]) for d in draws])
            br_s = np.array([brier_score_loss(y[d], p[d]) for d in draws])

            np.testing.assert_allclose(ap_v, ap_s, rtol=0.0, atol=1e-14)
            np.testing.assert_allclose(auc_v, auc_s, rtol=0.0, atol=1e-14)
            np.testing.assert_allclose(br_v, br_s, rtol=0.0, atol=1e-14)

    def test_complete_step17_outputs_and_overwrite_guard(self):
        p = module.run(self._args("out_ok", n_boot=250))
        for fname in (
            "clean_model_bootstrap_cis.csv",
            "paired_clean_model_comparisons.csv",
            "paired_missingness_seed_comparisons.csv",
            "component_ablation_summary.csv",
            "calibration_diagnostics.csv",
            "nested_threshold_sensitivity.csv",
            "subgroup_error_analysis.csv",
            "child_error_profile.csv",
            "metrics.json",
            "metrics.txt",
            "ARTIFACT_SHA256SUMS.txt",
        ):
            self.assertTrue((p / fname).is_file(), f"Missing {fname}")

        ci_df = pd.read_csv(p / "clean_model_bootstrap_cis.csv")
        self.assertEqual(len(ci_df), 11)
        self.assertTrue((ci_df["ap_strat_ci95_low"] <= ci_df["ap_strat_ci95_high"]).all())
        self.assertEqual(len(pd.read_csv(p / "child_error_profile.csv")), 106)

        with self.assertRaisesRegex(ValueError, "refusing overwrite"):
            module.run(self._args("out_ok", n_boot=250))


if __name__ == "__main__":
    unittest.main(verbosity=2)
