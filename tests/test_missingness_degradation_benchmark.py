"""Synthetic unit tests for Step 16 controlled missing-modality and degradation benchmark."""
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

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "16_run_missingness_degradation_benchmark.py"
SPEC = importlib.util.spec_from_file_location("step16_bench", SCRIPT)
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


class MissingnessBenchmarkStep16Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.protocol = self.base / "STEP16_ROBUSTNESS_BENCHMARK_PROTOCOL.md"
        self.protocol.write_text("# synthetic Step 16 protocol\n", encoding="utf-8")
        self._build_fixture()

    def _build_fixture(self):
        rng = np.random.default_rng(1616)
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
            vis_data[col] = rng.normal(0.0, 1.0, size=n) + (0.30 * y if i == 0 else 0.0)
        self.visual = pd.DataFrame(vis_data)

        aud_data = {"sub_id": ids, "asd_36": labels}
        for i, col in enumerate(module.AUDIO_FEATURES):
            aud_data[col] = rng.normal(-35.0, 5.0, size=n) + (0.25 * y if i == 0 else 0.0)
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

        r_vis = np.mean(
            self.quality[
                [
                    "visual_valid_frame_ratio",
                    "visual_c_success_rate_valid",
                    "visual_c_confidence_mean_valid",
                ]
            ].to_numpy(float),
            axis=1,
        )
        vq_p = (r_vis * vis_p + 1.0 * aud_p) / (r_vis + 1.0)
        self.step15_oof = pd.DataFrame({
            "sub_id": ids,
            "fold": fold,
            "asd_36": y,
            "visual_quality_only_weighted_late_fusion_probability": vq_p,
        })
        self.write_sources()

    def write_sources(self):
        self.visual.to_csv(self.base / "visual_features.csv", index=False)
        self.audio.to_csv(self.base / "audio_features.csv", index=False)
        self.quality.to_csv(self.base / "quality_indicators.csv", index=False)
        self.manifest.to_csv(self.base / "fold_assignments.csv", index=False)
        self.step12_oof.to_csv(self.base / "step12_oof.csv", index=False)
        self.step15_oof.to_csv(self.base / "step15_oof.csv", index=False)

    def args(self, out_name="step16_out", rates="0.20,0.40", seeds="101,102"):
        return argparse.Namespace(
            visual_input=self.base / "visual_features.csv",
            audio_input=self.base / "audio_features.csv",
            quality_input=self.base / "quality_indicators.csv",
            folds=self.base / "fold_assignments.csv",
            step12_oof=self.base / "step12_oof.csv",
            step15_oof=self.base / "step15_oof.csv",
            protocol=self.protocol,
            output_dir=self.base / out_name,
            rates=rates,
            seeds=seeds,
        )

    def test_masks_are_outcome_independent_and_match_across_models(self):
        folds = self.manifest["fold"].to_numpy(int)
        v1, a1 = module.sample_fold_perturbation_masks(folds, "joint_independent_missing", 0.30, 101)
        v2, a2 = module.sample_fold_perturbation_masks(folds, "joint_independent_missing", 0.30, 101)
        np.testing.assert_array_equal(v1, v2)
        np.testing.assert_array_equal(a1, a2)
        # At 0.30, each fold of 21-22 children removes round(0.30 * N_k) = 6 or 7 children -> 31 total
        self.assertEqual(int(v1.sum()), 31)
        self.assertEqual(int(a1.sum()), 31)

    def test_complete_benchmark_outputs_and_abstention_accounting(self):
        p = module.run(self.args())
        self.assertTrue((p / "clean_reference_metrics.csv").is_file())
        self.assertTrue((p / "perturbation_summary_metrics.csv").is_file())
        self.assertTrue((p / "perturbation_seed_runs.csv").is_file())
        self.assertTrue((p / "perturbation_mask_audit.csv").is_file())

        seed_df = pd.read_csv(p / "perturbation_seed_runs.csv")
        # In audio_missing, visual is always available -> abstaining multimodal models have 0 abstentions
        aud_miss = seed_df[
            (seed_df["scenario"] == "audio_missing")
            & (seed_df["model"] == "visual_quality_only_weighted_late_fusion")
        ]
        self.assertTrue((aud_miss["n_model_abstained"] == 0).all())
        # Meanwhile audio_only_lr abstains on exactly the audio-missing children
        aud_uni = seed_df[
            (seed_df["scenario"] == "audio_missing") & (seed_df["model"] == "audio_only_lr")
        ]
        self.assertTrue((aud_uni["n_model_abstained"] > 0).all())

        # In joint_independent_missing, abstaining multimodal models abstain on exactly n_both_modalities_missing
        joint_mm = seed_df[
            (seed_df["scenario"] == "joint_independent_missing")
            & (seed_df["model"].isin(module.ABSTAINING_MULTIMODAL_MODELS))
        ]
        np.testing.assert_array_equal(
            joint_mm["n_model_abstained"].to_numpy(),
            joint_mm["n_both_modalities_missing"].to_numpy(),
        )
        # Naive early_fusion_lr never abstains
        joint_naive = seed_df[
            (seed_df["scenario"] == "joint_independent_missing")
            & (seed_df["model"] == "early_fusion_lr")
        ]
        self.assertTrue((joint_naive["n_model_abstained"] == 0).all())

    def test_clean_reference_divergence_rejected(self):
        self.step12_oof.loc[0, "early_fusion_lr_probability"] = 0.99
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "diverges from Step 12"):
            module.run(self.args("bad_clean"))

    def test_overwrite_denied(self):
        module.run(self.args("dup"))
        with self.assertRaisesRegex(ValueError, "refusing overwrite"):
            module.run(self.args("dup"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
