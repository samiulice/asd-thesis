"""Synthetic-only tests for Step 12 multimodal baselines; do not substitute these numbers for actual ASD-FEAT results."""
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

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "12_train_multimodal_baselines.py"
SPEC = importlib.util.spec_from_file_location("step12_multimodal", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(module)


def _compute_reference_oof(
    features_df: pd.DataFrame, feature_cols: list[str], y: np.ndarray, folds: np.ndarray
) -> np.ndarray:
    prob = np.full(len(y), np.nan, dtype=float)
    for f in range(1, 6):
        te = folds == f
        tr = ~te
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42),
        )
        pipe.fit(features_df.loc[tr, feature_cols], y[tr])
        prob[te] = pipe.predict_proba(features_df.loc[te, feature_cols])[:, 1]
    return prob


class MultimodalStep12Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        rng = np.random.default_rng(1212)
        n = 106
        y = np.zeros(n, dtype=int)
        y[:20] = 1
        ids = [f"synthetic-{i:04d}" for i in range(n)]
        labels = ["ASD" if z == 1 else "Not ASD" for z in y]

        self.visual_features = list(module.VISUAL_FEATURES_DEFAULT)
        self.audio_features = [
            f"audio_mel_group{k}_{stat}" for k in range(1, 5) for stat in ("median", "iqr")
        ]

        vis_data = {"sub_id": ids, "asd_36": labels}
        for idx, col in enumerate(self.visual_features):
            vec = rng.normal(0.0, 1.0, size=n) + (0.25 * y if idx == 0 else 0.0)
            if col.endswith("iqr"):
                vec = np.abs(vec) + 0.05
            vis_data[col] = vec
        self.visual = pd.DataFrame(vis_data)

        aud_data = {"sub_id": ids, "asd_36": labels}
        for idx, col in enumerate(self.audio_features):
            vec = rng.normal(-40.0, 5.0, size=n) + (0.20 * y if idx == 0 else 0.0)
            if col.endswith("iqr"):
                vec = np.abs(rng.normal(8.0, 2.0, size=n))
            aud_data[col] = vec
        self.audio = pd.DataFrame(aud_data)

        fold = np.empty(n, dtype=int)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for f, (_, test) in enumerate(splitter.split(np.zeros((n, 1)), y), 1):
            fold[test] = f
        self.manifest = pd.DataFrame({"sub_id": ids, "asd_36": y, "fold": fold})

        vis_oof_p = _compute_reference_oof(self.visual, self.visual_features, y, fold)
        aud_oof_p = _compute_reference_oof(self.audio, self.audio_features, y, fold)
        self.visual_oof = pd.DataFrame({
            "sub_id": ids,
            "fold": fold,
            "asd_36": y,
            "asd_probability": vis_oof_p,
        })
        self.audio_oof = pd.DataFrame({
            "sub_id": ids,
            "fold": fold,
            "asd_36": y,
            "asd_probability": aud_oof_p,
        })

        self.spec = self.base / "feature_spec.json"
        self.spec.write_text(json.dumps({"predictors": self.audio_features}), encoding="utf-8")
        self.protocol = self.base / "STEP10_AUDIO_FEATURE_PROTOCOL.md"
        self.protocol.write_text("# synthetic Step10 protocol\n", encoding="utf-8")
        self.write_sources()

    def write_sources(self):
        self.visual.to_csv(self.base / "visual_features.csv", index=False)
        self.audio.to_csv(self.base / "audio_features.csv", index=False)
        self.manifest.to_csv(self.base / "fold_assignments.csv", index=False)
        self.visual_oof.to_csv(self.base / "visual_oof.csv", index=False)
        self.audio_oof.to_csv(self.base / "audio_oof.csv", index=False)

    def args(self, output="multimodal_result", allow_missing=False):
        return argparse.Namespace(
            visual_input=self.base / "visual_features.csv",
            audio_input=self.base / "audio_features.csv",
            folds=self.base / "fold_assignments.csv",
            visual_oof=self.base / "visual_oof.csv",
            audio_oof=self.base / "audio_oof.csv",
            feature_spec=self.spec,
            feature_protocol=self.protocol,
            output_dir=self.base / output,
            visual_features=None,
            audio_features=None,
            allow_missing=allow_missing,
        )

    def test_complete_outputs_and_clean_mask_parity(self):
        p = module.run(self.args())
        self.assertTrue((p / "metrics.json").is_file())
        self.assertTrue((p / "metrics.txt").is_file())
        self.assertTrue((p / "provenance.json").is_file())
        self.assertTrue((p / "baseline_ladder_comparison.csv").is_file())
        self.assertTrue((p / "late_fusion_inner_oof_predictions.csv").is_file())
        self.assertEqual(len(list((p / "models").glob("*_fold_*.joblib"))), 15)

        preds = pd.read_csv(p / "oof_predictions.csv")
        self.assertEqual(len(preds), 106)
        self.assertEqual(preds["sub_id"].nunique(), 106)
        self.assertEqual(preds["asd_36"].sum(), 20)
        for model_name in module.MULTIMODAL_MODELS:
            col = f"{model_name}_probability"
            self.assertTrue(preds[col].between(0.0, 1.0).all())
        # On clean data, early_fusion_lr and early_fusion_masked_lr must match within 1e-12
        np.testing.assert_allclose(
            preds["early_fusion_lr_probability"].to_numpy(),
            preds["early_fusion_masked_lr_probability"].to_numpy(),
            rtol=0.0,
            atol=1e-12,
        )
        # Equal-mean late fusion on clean data equals 0.5 * (vis + aud)
        np.testing.assert_allclose(
            preds["late_fusion_equal_mean_probability"].to_numpy(),
            0.5
            * (
                preds["visual_only_probability"].to_numpy()
                + preds["audio_only_probability"].to_numpy()
            ),
            rtol=0.0,
            atol=1e-14,
        )
        self.assertEqual(len(pd.read_csv(p / "fold_metrics.csv")), 20)
        self.assertEqual(len(pd.read_csv(p / "early_fusion_standardized_coefficients.csv")), 70)
        self.assertEqual(
            len(pd.read_csv(p / "early_fusion_masked_standardized_coefficients.csv")), 150
        )
        self.assertEqual(len(pd.read_csv(p / "late_fusion_meta_coefficients.csv")), 10)
        self.assertEqual(len(pd.read_csv(p / "late_fusion_inner_oof_predictions.csv")), 106 * 4)

    def test_input_row_order_invariance(self):
        p1 = module.run(self.args("run_a"))
        one = pd.read_csv(p1 / "oof_predictions.csv")
        self.visual = self.visual.sample(frac=1, random_state=71).reset_index(drop=True)
        self.audio = self.audio.sample(frac=1, random_state=52).reset_index(drop=True)
        self.manifest = self.manifest.sample(frac=1, random_state=33).reset_index(drop=True)
        self.visual_oof = self.visual_oof.sample(frac=1, random_state=19).reset_index(drop=True)
        self.audio_oof = self.audio_oof.sample(frac=1, random_state=11).reset_index(drop=True)
        self.write_sources()
        p2 = module.run(self.args("run_b"))
        two = pd.read_csv(p2 / "oof_predictions.csv")
        pd.testing.assert_frame_equal(one, two, check_exact=False, atol=1e-13, rtol=1e-13)

    def test_partial_modality_missingness_when_allowed(self):
        # Drop all audio features for child 0 and all visual features for child 1
        self.audio.loc[0, self.audio_features] = np.nan
        self.visual.loc[1, self.visual_features] = np.nan
        self.write_sources()
        # Without --allow-missing, clean-cohort guard rejects NaN
        with self.assertRaisesRegex(ValueError, "unexpectedly contains NaN"):
            module.run(self.args("missing_denied", allow_missing=False))
        # With --allow-missing, explicit mask and availability-aware late fusion succeed
        p = module.run(self.args("missing_allowed", allow_missing=True))
        preds = pd.read_csv(p / "oof_predictions.csv")
        for model_name in module.MULTIMODAL_MODELS:
            self.assertTrue(preds[f"{model_name}_probability"].between(0.0, 1.0).all())
        # When missingness is present in training folds, masked LR learns non-zero weights on availability masks
        masked_coefs = pd.read_csv(p / "early_fusion_masked_standardized_coefficients.csv")
        avail_coefs = masked_coefs[
            masked_coefs["feature"].isin(["visual_available", "audio_available"])
        ]["coefficient_on_standardized_scale"].abs()
        self.assertGreater(float(avail_coefs.max()), 0.0)

    def test_both_modalities_missing_abstains_safely(self):
        self.audio.loc[0, self.audio_features] = np.nan
        self.visual.loc[0, self.visual_features] = np.nan
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "neither visual nor audio available; must abstain"):
            module.run(self.args("both_missing", allow_missing=True))

    def test_saved_oof_divergence_rejected(self):
        self.audio_oof.loc[0, "asd_probability"] = min(
            0.99, float(self.audio_oof.loc[0, "asd_probability"]) + 0.05
        )
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "diverge from Step 11 v1"):
            module.run(self.args())

    def test_fold_or_target_mismatch_fails(self):
        self.audio_oof.loc[0, "fold"] = 3 if int(self.audio_oof.loc[0, "fold"]) != 3 else 2
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "fold assignments disagree"):
            module.run(self.args())

    def test_unknown_extra_feature_fails_closed(self):
        self.visual["look_face"] = 0
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "Expected exactly the six Step 7 visual"):
            module.run(self.args())

    def test_overwrite_denied(self):
        p = module.run(self.args())
        with self.assertRaisesRegex(ValueError, "refusing overwrite"):
            module.run(self.args())
        self.assertTrue((p / "metrics.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
