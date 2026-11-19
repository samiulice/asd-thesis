"""Synthetic-only tests; do not substitute these numbers for actual ASD-FEAT results."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "11_train_audio_baseline.py"
SPEC = importlib.util.spec_from_file_location("step11_audio", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(module)


class AudioStep11Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        rng = np.random.default_rng(811)
        n = 106
        y = np.zeros(n, dtype=int)
        y[:20] = 1
        ids = [f"synthetic-{n:04d}" for n in range(106)]
        data = {"sub_id": ids, "asd_36": ["ASD" if z == 1 else "Not ASD" for z in y]}
        self.features = [f"mel_group_{k}_{stat}" for k in range(4) for stat in ("median", "iqr")]
        for k, name in enumerate(self.features):
            vec = rng.normal(0, 1, size=n) + (0.17 * y if k == 0 else 0)
            if name.endswith("iqr"):
                vec = np.abs(vec)
            data[name] = vec
        self.audio = pd.DataFrame(data)
        fold = np.empty(n, dtype=int)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for f, (_, test) in enumerate(splitter.split(np.zeros((n, 1)), y), 1):
            fold[test] = f
        self.manifest = pd.DataFrame({"sub_id": ids, "asd_36": y, "fold": fold})
        self.visual = self.manifest.copy()
        self.visual["asd_probability"] = np.repeat(0.2, n)
        self.spec = self.base / "feature_spec.json"
        self.spec.write_text(json.dumps({"feature_columns": self.features}), encoding="utf-8")
        self.protocol = self.base / "STEP10_AUDIO_FEATURE_PROTOCOL.md"
        self.protocol.write_text("# synthetic Step10 protocol\n", encoding="utf-8")
        self.write_sources()

    def write_sources(self):
        self.audio.to_csv(self.base / "child_features.csv", index=False)
        self.manifest.to_csv(self.base / "fold_assignments.csv", index=False)
        self.visual.to_csv(self.base / "visual_oof.csv", index=False)

    def args(self, output="audio_result"):
        return argparse.Namespace(
            input=self.base / "child_features.csv",
            folds=self.base / "fold_assignments.csv",
            visual_oof=self.base / "visual_oof.csv",
            feature_spec=self.spec,
            feature_protocol=self.protocol,
            output_dir=self.base / output,
            features=None,
        )

    def test_complete_outputs_and_valid_oof(self):
        p = module.run(self.args())
        self.assertTrue((p / "metrics.json").is_file())
        self.assertTrue((p / "provenance.json").is_file())
        self.assertTrue((p / "environment_packages.txt").is_file())
        self.assertTrue((p / "step10_feature_spec_snapshot.json").is_file())
        self.assertEqual(len(list((p / "models").glob("fold_*.joblib"))), 5)
        preds = pd.read_csv(p / "oof_predictions.csv")
        self.assertEqual(len(preds), 106)
        self.assertEqual(preds["sub_id"].nunique(), 106)
        self.assertEqual(preds["asd_36"].sum(), 20)
        self.assertEqual(preds["fold"].nunique(), 5)
        self.assertTrue(preds["asd_probability"].between(0, 1).all())
        self.assertTrue(preds["train_prevalence_probability"].between(0, 1).all())
        self.assertEqual(len(pd.read_csv(p / "fold_metrics.csv")), 5)
        self.assertEqual(len(pd.read_csv(p / "standardized_coefficients.csv")), 40)
        scores = json.loads((p / "metrics.json").read_text())["pooled"]
        self.assertAlmostEqual(scores["prevalence_reference_ap"], 20 / 106, places=12)

    def test_input_row_order_invariance(self):
        p1 = module.run(self.args("run_a"))
        one = pd.read_csv(p1 / "oof_predictions.csv")
        self.audio = self.audio.sample(frac=1, random_state=52).reset_index(drop=True)
        self.manifest = self.manifest.sample(frac=1, random_state=33).reset_index(drop=True)
        self.visual = self.visual.sample(frac=1, random_state=11).reset_index(drop=True)
        self.write_sources()
        p2 = module.run(self.args("run_b"))
        two = pd.read_csv(p2 / "oof_predictions.csv")
        pd.testing.assert_frame_equal(one, two, check_exact=False, atol=1e-14, rtol=1e-14)

    def test_fold_mismatch_fails(self):
        self.visual.loc[0, "fold"] = 3 if int(self.visual.loc[0, "fold"]) != 3 else 2
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "fold assignments disagree"):
            module.run(self.args())
        self.assertFalse((self.base / "audio_result").exists())

    def test_target_mismatch_fails(self):
        self.audio.loc[0, "asd_36"] = "Not ASD"
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "Outcome mismatch"):
            module.run(self.args())

    def test_duplicate_child_fails(self):
        self.audio.loc[1, "sub_id"] = self.audio.loc[0, "sub_id"]
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "unique, nonempty"):
            module.run(self.args())

    def test_unknown_extra_feature_fails_closed(self):
        self.audio["vocal"] = 0
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "Expected exactly eight"):
            module.run(self.args())

    def test_nonfinite_fails(self):
        self.audio.loc[5, self.features[0]] = np.inf
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "missing, infinite or NaN"):
            module.run(self.args())

    def test_overwrite_denied(self):
        p = module.run(self.args())
        with self.assertRaisesRegex(ValueError, "refusing overwrite"):
            module.run(self.args())
        self.assertTrue((p / "metrics.json").exists())

    def test_feature_selection_override(self):
        self.audio["sessions_count"] = 1
        self.write_sources()
        a = self.args("explicit_features")
        a.features = ",".join(self.features)
        p = module.run(a)
        provenance = json.loads((p / "provenance.json").read_text())
        self.assertEqual(provenance["selected_audio_columns"], self.features)


if __name__ == "__main__":
    unittest.main(verbosity=2)
