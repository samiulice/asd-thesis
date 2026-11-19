"""Synthetic unit tests for Step 18 publication figures and manuscript table generation."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "18_generate_publication_figures.py"
SPEC = importlib.util.spec_from_file_location("step18_figs", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(module)


class PublicationFiguresStep18Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.s17_dir = self.base / "step17"
        self.s17_dir.mkdir(parents=True)
        self.protocol = self.base / "STEP18_FIGURES_AND_MANUSCRIPT_PROTOCOL.md"
        self.protocol.write_text("# synthetic Step 18 protocol\n", encoding="utf-8")
        self._build_fixture()

    def _build_fixture(self):
        rng = np.random.default_rng(1818)
        n = 106
        y = np.zeros(n, dtype=int)
        y[:20] = 1
        ids = [f"sub-{i:04d}" for i in range(n)]
        folds = np.array([(i % 5) + 1 for i in range(n)], dtype=int)

        # 270 recording quality rows
        partners = ["Examiner"] * 92 + ["Parent1"] * 103 + ["Parent2"] * 75
        pd.DataFrame({
            "full_session_stem": [f"stem-{k:04d}" for k in range(270)],
            "sub_id": [ids[k % n] for k in range(270)],
            "partner": partners,
            "visual_total_frames": [5400] * 270,
            "visual_valid_frames": [5000] * 270,
            "audio_time_columns": [33350] * 270,
            "visual_valid_frame_ratio": rng.uniform(0.80, 1.0, size=270),
            "visual_c_success_rate_valid": rng.uniform(0.60, 0.98, size=270),
            "visual_c_confidence_mean_valid": rng.uniform(0.60, 0.92, size=270),
        }).to_csv(self.base / "rec_q.csv", index=False)

        vis_p = np.clip(0.18 + 0.08 * y + rng.normal(0.0, 0.08, size=n), 0.02, 0.65)
        aud_p = np.clip(0.18 + 0.06 * y + rng.normal(0.0, 0.08, size=n), 0.02, 0.48)
        early_p = np.clip(0.18 + 0.07 * y + rng.normal(0.0, 0.12, size=n), 0.02, 0.85)
        eq_p = 0.5 * (vis_p + aud_p)

        pd.DataFrame({
            "sub_id": ids,
            "fold": folds,
            "asd_36": y,
            "train_prevalence_probability": np.repeat(0.1887, n),
            "visual_only_probability": vis_p,
            "audio_only_probability": aud_p,
            "early_fusion_lr_probability": early_p,
            "early_fusion_masked_lr_probability": early_p,
            "late_fusion_stacked_lr_probability": eq_p * 0.9,
            "late_fusion_equal_mean_probability": eq_p,
        }).to_csv(self.base / "s12_oof.csv", index=False)

        pd.DataFrame({
            "sub_id": ids,
            "fold": folds,
            "asd_36": y,
            "quality_weighted_late_fusion_probability": eq_p,
            "visual_quality_only_weighted_late_fusion_probability": eq_p * 1.01,
            "quality_augmented_early_fusion_lr_probability": early_p,
            "behavior_proxy_augmented_fusion_lr_probability": eq_p * 0.95,
        }).to_csv(self.base / "s15_oof.csv", index=False)

        models_s16 = (
            "early_fusion_lr",
            "early_fusion_masked_lr",
            "late_fusion_equal_mean",
            "quality_weighted_late_fusion",
            "visual_quality_only_weighted_late_fusion",
        )
        pd.DataFrame([
            {"model": m, "ap_assessable": 0.20, "auroc_assessable": 0.53, "brier_assessable": 0.16}
            for m in models_s16
        ]).to_csv(self.base / "s16_clean.csv", index=False)

        sum_rows = []
        for scen in (
            "audio_missing",
            "visual_missing",
            "joint_independent_missing",
            "modality_quality_degradation",
        ):
            for rate in (0.10, 0.30, 0.50):
                for m in models_s16:
                    sum_rows.append({
                        "regime": "matched_train_test_perturbation",
                        "scenario": scen,
                        "corruption_rate": rate,
                        "model": m,
                        "n_seeds": 20,
                        "mean_model_abstained_children": 9.1 if scen == "joint_independent_missing" else 0.0,
                        "ap_mean": 0.20,
                        "ap_sd": 0.02,
                        "auroc_mean": 0.52,
                        "auroc_sd": 0.03,
                        "brier_mean": 0.16,
                        "brier_sd": 0.01,
                    })
        pd.DataFrame(sum_rows).to_csv(self.base / "s16_sum.csv", index=False)

        all_models = list(module.DISPLAY_NAMES.keys())[:11]
        pd.DataFrame([
            {
                "model": m,
                "ap_point": 0.20,
                "ap_strat_ci95_low": 0.16,
                "ap_strat_ci95_high": 0.30,
                "auroc_point": 0.53,
                "auroc_strat_ci95_low": 0.40,
                "auroc_strat_ci95_high": 0.65,
                "brier_point": 0.16,
                "brier_strat_ci95_low": 0.15,
                "brier_strat_ci95_high": 0.17,
            }
            for m in all_models
        ]).to_csv(self.s17_dir / "clean_model_bootstrap_cis.csv", index=False)

        pd.DataFrame([
            {
                "contrast_id": "test_contrast",
                "delta_ap_point": 0.01,
                "delta_ap_ci95_low": -0.02,
                "delta_ap_ci95_high": 0.04,
                "p_boot_ap": 0.50,
                "delta_auroc_point": 0.01,
                "delta_auroc_ci95_low": -0.05,
                "delta_auroc_ci95_high": 0.07,
                "delta_brier_point": -0.01,
                "delta_brier_ci95_low": -0.02,
                "delta_brier_ci95_high": -0.001,
                "wilcoxon_p_brier": 0.04,
            }
        ]).to_csv(self.s17_dir / "paired_clean_model_comparisons.csv", index=False)

        pd.DataFrame([
            {
                "ablation_dimension": "1_modality",
                "variants_compared": "A vs B",
                "paired_effect_and_uncertainty": "dAP=+0.01",
                "scientific_conclusion": "Test conclusion",
            }
        ]).to_csv(self.s17_dir / "component_ablation_summary.csv", index=False)

        pd.DataFrame([
            {
                "model": m,
                "brier": 0.16,
                "ece_5bin_quantile": 0.06,
                "mce_5bin_quantile": 0.10,
                "calibration_slope": 0.12,
            }
            for m in all_models
        ]).to_csv(self.s17_dir / "calibration_diagnostics.csv", index=False)

        pd.DataFrame([
            {
                "model": "visual_quality_only_weighted_late_fusion",
                "threshold_rule": "fixed_pilot_0.5",
                "tn": 86,
                "fp": 0,
                "fn": 20,
                "tp": 0,
            },
            {
                "model": "visual_quality_only_weighted_late_fusion",
                "threshold_rule": "nested_train_prevalence_cutoff",
                "tn": 47,
                "fp": 39,
                "fn": 10,
                "tp": 10,
            },
        ]).to_csv(self.s17_dir / "nested_threshold_sensitivity.csv", index=False)

        sub_levels = [
            "full_cohort",
            "below_median_r_vis",
            "at_or_above_median_r_vis",
            "any_zero_iqr_group",
            "all_positive_iqr_groups",
            "2_sessions",
            "3_sessions",
        ]
        pd.DataFrame([
            {
                "model": "visual_quality_only_weighted_late_fusion",
                "subgroup_level": lvl,
                "ap": 0.22,
                "auroc": 0.55,
            }
            for lvl in sub_levels
        ]).to_csv(self.s17_dir / "subgroup_error_analysis.csv", index=False)

    def _args(self, out_name="figs_out"):
        return argparse.Namespace(
            recording_quality=self.base / "rec_q.csv",
            step12_oof=self.base / "s12_oof.csv",
            step15_oof=self.base / "s15_oof.csv",
            step16_clean=self.base / "s16_clean.csv",
            step16_summary=self.base / "s16_sum.csv",
            step17_dir=self.s17_dir,
            protocol=self.protocol,
            output_dir=self.base / out_name,
        )

    def test_generates_all_five_png_and_pdf_figures_and_tables(self):
        out = module.run(self._args("ok"))
        stems = (
            "fig1_clean_pr_and_roc_curves",
            "fig2_bootstrap_confidence_intervals",
            "fig3_missingness_degradation_curves",
            "fig4_calibration_and_confusion_matrices",
            "fig5_subgroup_quality_and_partner_profiles",
        )
        for st in stems:
            png = out / f"{st}.png"
            pdf = out / f"{st}.pdf"
            self.assertTrue(png.is_file() and png.stat().st_size > 1000)
            self.assertTrue(pdf.is_file() and pdf.stat().st_size > 1000)
            self.assertEqual(png.read_bytes()[:4], b"\x89PNG")
            self.assertEqual(pdf.read_bytes()[:4], b"%PDF")

        self.assertTrue((out / "figure_manifest.csv").is_file())
        self.assertTrue((out / "manuscript_summary_tables.md").is_file())
        with self.assertRaisesRegex(ValueError, "refusing overwrite"):
            module.run(self._args("ok"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
