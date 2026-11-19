#!/usr/bin/env python3
"""Step 11: audio-only ASD-FEAT logistic regression on locked Step 8 child folds.

Inputs are Step 10's eight CHILD-level audio summaries, the original Step 8
fold manifest, and the Step 8 visual OOF file (used only to VERIFY identity,
outcomes and fold assignments; visual scores/features are NEVER predictors).

Runs on CPU: 106 x 8 is far too small to benefit meaningfully from a GPU.
No tuning and no threshold optimization; pooled OOF average precision is the
primary metric. Inputs and past experiment directories are never modified.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import warnings
from importlib import metadata

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, matthews_corrcoef, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
N_FOLDS = 5
EXPECTED_CHILDREN = 106
EXPECTED_ASD = 20
C = 1.0
MAX_ITER = 1000
SEED = 42
THRESHOLD = 0.5
TARGET_MAP = {"Not ASD": 0, "ASD": 1, "0": 0, "1": 1}


def die(message: str) -> None:
    raise ValueError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized_id(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if "sub_id" not in frame.columns:
        die(f"{label} lacks sub_id")
    frame = frame.copy()
    ids = frame["sub_id"].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        die(f"{label} must have one unique, nonempty sub_id per child")
    frame["sub_id"] = ids.astype(str)
    return frame


def to_target(series: pd.Series, label: str) -> np.ndarray:
    string = series.astype("string").str.strip()
    values = string.map(TARGET_MAP)
    if values.isna().any():
        bad = string[values.isna()].unique().tolist()[:5]
        die(f"{label} has unsupported asd_36 values: {bad}")
    return values.to_numpy(dtype=int)


def load_inputs(
    audio_path: Path, manifest_path: Path, visual_oof_path: Path,
    features_override: str | None = None,
    expected_children: int = EXPECTED_CHILDREN,
    expected_asd: int = EXPECTED_ASD,
) -> tuple[pd.DataFrame, list[str]]:
    """Return canonical sub_id-sorted data; reject any cohort/fold mismatch."""
    for path in (audio_path, manifest_path, visual_oof_path):
        if not path.is_file():
            die(f"Required input not found: {path}")
    audio = normalized_id(pd.read_csv(audio_path, dtype={"sub_id": "string"}), "audio table")
    manifest = normalized_id(pd.read_csv(manifest_path, dtype={"sub_id": "string"}), "fold manifest")
    visual = normalized_id(pd.read_csv(visual_oof_path, dtype={"sub_id": "string"}), "visual OOF")

    for frame, label in ((audio, "audio table"), (manifest, "fold manifest"), (visual, "visual OOF")):
        if "asd_36" not in frame:
            die(f"{label} lacks asd_36")
        frame["y_check"] = to_target(frame["asd_36"], label)
    for frame, label in ((manifest, "fold manifest"), (visual, "visual OOF")):
        if "fold" not in frame:
            die(f"{label} lacks fold")
        try:
            folds = pd.to_numeric(frame["fold"], errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            die(f"{label} has nonnumeric fold IDs: {exc}")
        if not np.isfinite(folds).all() or not np.equal(folds, np.floor(folds)).all():
            die(f"{label} has missing or non-integer fold IDs")
        if not np.isin(folds.astype(int), np.arange(1, N_FOLDS + 1)).all():
            die(f"{label} must contain only fold IDs 1..{N_FOLDS}")
        frame["fold_check"] = folds.astype(int)

    audio = audio.sort_values("sub_id").reset_index(drop=True)
    manifest = manifest.sort_values("sub_id").reset_index(drop=True)
    visual = visual.sort_values("sub_id").reset_index(drop=True)
    if len(audio) != expected_children or len(manifest) != expected_children or len(visual) != expected_children:
        die(f"Expected {expected_children} children in each file; got audio={len(audio)}, "
            f"manifest={len(manifest)}, visual OOF={len(visual)}")
    for source, label in ((manifest, "fold manifest"), (visual, "visual OOF")):
        if not audio["sub_id"].equals(source["sub_id"]):
            a, b = set(audio["sub_id"]), set(source["sub_id"])
            die(f"Child IDs do not agree with {label}; missing={sorted(a-b)[:5]}, extra={sorted(b-a)[:5]}")
        if not np.array_equal(audio["y_check"].to_numpy(), source["y_check"].to_numpy()):
            die(f"Outcome mismatch between audio table and {label}")
    if not np.array_equal(manifest["fold_check"].to_numpy(), visual["fold_check"].to_numpy()):
        die("Saved fold assignments disagree between manifest and visual OOF")

    y = audio["y_check"].to_numpy(dtype=int)
    if int(y.sum()) != expected_asd:
        die(f"Expected {expected_asd} ASD children, got {int(y.sum())}")
    fold_ids = manifest["fold_check"].to_numpy(dtype=int)
    for fold in range(1, N_FOLDS + 1):
        mask = fold_ids == fold
        positives = int(y[mask].sum())
        if mask.sum() == 0 or positives == 0 or positives == int(mask.sum()):
            die(f"Fold {fold} must be nonempty and contain both outcomes")
        if len(np.unique(y[~mask])) < 2:
            die(f"Training children for fold {fold} lack one outcome")
    # Do not silently add metadata, behavior labels or visual features.
    nonfeature = {"sub_id", "asd_36", "y_check"}
    discovered = [name for name in audio.columns if name not in nonfeature]
    if features_override is None:
        if len(discovered) != 8:
            die("Expected exactly eight audio feature columns besides sub_id/asd_36; "
                f"found {len(discovered)}: {discovered}. "
                "Pass --features with an explicit comma-separated list after verifying feature_spec.json.")
        feature_names = discovered
    else:
        feature_names = [x.strip() for x in features_override.split(",") if x.strip()]
        if len(feature_names) != 8 or len(set(feature_names)) != 8:
            die("--features must specify exactly eight unique audio predictor columns")
        if set(feature_names) - set(discovered):
            die(f"Unknown feature columns: {sorted(set(feature_names) - set(discovered))}")
    # Preserve feature order from CSV/override; never use labels or fold as features.
    try:
        selected = audio[feature_names].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        die(f"Audio features must be numeric: {exc}")
    if not np.isfinite(selected.to_numpy(dtype=float)).all():
        die("Step 10 audio table unexpectedly contains missing, infinite or NaN feature values")
    out = pd.DataFrame({"sub_id": audio["sub_id"], "asd_36": y, "fold": fold_ids})
    out[feature_names] = selected.to_numpy(dtype=float)
    return out, feature_names


def one_fold_summary(y: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    p = (prob >= threshold).astype(int)
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(y, p, labels=[0, 1]).ravel())
    return {
        "n_children": int(len(y)), "n_asd": int(y.sum()),
        "ap": float(average_precision_score(y, prob)),
        "auroc": float(roc_auc_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "sensitivity_at_0.5": float(tp/(tp+fn)) if (tp+fn) else None,
        "specificity_at_0.5": float(tn/(tn+fp)) if (tn+fp) else None,
        "f1_at_0.5": float(f1_score(y, p, zero_division=0)),
        "mcc_at_0.5": float(matthews_corrcoef(y, p)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def cross_validate(frame: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict, list[dict], list[dict], list]:
    """No fold creation or tuning: fit a new model on four original folds."""
    y = frame["asd_36"].to_numpy(dtype=int)
    folds = frame["fold"].to_numpy(dtype=int)
    X = frame[features]
    prob = np.full(len(y), np.nan, dtype=float)
    base_prob = np.full(len(y), np.nan, dtype=float)
    fold_rows, coefficient_rows, models = [], [], []
    for fold in range(1, N_FOLDS + 1):
        test = folds == fold
        train = ~test
        train_x = X.loc[train]
        if train_x.isna().all().any():
            die(f"Fold {fold} has at least one entirely missing training feature")
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=C, solver="lbfgs", max_iter=MAX_ITER, class_weight=None, random_state=SEED),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train_x, y[train])
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            die(f"Logistic regression failed to converge on fold {fold}; do not publish incomplete fit")
        prob[test] = model.predict_proba(X.loc[test])[:, 1]
        # A leakage-safe comparator, trained using only the other four folds.
        base_prob[test] = float(y[train].mean())
        score = one_fold_summary(y[test], prob[test], THRESHOLD)
        score.update({
            "fold": fold, "train_children": int(train.sum()),
            "train_asd": int(y[train].sum()),
            "fold_ap_prevalence_reference": float(y[test].mean()),
            "train_prevalence_probability": float(y[train].mean()),
        })
        fold_rows.append(score)
        lr = model.named_steps["logisticregression"]
        for feature, coefficient in zip(features, lr.coef_[0]):
            coefficient_rows.append({
                "fold": fold, "feature": feature,
                "coefficient_on_standardized_scale": float(coefficient),
                "intercept": float(lr.intercept_[0]),
                "optimizer_iterations": int(lr.n_iter_[0]),
            })
        models.append(model)
    if not np.isfinite(prob).all() or not np.isfinite(base_prob).all():
        die("A child did not receive a finite out-of-fold probability")
    if np.any((prob < 0) | (prob > 1)):
        die("Out-of-fold scores are not probabilities in [0,1]")
    predictions = frame[["sub_id", "fold", "asd_36"]].copy()
    predictions["asd_probability"] = prob
    predictions["predicted_asd"] = (prob >= THRESHOLD).astype(int)
    predictions["train_prevalence_probability"] = base_prob
    metric = one_fold_summary(y, prob, THRESHOLD)
    metric.update({
        "prevalence_reference_ap": float(y.mean()),
        "oof_train_prevalence_reference_ap": float(average_precision_score(y, base_prob)),
        "oof_train_prevalence_reference_brier": float(brier_score_loss(y, base_prob)),
        "in_sample_constant_prevalence_brier_descriptive": float(y.mean()*(1-y.mean())),
        "per_fold_ap_mean_descriptive": float(np.mean([r["ap"] for r in fold_rows])),
        "per_fold_ap_sd_descriptive": float(np.std([r["ap"] for r in fold_rows], ddof=1)),
    })
    return predictions, metric, fold_rows, coefficient_rows, models


def verify_feature_spec(spec_path: Path, selected_features: list[str]) -> bool:
    """Validate named features when Step 10 spec explicitly enumerates them.

    If its schema does not expose a plain column-name list, keep the source
    snapshot/hash but do not pretend the column definitions were verified.
    """
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        die(f"Could not parse Step 10 feature spec: {exc}")
    if not isinstance(spec, dict):
        die("Step 10 feature spec must be a JSON object")
    for key in ("feature_columns", "feature_names", "predictor_columns", "predictors"):
        columns = spec.get(key)
        if isinstance(columns, list) and columns and all(isinstance(x, str) for x in columns):
            if len(columns) != 8 or set(columns) != set(selected_features):
                die(f"Audio feature columns disagree with feature_spec.json field '{key}'")
            return True
    return False


def visual_baseline_scores(path: Path, expected_ids: pd.Series, expected_y: np.ndarray) -> dict:
    frame = normalized_id(pd.read_csv(path, dtype={"sub_id": "string"}), "visual OOF")
    frame = frame.sort_values("sub_id").reset_index(drop=True)
    if not frame["sub_id"].equals(expected_ids):
        die("Visual OOF identifiers changed before comparison")
    if "asd_probability" not in frame.columns:
        die("Visual OOF lacks asd_probability needed for direct comparison")
    if not np.array_equal(to_target(frame["asd_36"], "visual OOF"), expected_y):
        die("Visual OOF labels changed before comparison")
    p = pd.to_numeric(frame["asd_probability"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        die("Visual OOF contains invalid probabilities")
    return one_fold_summary(expected_y, p, THRESHOLD)


def installed_packages() -> str:
    lines = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()
                   if d.metadata.get("Name"))
    return "\n".join(lines) + "\n"


def make_report(metric: dict, fold_metrics: list[dict], features: list[str]) -> str:
    lines = [
        "ASD-FEAT 18m audio-only LR (Step 11, v1)",
        f"Children: {metric['n_children']} | ASD: {metric['n_asd']} | Not ASD: {metric['n_children'] - metric['n_asd']}",
        "Reused saved Step 8 child folds: 5 | original seed: 42",
        f"Features (8): {', '.join(features)}",
        "Pipeline: median imputer + StandardScaler + LogisticRegression(C=1.0, lbfgs)",
        "Threshold: 0.5, prespecified. No hyperparameter tuning, class weighting, or test-guided feature selection.",
        "", "Held-out fold results:",
    ]
    for row in fold_metrics:
        lines.append(f"Fold {row['fold']}: {row['n_children']} children, {row['n_asd']} ASD, "
                     f"AP={row['ap']:.4f}, AUROC={row['auroc']:.4f}, "
                     f"fold prevalence AP ref={row['fold_ap_prevalence_reference']:.4f}")
    lines += [
        "", "Primary metrics from POOLED out-of-fold probabilities:",
        f"Average precision: {metric['ap']:.4f}",
        f"Cohort prevalence AP reference: {metric['prevalence_reference_ap']:.4f}",
        f"Mean per-fold AP (descriptive): {metric['per_fold_ap_mean_descriptive']:.4f}",
        f"SD per-fold AP (descriptive): {metric['per_fold_ap_sd_descriptive']:.4f}",
        f"AUROC: {metric['auroc']:.4f}",
        f"Brier score: {metric['brier']:.4f}",
        f"OOF training-prevalence reference Brier: {metric['oof_train_prevalence_reference_brier']:.4f}",
        f"OOF training-prevalence reference AP (descriptive): {metric['oof_train_prevalence_reference_ap']:.4f}",
        f"Sensitivity at 0.5: {metric['sensitivity_at_0.5']:.4f}",
        f"Specificity at 0.5: {metric['specificity_at_0.5']:.4f}",
        f"F1 at 0.5: {metric['f1_at_0.5']:.4f}",
        f"MCC at 0.5: {metric['mcc_at_0.5']:.4f}",
        f"Confusion counts: TN={metric['tn']}, FP={metric['fp']}, FN={metric['fn']}, TP={metric['tp']}",
        "", "Scientific interpretation limitations:",
        "Eight precomputed mel-based audio summaries are NOT direct observations of vocal behavior.",
        "Numeric finiteness is not proof of acoustic quality or annotation completeness.",
        "Labels were used for fitting/evaluation, never as predictors.",
        "Performance is exploratory; n_ASD=20, no confidence intervals or external validation.",
        "OOF probabilities from different fitted folds may have different calibration.",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> Path:
    audio_path = args.input.resolve()
    manifest_path = args.folds.resolve()
    visual_path = args.visual_oof.resolve()
    spec_path = args.feature_spec.resolve()
    output = args.output_dir.resolve()
    for source in (audio_path, manifest_path, visual_path, spec_path):
        if not source.is_file():
            die(f"Required input not found: {source}")
    if output.exists():
        die(f"Output directory already exists; refusing overwrite: {output}. Choose a new --output-dir")
    if not output.parent.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
    frame, feature_names = load_inputs(audio_path, manifest_path, visual_path, args.features)
    spec_columns_verified = verify_feature_spec(spec_path, feature_names)
    predictions, scores, fold_rows, coefficient_rows, models = cross_validate(frame, feature_names)
    visual_scores = visual_baseline_scores(visual_path, frame["sub_id"], frame["asd_36"].to_numpy(dtype=int))
    provenance_paths = {
        "audio_child_features": audio_path, "fold_assignments": manifest_path,
        "visual_oof_identity_check": visual_path, "audio_feature_spec": spec_path,
        "training_script": Path(__file__).resolve(),
    }
    if args.feature_protocol.is_file():
        provenance_paths["step10_protocol"] = args.feature_protocol.resolve()
    provenance = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "interpreter": sys.executable,
        "os": platform.platform(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "inputs": {key: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
                   for key, p in provenance_paths.items()},
        "selected_audio_columns": feature_names,
        "feature_names_explicitly_checked_against_spec": spec_columns_verified,
        "data_protocol": "Step 10 eight mel-row-group temporal median/IQR summaries, averaged per child; metadata-listed 270 sessions only",
        "model": {"type": "sklearn LogisticRegression", "C": C, "solver": "lbfgs",
                  "max_iter": MAX_ITER, "class_weight": None,
                  "imputer": "median", "scaler": "standard", "seed": SEED},
        "evaluation": {"outer_folds": N_FOLDS, "fold_source": "original Step 8 manifest",
                       "selection": "fixed settings, no tuning", "classification_threshold": THRESHOLD,
                       "primary": "pooled OOF average precision"},
    }
    # Calculate first, then publish an entire output directory atomically on same volume.
    with tempfile.TemporaryDirectory(prefix=".step11_staging_", dir=output.parent) as temporary:
        stage = Path(temporary)
        predictions.to_csv(stage / "oof_predictions.csv", index=False, float_format="%.17g")
        pd.DataFrame(fold_rows).to_csv(stage / "fold_metrics.csv", index=False, float_format="%.17g")
        pd.DataFrame(coefficient_rows).to_csv(stage / "standardized_coefficients.csv", index=False, float_format="%.17g")
        pd.DataFrame([
            {"model": "visual_only_step08_v2", "ap": visual_scores["ap"], "auroc": visual_scores["auroc"], "brier": visual_scores["brier"], "n_children": visual_scores["n_children"], "n_asd": visual_scores["n_asd"]},
            {"model": "audio_only_step11_v1", "ap": scores["ap"], "auroc": scores["auroc"], "brier": scores["brier"], "n_children": scores["n_children"], "n_asd": scores["n_asd"]},
        ]).to_csv(stage / "audio_vs_visual_comparison.csv", index=False, float_format="%.17g")
        frame[["sub_id", "asd_36", "fold"]].to_csv(stage / "fold_assignments_snapshot.csv", index=False)
        (stage / "metrics.json").write_text(json.dumps({"pooled": scores, "per_fold": fold_rows}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (stage / "metrics.txt").write_text(make_report(scores, fold_rows, feature_names), encoding="utf-8")
        (stage / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (stage / "environment_packages.txt").write_text(installed_packages(), encoding="utf-8")
        shutil.copy2(spec_path, stage / "step10_feature_spec_snapshot.json")
        if args.feature_protocol.is_file():
            shutil.copy2(args.feature_protocol, stage / "step10_protocol_snapshot.md")
        (stage / "models").mkdir()
        for fold, model in enumerate(models, 1):
            joblib.dump(model, stage / "models" / f"fold_{fold}.joblib")
        output_hashes = [f"{sha256(path)}  {path.relative_to(stage).as_posix()}"
                         for path in sorted(stage.rglob("*")) if path.is_file()]
        (stage / "ARTIFACT_SHA256SUMS.txt").write_text("\n".join(output_hashes) + "\n", encoding="utf-8")
        # Output is empty and absent until all artifacts exist; no inputs were touched.
        os.replace(stage, output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/audio_baseline_18m_v1/child_features.csv")
    parser.add_argument("--folds", type=Path, default=ROOT / "data/results/visual_baseline_18m_v2/fold_assignments.csv")
    parser.add_argument("--visual-oof", type=Path, default=ROOT / "data/results/visual_baseline_18m_v2/oof_predictions.csv")
    parser.add_argument("--feature-spec", type=Path, default=ROOT / "data/processed/audio_baseline_18m_v1/feature_spec.json")
    parser.add_argument("--feature-protocol", type=Path, default=ROOT / "docs/STEP10_AUDIO_FEATURE_PROTOCOL.md")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/results/audio_baseline_18m_v1")
    parser.add_argument("--features", default=None, help="If feature CSV has extra columns: exactly eight comma-separated audio features verified against Step 10 spec")
    args = parser.parse_args()
    try:
        output = run(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Step 11 failed safely: {error}\n")
    print((output / "metrics.txt").read_text(encoding="utf-8"))
    print(f"All Step 11 artifacts saved under: {output}")


if __name__ == "__main__":
    main()
