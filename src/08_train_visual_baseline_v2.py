"""Step 8 (revised): leakage-safe, reproducible gaze-only ASD-FEAT pilot.

Inputs:
  data/processed/visual_baseline_18m.csv
  data/results/visual_baseline_18m/oof_predictions.csv  (ORIGINAL folds)

Output (separate from the original pilot):
  data/results/visual_baseline_18m_v2/oof_predictions.csv
  data/results/visual_baseline_18m_v2/fold_assignments.csv
  data/results/visual_baseline_18m_v2/metrics.txt
  data/results/visual_baseline_18m_v2/metrics.json

Only 18-month gaze summaries are predictive features. The 36-month outcome
is used solely as the supervised target, not as a predictor.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "gaze0_median", "gaze1_median", "gaze2_median",
    "gaze0_iqr", "gaze1_iqr", "gaze2_iqr",
]
OUTCOME_MAP = {"Not ASD": 0, "ASD": 1}
N_SPLITS = 5
SEED = 42  # Documents the original split's seed; no new folds are generated.
THRESHOLD = 0.5  # Prespecified pilot threshold; not tuned on OOF labels.


def load_data(path):
    """Validate unique child IDs, outcome values, and six gaze predictors."""
    data = pd.read_csv(path, dtype={"sub_id": "string", "asd_36": "string"})
    required = {"sub_id", "asd_36", *FEATURES}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing Step 7 columns: {', '.join(sorted(missing))}")

    child_ids = data["sub_id"].str.strip()
    if child_ids.isna().any() or child_ids.eq("").any():
        raise ValueError("Found a missing/blank sub_id in the feature file.")
    if child_ids.duplicated().any():
        raise ValueError("Feature file contains duplicate child IDs.")

    outcomes = data["asd_36"].str.strip().map(OUTCOME_MAP)
    if outcomes.isna().any():
        raise ValueError("asd_36 must contain only 'ASD' or 'Not ASD'.")
    y = outcomes.to_numpy(dtype=int)
    if np.bincount(y, minlength=2).min() < N_SPLITS:
        raise ValueError(f"Each outcome group must have >= {N_SPLITS} children.")

    features = data[FEATURES].apply(pd.to_numeric, errors="raise")
    values = features.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Features contain infinite values (NaN is permitted).")
    if features.isna().all().any():
        raise ValueError("At least one gaze feature is missing for every child.")
    return child_ids.reset_index(drop=True), features.reset_index(drop=True), y


def load_fixed_folds(path, child_ids, y):
    """Recover original Step 8 splits by child ID, not by CSV row position."""
    reference = pd.read_csv(path, dtype={"sub_id": "string"})
    required = {"sub_id", "fold", "asd_36"}
    if not required.issubset(reference.columns):
        raise ValueError("Original OOF file needs sub_id, fold, and asd_36 columns.")

    original_ids = reference["sub_id"].str.strip()
    if (original_ids.isna().any() or original_ids.eq("").any()
            or original_ids.duplicated().any()):
        raise ValueError("Original OOF file has invalid/duplicate child IDs.")
    if set(original_ids) != set(child_ids):
        absent = sorted(set(child_ids) - set(original_ids))
        extra = sorted(set(original_ids) - set(child_ids))
        raise ValueError(
            f"Original folds do not match feature cohort. Missing IDs: {absent[:5]}; "
            f"unexpected IDs: {extra[:5]}"
        )

    raw_folds = pd.to_numeric(reference["fold"], errors="raise").to_numpy(dtype=float)
    if not (np.isfinite(raw_folds).all()
            and np.isin(raw_folds, np.arange(1, N_SPLITS + 1)).all()):
        raise ValueError(f"Fold values must be integers from 1 through {N_SPLITS}.")
    old_y = pd.to_numeric(reference["asd_36"], errors="raise").to_numpy(dtype=float)
    if not (np.isfinite(old_y).all() and np.isin(old_y, [0, 1]).all()):
        raise ValueError("Original asd_36 values must be binary (0 or 1).")

    indexed = pd.DataFrame({
        "sub_id": original_ids.to_numpy(),
        "fold": raw_folds.astype(int),
        "previous_outcome": old_y.astype(int),
    }).set_index("sub_id")
    aligned = indexed.reindex(child_ids.to_numpy())
    folds = aligned["fold"].to_numpy(dtype=int)
    previous_y = aligned["previous_outcome"].to_numpy(dtype=int)
    if not np.array_equal(previous_y, y):
        raise ValueError("The target labels changed since the original Step 8 run.")
    if set(folds) != set(range(1, N_SPLITS + 1)):
        raise ValueError("All five original folds must be represented.")

    for fold in range(1, N_SPLITS + 1):
        test_y = y[folds == fold]
        train_y = y[folds != fold]
        if len(np.unique(test_y)) != 2 or len(np.unique(train_y)) != 2:
            raise ValueError(f"Fold {fold} has no members of one outcome class.")
    return folds


def evaluate(features, y, folds):
    """Generate OOF predictions, fitting all preprocessing on training children."""
    probabilities = np.full(len(y), np.nan)
    reference_probabilities = np.full(len(y), np.nan)
    fold_reports = []

    for fold in range(1, N_SPLITS + 1):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        x_train = features.iloc[train]
        if x_train.isna().all().any():
            raise ValueError(f"Fold {fold}: a training predictor is entirely missing.")

        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs"),
        )
        model.fit(x_train, y[train])
        probabilities[test] = model.predict_proba(features.iloc[test])[:, 1]
        # Train-only ASD prevalence is a leakage-safe probability reference.
        reference_probabilities[test] = float(y[train].mean())

        fold_reports.append({
            "fold": fold,
            "children": len(test),
            "asd": int(y[test].sum()),
            "reference_ap": float(y[test].mean()),
            "ap": float(average_precision_score(y[test], probabilities[test])),
            "auroc": float(roc_auc_score(y[test], probabilities[test])),
        })

    if (not np.isfinite(probabilities).all()
            or not np.logical_and(probabilities >= 0, probabilities <= 1).all()):
        raise ValueError("OOF predictions are missing, nonfinite, or outside [0, 1].")
    return probabilities, reference_probabilities, fold_reports


def build_report(y, probabilities, reference_probabilities, fold_reports):
    """Summarize pooled classification metrics and fair probability references."""
    predicted = (probabilities >= THRESHOLD).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    prevalence = float(y.mean())
    fold_aps = [item["ap"] for item in fold_reports]
    metrics = {
        "children": int(len(y)),
        "asd": int(y.sum()),
        "not_asd": int((y == 0).sum()),
        "folds": N_SPLITS,
        "original_fold_seed": SEED,
        "fixed_threshold": THRESHOLD,
        "pooled_ap": float(average_precision_score(y, probabilities)),
        "cohort_prevalence_ap_reference": prevalence,
        "mean_fold_ap_descriptive_only": float(np.mean(fold_aps)),
        "sd_fold_ap_descriptive_only": float(np.std(fold_aps, ddof=1)),
        "pooled_auroc": float(roc_auc_score(y, probabilities)),
        "brier": float(brier_score_loss(y, probabilities)),
        "in_sample_constant_prevalence_brier_descriptive": prevalence * (1 - prevalence),
        "oof_train_prevalence_brier_reference": float(
            brier_score_loss(y, reference_probabilities)
        ),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, predicted)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fold_metrics": fold_reports,
        "features": FEATURES,
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
    }

    lines = [
        "ASD-FEAT 18m gaze-only LR: Step 8 reproducibility check (v2)",
        f"Children: {len(y)} | ASD: {y.sum()} | Not ASD: {(y == 0).sum()}",
        f"Reused original child-level folds: {N_SPLITS} | original seed: {SEED}",
        "Predictors: " + ", ".join(FEATURES),
        "Model: median imputer + StandardScaler + LR(C=1.0, lbfgs)",
        "Threshold: 0.5 (fixed a priori; not tuned)",
        "",
        "Held-out fold metrics (each includes 4 ASD children for this cohort):",
    ]
    for item in fold_reports:
        lines.append(
            f"Fold {item['fold']}: {item['children']} children, {item['asd']} ASD, "
            f"AP={item['ap']:.4f}, AUROC={item['auroc']:.4f}, "
            f"fold AP prevalence reference={item['reference_ap']:.4f}"
        )
    lines.extend([
        "",
        "Primary metrics from POOLED OOF predictions:",
        f"Average precision: {metrics['pooled_ap']:.4f}",
        f"Cohort prevalence AP reference: {prevalence:.4f}",
        f"Mean per-fold AP (descriptive, not primary): {metrics['mean_fold_ap_descriptive_only']:.4f}",
        f"SD per-fold AP (descriptive): {metrics['sd_fold_ap_descriptive_only']:.4f}",
        f"AUROC: {metrics['pooled_auroc']:.4f}",
        f"Brier score: {metrics['brier']:.4f}",
        f"OOF train-prevalence reference Brier: {metrics['oof_train_prevalence_brier_reference']:.4f}",
        f"In-sample constant-prevalence Brier (descriptive only): {metrics['in_sample_constant_prevalence_brier_descriptive']:.4f}",
        f"Sensitivity at 0.5: {metrics['sensitivity']:.4f}",
        f"Specificity at 0.5: {metrics['specificity']:.4f}",
        f"F1 at 0.5: {metrics['f1']:.4f}",
        f"MCC at 0.5: {metrics['mcc']:.4f}",
        f"Confusion counts: TN={tn}, FP={fp}, FN={fn}, TP={tp}",
        "",
        "Interpretation note: performance is preliminary, not clinical validation.",
        "No expert behavior labels or outcome-36 features were used as predictors.",
    ])
    return metrics, "\n".join(lines) + "\n", predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=ROOT / "data" / "processed" / "visual_baseline_18m.csv",
    )
    parser.add_argument(
        "--fold-file", type=Path,
        default=ROOT / "data" / "results" / "visual_baseline_18m" / "oof_predictions.csv",
        help="Original Step 8 predictions containing the fixed child-level fold column.",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "data" / "results" / "visual_baseline_18m_v2",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Explicitly allow replacing v2 output files (never inputs).",
    )
    args = parser.parse_args()

    try:
        # Protect the original Step 7 features and Step 8 pilot predictions.
        output_files = {
            "oof_predictions.csv": args.output_dir / "oof_predictions.csv",
            "fold_assignments.csv": args.output_dir / "fold_assignments.csv",
            "metrics.txt": args.output_dir / "metrics.txt",
            "metrics.json": args.output_dir / "metrics.json",
        }
        protected = {args.input.resolve(), args.fold_file.resolve()}
        for path in output_files.values():
            if path.resolve() in protected:
                raise ValueError(f"Refusing to overwrite an input file: {path}")
            if path.exists() and not args.overwrite:
                raise ValueError(
                    f"Output already exists: {path}. Choose a new --output-dir "
                    "or use --overwrite explicitly."
                )

        child_ids, features, y = load_data(args.input)
        folds = load_fixed_folds(args.fold_file, child_ids, y)
        probabilities, reference_probs, fold_reports = evaluate(features, y, folds)
        metrics, report, predicted = build_report(
            y, probabilities, reference_probs, fold_reports
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)

        pd.DataFrame({
            "sub_id": child_ids,
            "fold": folds,
            "asd_36": y,
            "asd_probability": probabilities,
            "predicted_asd": predicted,
            "train_prevalence_probability": reference_probs,
        }).to_csv(output_files["oof_predictions.csv"], index=False)
        # Reuse this manifest when comparing audio and multimodal models.
        pd.DataFrame({
            "sub_id": child_ids,
            "fold": folds,
            "asd_36": y,
        }).sort_values("sub_id").to_csv(
            output_files["fold_assignments.csv"], index=False
        )
        output_files["metrics.txt"].write_text(report, encoding="utf-8")
        output_files["metrics.json"].write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not evaluate visual baseline v2: {error}\n")

    print(report, end="")
    for description, path in output_files.items():
        print(f"Saved {description}: {path}")


if __name__ == "__main__":
    main()
