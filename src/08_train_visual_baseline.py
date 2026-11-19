"""Evaluate the 18-to-36-month visual-only ASD-FEAT baseline.

Use one row per child and six gaze summaries from Step 7. Generate
out-of-fold predictions so each child's score comes from a model
trained on other children. Save the predictions and evaluation report.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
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
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "gaze0_median", "gaze1_median", "gaze2_median",
    "gaze0_iqr", "gaze1_iqr", "gaze2_iqr",
]
OUTCOME_MAP = {"Not ASD": 0, "ASD": 1}
N_SPLITS = 5
SEED = 42
THRESHOLD = 0.5


def load_data(path):
    """Check the Step 7 CSV and select only the six gaze predictors."""
    data = pd.read_csv(path, dtype={"sub_id": "string", "asd_36": "string"})
    required = {"sub_id", "asd_36", *FEATURES}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")

    child_ids = data["sub_id"].str.strip()
    if child_ids.isna().any() or child_ids.eq("").any() or child_ids.duplicated().any():
        raise ValueError("The CSV must contain one row per nonempty child ID.")

    target = data["asd_36"].str.strip().map(OUTCOME_MAP)
    if target.isna().any():
        raise ValueError("Every asd_36 value must be ASD or Not ASD.")

    y = target.to_numpy(dtype=int)
    if np.bincount(y, minlength=2).min() < N_SPLITS:
        raise ValueError(f"Each outcome must have at least {N_SPLITS} children.")

    features = data[FEATURES].apply(pd.to_numeric, errors="raise")
    if np.isinf(features.to_numpy(dtype=float)).any():
        raise ValueError("Gaze features contain infinite values.")

    return child_ids, features, y


def evaluate(features, y):
    """Fit preprocessing and logistic regression within each training fold."""
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    probabilities = np.empty(len(y))
    fold_numbers = np.empty(len(y), dtype=int)
    fold_lines = []

    for fold, (train, test) in enumerate(splitter.split(features, y), start=1):
        train_features = features.iloc[train]
        if train_features.isna().all().any():
            raise ValueError(f"Fold {fold} has a feature missing for all training children.")

        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1000),
        )
        model.fit(train_features, y[train])
        probabilities[test] = model.predict_proba(features.iloc[test])[:, 1]
        fold_numbers[test] = fold

        ap = average_precision_score(y[test], probabilities[test])
        fold_lines.append(
            f"Fold {fold}: {len(test)} held-out children, "
            f"{y[test].sum()} ASD, AP={ap:.4f}"
        )

    return probabilities, fold_numbers, fold_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=ROOT / "data" / "processed" / "visual_baseline_18m.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "data" / "results" / "visual_baseline_18m",
    )
    args = parser.parse_args()

    try:
        child_ids, features, y = load_data(args.input)
        probabilities, folds, fold_lines = evaluate(features, y)
        predictions = (probabilities >= THRESHOLD).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()

        report = "\n".join([
            "ASD-FEAT visual-only logistic regression baseline",
            f"Children: {len(y)} | ASD: {y.sum()} | Not ASD: {(y == 0).sum()}",
            f"Stratified folds: {N_SPLITS} | Seed: {SEED}",
            "",
            *fold_lines,
            "",
            "Metrics from pooled out-of-fold predictions",
            f"Average precision: {average_precision_score(y, probabilities):.4f}",
            f"Constant-score AP reference (cohort prevalence): {y.mean():.4f}",
            f"AUROC: {roc_auc_score(y, probabilities):.4f}",
            f"Brier score: {brier_score_loss(y, probabilities):.4f}",
            f"Sensitivity at {THRESHOLD}: {tp / (tp + fn):.4f}",
            f"Specificity at {THRESHOLD}: {tn / (tn + fp):.4f}",
            f"F1 at {THRESHOLD}: {f1_score(y, predictions, zero_division=0):.4f}",
            f"MCC at {THRESHOLD}: {matthews_corrcoef(y, predictions):.4f}",
            f"Confusion counts: TN={tn}, FP={fp}, FN={fn}, TP={tp}",
        ]) + "\n"

        args.output_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = args.output_dir / "oof_predictions.csv"
        report_path = args.output_dir / "metrics.txt"
        for path in (predictions_path, report_path):
            if path.resolve() == args.input.resolve() or (
                path.exists() and path.samefile(args.input)
            ):
                raise ValueError(f"Output would overwrite the input CSV: {path}")

        pd.DataFrame({
            "sub_id": child_ids,
            "fold": folds,
            "asd_36": y,
            "asd_probability": probabilities,
            "predicted_asd": predictions,
        }).to_csv(predictions_path, index=False)
        report_path.write_text(report, encoding="utf-8")

    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not evaluate the visual baseline: {error}\n")

    print(report, end="")
    print(f"\nPredictions saved to {predictions_path}")
    print(f"Metrics saved to {report_path}")


if __name__ == "__main__":
    main()