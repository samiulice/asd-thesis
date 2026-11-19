"""Count candidate children for the 18-to-36-month prediction experiment.

Join the subject and session metadata by child ID. Count children with an
18-month subject record, a listed 18-month session, and a consistent asd_36
outcome. Report the class balance and any missing or conflicting outcomes.
Use Step 3 to check whether the listed sessions have visual feature files.

Default report: data/audits/asd_feat_18_to_36_month_cohort_audit.txt
"""
# How to run: python src/02_audit_cohort.py  --metadata_dir <path_to_extracted_metadata_folder> --output <path_to_save_audit_report>
# e.g. python src/02_audit_cohort.py data/asd_feat_metadata --output data/audits/asd_feat_18_to_36_month_cohort_audit.txt
# --metadata_dir is optional. If not provided, the default path will be used: data/raw/asd_feat_metadata
# --Output is optional. If not provided, the default path will be used: data/audits/asd_feat_18_to_36_month_cohort_audit.txt

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "audits" / "asd_feat_18_to_36_month_cohort_audit.txt"
)
VISIT = "18"
VALID_OUTCOMES = ("ASD", "Not ASD")
OUTCOME_CATEGORIES = (
    *VALID_OUTCOMES,
    "Missing outcome",
    "Conflicting outcomes",
    "Unrecognized outcome",
)


def read_label_table(path, required_columns):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{path.name} is missing columns: {missing}")

        return [
            {column: (row.get(column) or "").strip() for column in required_columns}
            for row in reader
        ]


def classify_outcome(outcomes):
    if not outcomes:
        return "Missing outcome"
    if len(outcomes) > 1:
        return "Conflicting outcomes"

    outcome = next(iter(outcomes))
    if outcome in VALID_OUTCOMES:
        return outcome
    return "Unrecognized outcome"


def build_report(subjects, sessions):
    subject_visit_rows = Counter()
    outcomes_by_child = defaultdict(set)

    for row in subjects:
        child_id = row["sub_id"]
        if not child_id:
            continue
        if row["visit"] == VISIT:
            subject_visit_rows[child_id] += 1
        if row["asd_36"]:
            outcomes_by_child[child_id].add(row["asd_36"])

    session_visit_rows = Counter(
        row["sub_id"]
        for row in sessions
        if row["sub_id"] and row["visit"] == VISIT
    )

    subject_children = set(subject_visit_rows)
    session_children = set(session_visit_rows)
    matched_children = subject_children & session_children
    session_only_children = session_children - subject_children

    lines = [
        "ASD-FEAT 18-to-36-month metadata cohort audit",
        "Outcome source: asd_36 in subject_labels.csv",
        "",
        f"18-month subject rows with a child ID: {sum(subject_visit_rows.values())}",
        f"Unique children with an 18-month subject row: {len(subject_children)}",
        f"Children with multiple 18-month subject rows: "
        f"{sum(count > 1 for count in subject_visit_rows.values())}",
        f"18-month session rows with a child ID: {sum(session_visit_rows.values())}",
        f"Unique children with an 18-month session: {len(session_children)}",
        f"Children with both an 18-month subject row and session: {len(matched_children)}",
        f"Children with an 18-month subject row only: "
        f"{len(subject_children - session_children)}",
        f"Children with an 18-month session only: {len(session_only_children)}",
    ]

    for heading, children in (
        ("Children with an 18-month subject row", subject_children),
        ("Children with both an 18-month subject row and session", matched_children),
        ("Children with an 18-month session only", session_only_children),
    ):
        counts = Counter(
            classify_outcome(outcomes_by_child.get(child_id))
            for child_id in children
        )
        lines.extend(["", heading])
        for category in OUTCOME_CATEGORIES:
            lines.append(f"  {category}: {counts[category]}")

        eligible = sum(counts[outcome] for outcome in VALID_OUTCOMES)
        lines.append(f"  Total with a consistent, recognized outcome: {eligible}")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Audit the ASD-FEAT 18-month cohort.")
    parser.add_argument(
        "metadata_dir",
        nargs="?",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "asd_feat_metadata",
        help="Extracted metadata folder (default: data/raw/asd_feat_metadata).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path for the saved cohort audit report.",
    )
    args = parser.parse_args()

    if not args.metadata_dir.is_dir():
        parser.error(f"Folder not found: {args.metadata_dir}")

    labels = args.metadata_dir / "labels"
    try:
        output = args.output.resolve()
        source_files = {
            path.resolve() for path in args.metadata_dir.rglob("*.csv")
        }
        if output in source_files:
            parser.error("The output path points to a source CSV. Choose a new path.")

        subjects = read_label_table(
            labels / "subject_labels.csv", {"sub_id", "visit", "asd_36"}
        )
        sessions = read_label_table(
            labels / "session_labels.csv", {"sub_id", "visit"}
        )

        report = build_report(subjects, sessions)
        print(report, end="")

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        parser.exit(1, f"Could not complete the cohort audit: {error}\n")

    print(f"\nAudit report saved to {output}")


if __name__ == "__main__":
    main()