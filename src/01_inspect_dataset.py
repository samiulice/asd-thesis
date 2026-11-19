"""Inspect the extracted ASD-FEAT metadata before building a cohort.

Find the subject and session label tables, check their column names, and
summarize visit and outcome codes. Visit and outcome frequencies count rows.
Use Step 2 to count eligible children once per child.

Default report: data/audits/asd_feat_metadata_audit.txt
"""


# How to run: python src/01_inspect_dataset.py  --metadata_dir <path_to_extracted_metadata_folder> --output <path_to_save_audit_report>
# e.g. python src/01_inspect_dataset.py data/asd_feat_metadata --output data/audits/asd_feat_metadata_audit.txt
# --metadata_dir is optional. If not provided, the default path will be used: data/raw/asd_feat_metadata
# --Output is optional. If not provided, the default path will be used: data/audits/asd_feat_metadata_audit.txt


import argparse
import csv
from collections import Counter
from pathlib import Path
PROJECT_ROOT = PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "audits" / "asd_feat_metadata_audit.txt"
LABEL_FILES = ("subject_labels.csv", "session_labels.csv")
AUDIT_FIELDS = ("visit", "asd_36", "asd_longitudinal")


def inspect_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        counts = {field: Counter() for field in AUDIT_FIELDS if field in columns}

        has_child_id = "sub_id" in columns
        child_ids = set()
        missing_ids = 0
        row_count = 0

        for row in reader:
            row_count += 1

            if has_child_id:
                child_id = (row.get("sub_id") or "").strip()
                if child_id:
                    child_ids.add(child_id)
                else:
                    missing_ids += 1

            for field, counter in counts.items():
                value = (row.get(field) or "").strip()
                counter[value or "(blank)"] += 1

    lines = [
        f"Columns: {', '.join(columns)}",
        f"Rows: {row_count}",
    ]

    if has_child_id:
        lines.append(f"Unique nonblank child IDs: {len(child_ids)}")
        lines.append(f"Rows with blank child ID: {missing_ids}")

    for field, counter in counts.items():
        lines.append(f"{field} counts (by row):")
        for value, count in counter.most_common():
            lines.append(f"  {value!r}: {count}")

    return lines


def build_report(metadata_dir, csv_files):
    lines = [
        "ASD-FEAT metadata audit",
        "Visit and outcome frequencies are row counts.",
        "",
        "CSV files found:",
    ]
    lines.extend(f"  {path.relative_to(metadata_dir)}" for path in csv_files)

    for filename in LABEL_FILES:
        lines.extend(["", f"--- {filename} ---"])
        matches = [path for path in csv_files if path.name == filename]

        if not matches:
            lines.append("File not found.")
        elif len(matches) > 1:
            lines.append("Multiple copies found. Point the script at one extracted copy.")
            lines.extend(f"  {path.relative_to(metadata_dir)}" for path in matches)
        else:
            lines.extend(inspect_csv(matches[0]))

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Inspect ASD-FEAT metadata.")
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
        help="Path for the saved audit report.",
    )
    args = parser.parse_args()

    if not args.metadata_dir.is_dir():
        parser.error(f"Folder not found: {args.metadata_dir}")

    try:
        csv_files = sorted(args.metadata_dir.rglob("*.csv"))
        if not csv_files:
            parser.error(f"No CSV files found under {args.metadata_dir}.")

        report = build_report(args.metadata_dir, csv_files)
        print(report, end="")

        if args.output.resolve() in {path.resolve() for path in csv_files}:
            parser.error("The output path points to a source CSV. Choose a new path.")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    except (OSError, UnicodeError, csv.Error) as error:
        parser.exit(1, f"Metadata audit failed: {error}\n")

    print(f"\nAudit report saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()