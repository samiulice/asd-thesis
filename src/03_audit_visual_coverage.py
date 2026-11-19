
"""Check visual feature file coverage for the 18-month candidate cohort.

Match each listed session to a nonempty Parquet member in the visual archive.
Report coverage by session and by child, including the outcome breakdown.
A match confirms file presence. Use Step 4 to check that PyArrow can open
and decode a sample file.

Default report: data/audits/asd_feat_18_month_visual_coverage_audit.txt
"""

# How to run: python src/03_audit_visual_coverage.py  --metadata_dir <path_to_extracted_metadata_folder> --parquet-archive <path_to_parquet_archive> --output <path_to_save_audit_report>
# e.g. python src/03_audit_visual_coverage.py data/asd_feat_metadata --parquet-archive data/raw/parquet_files.tar.gz --output data/audits/asd_feat_18_month_visual_coverage_audit.txt
# --metadata_dir is optional. If not provided, the default path will be used: data/raw/asd_feat_metadata
# --parquet-archive is optional. If not provided, the default path will be used: data/raw/parquet_files.tar.gz
# --Output is optional. If not provided, the default path will be used: data/audits/asd_feat_18_month_visual_coverage_audit.txt

import argparse
import csv
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA_DIR = PROJECT_ROOT / "data" / "raw" / "asd_feat_metadata"
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "raw" / "parquet_files.tar.gz"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "audits" / "asd_feat_18_month_visual_coverage_audit.txt"
)
VISIT = "18"
VALID_OUTCOMES = ("ASD", "Not ASD")


def read_label_table(path, required_columns):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = required_columns - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")

        return [
            {column: (row.get(column) or "").strip() for column in required_columns}
            for row in reader
        ]


def recording_stem(filename):
    return PurePosixPath(filename.replace("\\", "/")).stem


def read_parquet_members(archive_path):
    members = Counter()
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if member.isfile() and member.size > 0 and path.suffix == ".parquet":
                members[path.stem] += 1

    if not members:
        raise ValueError("The archive contains no nonempty Parquet files.")

    return members


def build_report(subjects, sessions, parquet_members):
    subject_children = set()
    outcomes_by_child = defaultdict(set)

    for row in subjects:
        child_id = row["sub_id"]
        if child_id:
            if row["visit"] == VISIT:
                subject_children.add(child_id)
            if row["asd_36"]:
                outcomes_by_child[child_id].add(row["asd_36"])

    outcomes = {
        child_id: outcome
        for child_id in subject_children
        for outcome in VALID_OUTCOMES
        if outcomes_by_child[child_id] == {outcome}
    }

    session_counts = Counter()
    covered_children = set()

    for row in sessions:
        child_id = row["sub_id"]
        if row["visit"] != VISIT or child_id not in outcomes:
            continue

        if not row["filename"]:
            session_counts["Blank filename"] += 1
            continue

        matches = parquet_members[recording_stem(row["filename"])]
        if matches == 1:
            session_counts["Matched"] += 1
            covered_children.add(child_id)
        elif matches > 1:
            session_counts["Ambiguous archive match"] += 1
        else:
            session_counts["No archive match"] += 1

    eligible_children = {
        row["sub_id"]
        for row in sessions
        if row["visit"] == VISIT and row["sub_id"] in outcomes
    }

    lines = [
        "ASD-FEAT 18-month visual feature coverage audit",
        "Matches use the full recording filename without its extension.",
        "",
        f"Nonempty Parquet archive members: {sum(parquet_members.values())}",
        f"18-month session rows in the candidate cohort: {sum(session_counts.values())}",
    ]

    for status in ("Matched", "No archive match", "Blank filename", "Ambiguous archive match"):
        lines.append(f"  {status}: {session_counts[status]}")

    for heading, children in (
        ("Candidate children with at least one listed session", eligible_children),
        ("Children with at least one uniquely matched Parquet file", covered_children),
        ("Children with no uniquely matched Parquet file", eligible_children - covered_children),
    ):
        counts = Counter(outcomes[child_id] for child_id in children)
        lines.extend(["", heading, f"  Total: {len(children)}"])
        for outcome in VALID_OUTCOMES:
            lines.append(f"  {outcome}: {counts[outcome]}")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Audit ASD-FEAT visual file coverage.")
    parser.add_argument(
        "metadata_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_METADATA_DIR,
        help="Extracted metadata folder (default: data/raw/asd_feat_metadata).",
    )
    parser.add_argument(
        "--parquet-archive",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help="Visual archive (default: data/raw/parquet_files.tar.gz).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path for the saved visual coverage report.",
    )
    args = parser.parse_args()

    if not args.metadata_dir.is_dir():
        parser.error(f"Folder not found: {args.metadata_dir}")
    if not args.parquet_archive.is_file():
        parser.error(f"Archive not found: {args.parquet_archive}")

    labels = args.metadata_dir / "labels"
    try:
        output = args.output.resolve()
        source_files = {path.resolve() for path in args.metadata_dir.rglob("*.csv")}
        source_files.add(args.parquet_archive.resolve())
        if output in source_files:
            parser.error("The output path points to a source file. Choose a new path.")

        subjects = read_label_table(
            labels / "subject_labels.csv", {"sub_id", "visit", "asd_36"}
        )
        sessions = read_label_table(
            labels / "session_labels.csv", {"sub_id", "visit", "filename"}
        )

        print(f"Scanning {args.parquet_archive.name}. This may take a few minutes.", flush=True)
        parquet_members = read_parquet_members(args.parquet_archive)
        report = build_report(subjects, sessions, parquet_members)
        print(report, end="")

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
    except (OSError, EOFError, UnicodeError, csv.Error, tarfile.TarError, ValueError) as error:
        parser.exit(1, f"Could not complete the visual coverage audit: {error}\n")

    print(f"\nAudit report saved to {output}")


if __name__ == "__main__":
    main()