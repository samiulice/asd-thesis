"""Audit behavior labels and tracking flags in the 18-month ASD-FEAT cohort.

Rebuild the candidate cohort from the metadata, then read four columns from
each matching Parquet file. Count behavior labels and show how each label
co-occurs with the two tracking flags. These are frame counts. Annotation
coverage must be verified separately before interpreting a zero as absence.

Default report: data/audits/asd_feat_18_month_behavior_label_audit.txt
"""

import argparse
import csv
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA_DIR = PROJECT_ROOT / "data" / "raw" / "asd_feat_metadata"
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "raw" / "parquet_files.tar.gz"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "audits" / "asd_feat_18_month_behavior_label_audit.txt"
)

VISIT = "18"
VALID_OUTCOMES = ("ASD", "Not ASD")
BEHAVIORS = ("look_face", "vocal")
TRACKING_FIELDS = ("valid", "C_ success")
COLUMNS = (*BEHAVIORS, *TRACKING_FIELDS)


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


def load_candidate_recordings(metadata_dir):
    labels = metadata_dir / "labels"
    subjects = read_label_table(
        labels / "subject_labels.csv", {"sub_id", "visit", "asd_36"}
    )
    sessions = read_label_table(
        labels / "session_labels.csv", {"sub_id", "visit", "filename"}
    )

    subject_children = set()
    outcomes_by_child = defaultdict(set)
    for row in subjects:
        child_id = row["sub_id"]
        if not child_id:
            continue
        if row["visit"] == VISIT:
            subject_children.add(child_id)
        if row["asd_36"]:
            outcomes_by_child[child_id].add(row["asd_36"])

    # Use the same eligibility rule as Steps 2 and 3.
    eligible = {
        child_id
        for child_id in subject_children
        if any(outcomes_by_child[child_id] == {outcome} for outcome in VALID_OUTCOMES)
    }

    candidate_children = set()
    recordings = Counter()
    session_rows = 0
    blank_filenames = 0

    for row in sessions:
        if row["visit"] != VISIT or row["sub_id"] not in eligible:
            continue

        candidate_children.add(row["sub_id"])
        session_rows += 1
        if row["filename"]:
            # Keep Parent1, Parent2, and Examiner recordings distinct.
            stem = PurePosixPath(row["filename"].replace("\\", "/")).stem
            recordings[stem] += 1
        else:
            blank_filenames += 1

    return candidate_children, recordings, session_rows, blank_filenames


def count_parquet_values(source, pa, pq):
    # Parquet needs random access. Buffer one archive member at a time.
    with pq.ParquetFile(pa.BufferReader(source.read())) as parquet:
        missing = set(COLUMNS) - set(parquet.schema_arrow.names)
        if missing:
            return "Missing required columns", 0, None

        counts = {behavior: Counter() for behavior in BEHAVIORS}
        frames = 0

        for batch in parquet.iter_batches(columns=list(COLUMNS)):
            frames += batch.num_rows
            values = batch.to_pydict()

            # Keep original codes, including nulls and any unexpected integers.
            for behavior in BEHAVIORS:
                counts[behavior].update(
                    zip(values[behavior], values["valid"], values["C_ success"])
                )

    if frames == 0:
        return "No frames", 0, None

    return "Audited", frames, counts


def audit_archive(archive_path, recordings, pa, pq):
    matches = Counter()
    summaries = {}

    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if (
                not member.isfile()
                or member.size == 0
                or path.suffix.lower() != ".parquet"
                or path.stem not in recordings
            ):
                continue

            stem = path.stem
            matches[stem] += 1
            if matches[stem] > 1:
                # Exclude ambiguous archive matches from all frame totals.
                summaries.pop(stem, None)
                continue

            source = archive.extractfile(member)
            if source is None:
                raise OSError("Could not open a matching archive member.")

            with source:
                try:
                    summaries[stem] = count_parquet_values(source, pa, pq)
                except (pa.ArrowException, ValueError):
                    summaries[stem] = ("Parquet decode failed", 0, None)

    statuses = Counter()
    frame_counts = {behavior: Counter() for behavior in BEHAVIORS}
    total_frames = 0

    # Count each recording once, even if its filename repeats in the metadata.
    for stem in recordings:
        if matches[stem] == 0:
            statuses["No archive match"] += 1
        elif matches[stem] > 1:
            statuses["Ambiguous archive match"] += 1
        else:
            status, frames, counts = summaries[stem]
            statuses[status] += 1
            if counts is not None:
                total_frames += frames
                for behavior in BEHAVIORS:
                    frame_counts[behavior].update(counts[behavior])

    return statuses, total_frames, frame_counts


def format_code(value):
    return "NULL" if value is None else repr(value)


def build_report(candidate_count, recordings, session_rows, blank_filenames,
                 statuses, total_frames, frame_counts):
    lines = [
        "ASD-FEAT 18-month behavior label audit",
        "Scope: recordings in the 18-to-36-month candidate cohort",
        "",
        f"Candidate children: {candidate_count}",
        f"Listed session rows: {session_rows}",
        f"Session rows with a blank filename: {blank_filenames}",
        f"Distinct recording filenames to audit: {len(recordings)}",
        f"Extra session rows repeating a recording filename: "
        f"{sum(recordings.values()) - len(recordings)}",
        "",
        "Recording audit results:",
    ]
    for status in (
        "Audited",
        "No archive match",
        "Ambiguous archive match",
        "Missing required columns",
        "Parquet decode failed",
        "No frames",
    ):
        lines.append(f"  {status}: {statuses[status]}")

    lines.extend(["", f"Total frames decoded from audited recordings: {total_frames}"])

    for behavior, combinations in frame_counts.items():
        label_counts = Counter()
        for (label, valid, success), count in combinations.items():
            label_counts[label] += count

        lines.extend(["", f"{behavior} label counts:"])
        for label in (0, 1, None):
            lines.append(f"  {format_code(label)}: {label_counts[label]}")
        for label in sorted(set(label_counts) - {0, 1, None}, key=repr):
            lines.append(f"  Other code {format_code(label)}: {label_counts[label]}")

        lines.append(f"{behavior} by tracking flags (observed combinations):")
        for (label, valid, success), count in sorted(
            combinations.items(),
            key=lambda item: tuple(format_code(value) for value in item[0]),
        ):
            lines.append(
                f"  label={format_code(label)}, valid={format_code(valid)}, "
                f"C_ success={format_code(success)}: {count}"
            )

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
        help="Path for the saved behavior label audit report.",
    )
    args = parser.parse_args()

    if not args.metadata_dir.is_dir():
        parser.error(f"Folder not found: {args.metadata_dir}")
    if not args.parquet_archive.is_file():
        parser.error(f"Archive not found: {args.parquet_archive}")

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        parser.exit(
            1,
            f"Could not import PyArrow: {error}\n"
            "Install it with: python -m pip install pyarrow\n",
        )

    try:
        output = args.output.resolve()
        source_files = {
            args.parquet_archive.resolve(),
            (args.metadata_dir / "labels" / "subject_labels.csv").resolve(),
            (args.metadata_dir / "labels" / "session_labels.csv").resolve(),
        }
        if any(
            output == source or (
                output.exists() and source.exists() and output.samefile(source)
            )
            for source in source_files
        ):
            parser.error("The output path points to a source file. Choose a new path.")

        children, recordings, session_rows, blanks = load_candidate_recordings(
            args.metadata_dir
        )
        if not recordings:
            raise ValueError("No candidate recording filenames found in the metadata.")

        print(f"Scanning {args.parquet_archive.name}. This may take a few minutes.", flush=True)
        statuses, total_frames, counts = audit_archive(
            args.parquet_archive, recordings, pa, pq
        )
        report = build_report(
            len(children), recordings, session_rows, blanks, statuses, total_frames, counts
        )

        print(report, end="")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
    except (OSError, EOFError, UnicodeError, csv.Error, tarfile.TarError, ValueError) as error:
        parser.exit(1, f"Could not complete the behavior label audit: {error}\n")

    print(f"\nAudit report saved to {output}")


if __name__ == "__main__":
    main()