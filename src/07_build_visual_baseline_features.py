"""Build child-level gaze features for the 18-to-36-month ASD-FEAT baseline.

Read the 18-month recordings and summarize the median and interquartile
range of each gaze component. Average the recording summaries per child
and attach the child's 36-month outcome. The CSV contains one row per
child. Blank feature cells indicate that no recording supplied usable gaze.

Default CSV: data/processed/visual_baseline_18m.csv
Default report: data/audits/asd_feat_18_month_visual_features_audit.txt
"""

import argparse
import csv
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_METADATA = RAW_DIR / "asd_feat_metadata"
DEFAULT_ARCHIVE = RAW_DIR / "parquet_files.tar.gz"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "visual_baseline_18m.csv"
DEFAULT_REPORT = (
    PROJECT_ROOT / "data" / "audits" / "asd_feat_18_month_visual_features_audit.txt"
)

VISIT = "18"
OUTCOMES = ("ASD", "Not ASD")
GAZE = ("gaze0", "gaze1", "gaze2")
PARQUET_COLUMNS = ("valid", *GAZE)
FEATURES = (
    *(f"{name}_median" for name in GAZE),
    *(f"{name}_iqr" for name in GAZE),
)


def read_label_table(path, required_columns):
    """Read only the metadata fields used to define and join the cohort."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(required_columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")

        return [
            {column: (row.get(column) or "").strip() for column in required_columns}
            for row in reader
        ]


def load_cohort(metadata_dir):
    """Reproduce the Step 5 candidate cohort and map recording stems to children."""
    labels = metadata_dir / "labels"
    subjects = read_label_table(
        labels / "subject_labels.csv", ("sub_id", "visit", "asd_36")
    )
    sessions = read_label_table(
        labels / "session_labels.csv", ("sub_id", "visit", "filename")
    )

    children_at_18 = set()
    outcomes_by_child = defaultdict(set)
    for row in subjects:
        child = row["sub_id"]
        if not child:
            continue
        if row["visit"] == VISIT:
            children_at_18.add(child)
        if row["asd_36"]:
            outcomes_by_child[child].add(row["asd_36"])

    eligible = {
        child: outcome
        for child in children_at_18
        for outcome in OUTCOMES
        if outcomes_by_child[child] == {outcome}
    }

    cohort = {}
    recordings = {}
    listed_sessions = 0
    blank_filenames = 0
    duplicate_sessions = 0

    for row in sessions:
        child = row["sub_id"]
        if row["visit"] != VISIT or child not in eligible:
            continue

        cohort[child] = eligible[child]
        listed_sessions += 1
        if not row["filename"]:
            blank_filenames += 1
            continue

        # Keep the full recording stem, including the interaction partner.
        stem = PurePosixPath(row["filename"].replace("\\", "/")).stem
        previous_child = recordings.get(stem)
        if previous_child is not None:
            if previous_child != child:
                raise ValueError(f"Recording {stem!r} is assigned to multiple children.")
            duplicate_sessions += 1
            continue

        recordings[stem] = child

    if not cohort or not recordings:
        raise ValueError("No eligible 18-month cohort with recording filenames was found.")

    return cohort, recordings, listed_sessions, blank_filenames, duplicate_sessions


def summarize_recording(source):
    """Read the gaze and tracking data for one recording and summarize usable frames."""
    # Parquet needs random access. Buffer one archive member at a time.
    with pq.ParquetFile(pa.BufferReader(source.read())) as parquet:
        missing = set(PARQUET_COLUMNS) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"Missing Parquet columns: {', '.join(sorted(missing))}")

        table = parquet.read(columns=list(PARQUET_COLUMNS))

    # Arrow nulls in numeric columns convert to NaN and fail the usable-frame test.
    valid = table["valid"].to_numpy(zero_copy_only=False)
    gaze = np.column_stack(
        [
            table[name].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            for name in GAZE
        ]
    )

    tracked = valid == 1
    usable = tracked & np.isfinite(gaze).all(axis=1)
    values = gaze[usable]

    summary = None
    if len(values):
        q25, median, q75 = np.percentile(values, [25, 50, 75], axis=0)
        summary = np.concatenate((median, q75 - q25))

    return table.num_rows, int(tracked.sum()), len(values), summary


def scan_archive(archive_path, recordings):
    """Match and summarize distinct recordings in one sequential archive scan."""
    matches = Counter()
    summaries = {}

    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            stem = path.stem
            if (
                not member.isfile()
                or member.size == 0
                or path.suffix.lower() != ".parquet"
                or stem not in recordings
            ):
                continue

            matches[stem] += 1
            if matches[stem] > 1:
                raise ValueError(f"Multiple nonempty archive members match {stem!r}.")

            source = archive.extractfile(member)
            if source is None:
                raise OSError(f"Could not open archive member {member.name!r}.")

            with source:
                try:
                    summaries[stem] = summarize_recording(source)
                except (pa.ArrowException, OSError, TypeError, ValueError) as error:
                    raise ValueError(f"{member.name}: {error}") from error

            if len(summaries) % 50 == 0:
                print(f"Summarized {len(summaries)}/{len(recordings)} recordings.", flush=True)

    missing = sorted(set(recordings) - set(summaries))
    if missing:
        examples = ", ".join(missing[:5])
        raise ValueError(f"{len(missing)} recordings have no archive match. Examples: {examples}")

    return summaries


def build_child_rows(cohort, recordings, summaries):
    """Give each usable recording equal weight within its child."""
    usable_by_child = defaultdict(list)
    for stem, (_, _, _, summary) in summaries.items():
        if summary is not None:
            usable_by_child[recordings[stem]].append(summary)

    rows = []
    for child, outcome in sorted(cohort.items()):
        child_summaries = usable_by_child[child]
        features = (
            np.mean(child_summaries, axis=0).tolist()
            if child_summaries
            else [None] * len(FEATURES)
        )
        rows.append((child, outcome, *features))

    return rows, {child for child, values in usable_by_child.items() if values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata_dir", nargs="?", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--parquet-archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    try:
        output = args.output.resolve()
        report = args.report.resolve()
        raw_dir = RAW_DIR.resolve()
        metadata_dir = args.metadata_dir.resolve()
        archive_path = args.parquet_archive.resolve()

        # Protect the dataset inputs from accidental output-path overrides.
        for destination in (output, report):
            if destination == archive_path or any(
                destination == directory or directory in destination.parents
                for directory in (raw_dir, metadata_dir)
            ):
                raise ValueError(f"Output path points into the source data: {destination}")

        if output == report or (
            output.exists() and report.exists() and output.samefile(report)
        ):
            raise ValueError("The feature CSV and audit report need different paths.")

        cohort, recordings, listed, blank, duplicates = load_cohort(metadata_dir)
        print(
            f"Scanning {archive_path.name} for {len(recordings)} candidate recordings.",
            flush=True,
        )
        summaries = scan_archive(archive_path, recordings)
        rows, usable_children = build_child_rows(cohort, recordings, summaries)

        outcomes = Counter(cohort.values())
        usable_outcomes = Counter(cohort[child] for child in usable_children)
        total_frames = sum(summary[0] for summary in summaries.values())
        tracked_frames = sum(summary[1] for summary in summaries.values())
        usable_frames = sum(summary[2] for summary in summaries.values())
        usable_recordings = sum(summary[2] > 0 for summary in summaries.values())

        lines = [
            "ASD-FEAT 18-month visual baseline feature audit",
            f"Candidate children / output rows: {len(rows)}",
            f"  ASD: {outcomes['ASD']}",
            f"  Not ASD: {outcomes['Not ASD']}",
            f"Listed session rows: {listed}",
            f"  Blank filenames: {blank}",
            f"  Extra rows repeating a recording filename: {duplicates}",
            f"Distinct recordings decoded: {len(summaries)}",
            f"Recordings with usable gaze: {usable_recordings}",
            f"Recordings without usable gaze: {len(summaries) - usable_recordings}",
            f"Total frames: {total_frames}",
            f"Frames with valid == 1: {tracked_frames}",
            f"Frames with valid == 1 and all three gaze values finite: {usable_frames}",
            f"Children with usable gaze: {len(usable_children)}",
            f"  ASD: {usable_outcomes['ASD']}",
            f"  Not ASD: {usable_outcomes['Not ASD']}",
            f"Children with all gaze features missing: {len(rows) - len(usable_children)}",
        ]
        summary_text = "\n".join(lines) + "\n"

        output.parent.mkdir(parents=True, exist_ok=True)
        report.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination)
            writer.writerow(("sub_id", "asd_36", *FEATURES))
            writer.writerows(rows)
        report.write_text(summary_text, encoding="utf-8")

    except (OSError, EOFError, UnicodeError, csv.Error, tarfile.TarError, ValueError) as error:
        parser.exit(1, f"Could not build visual baseline features: {error}\n")

    print(summary_text, end="")
    print(f"\nFeature CSV saved to {output}")
    print(f"Audit report saved to {report}")


if __name__ == "__main__":
    main()