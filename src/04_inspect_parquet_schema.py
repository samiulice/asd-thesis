"""Verify that PyArrow can open and decode one 18-month ASD-FEAT file.

Report the names and types of behavior, timing, and tracking columns.
Use those fields to design the next audit of behavior labels and tracking
validity across the cohort. This check covers one file.

Default report: data/audits/asd_feat_parquet_schema_audit.txt
"""

# Please run this script in a Python environment with PyArrow installed.
# To install PyArrow, run: python -m pip install pyarrow

# How to run: python src/04_inspect_parquet_schema.py  --parquet-archive <path_to_parquet_archive> --output <path_to_save_audit_report>
# e.g. python src/04_inspect_parquet_schema.py --parquet-archive data/raw/parquet_files.tar.gz --output data/audits/asd_feat_parquet_schema_audit.txt
# --parquet-archive is optional. If not provided, the default path will be used: data/raw/parquet_files.tar.gz
# --Output is optional. If not provided, the default path will be used: data/audits/asd_feat_parquet_schema_audit.txt

import argparse
import tarfile
from pathlib import Path, PurePosixPath


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "raw" / "parquet_files.tar.gz"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "audits" / "asd_feat_parquet_schema_audit.txt"
VISIT = "18"
SCHEMA_KEYWORDS = (
    "vocal", "look", "valid", "confid", "success", "frame", "time", "annot",
)


def inspect_parquet_schema(archive_path, pa, pq):
    # Scan the compressed archive sequentially and load only the selected file.
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if (
                member.isfile()
                and member.size > 0
                and path.suffix.lower() == ".parquet"
                and f"_{VISIT}_" in path.stem
            ):
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError("Could not read the selected Parquet member.")

                with source:
                    file_data = source.read()

                with pq.ParquetFile(pa.BufferReader(file_data)) as parquet:
                    return build_report(parquet)

    raise ValueError(f"No nonempty {VISIT}-month Parquet file found in the archive.")


def build_report(parquet):
    schema = parquet.schema_arrow
    # Decode a small batch to verify that the file can serve actual data.
    # The report includes only the number of decoded rows.
    batch = next(parquet.iter_batches(batch_size=5), None)
    if batch is None or batch.num_rows == 0:
        raise ValueError("The selected Parquet file has no rows to decode.")

    fields = [
        f"  {field.name} -> {field.type}"
        for field in schema
        if any(keyword in field.name.lower() for keyword in SCHEMA_KEYWORDS)
    ]

    lines = [
        "ASD-FEAT 18-month Parquet schema audit",
        "Scope: one sample file",
        "",
        f"Rows: {parquet.metadata.num_rows}",
        f"Row groups: {parquet.metadata.num_row_groups}",
        f"Columns: {len(schema)}",
        f"Rows decoded in first batch: {batch.num_rows}",
        "",
        "Behavior, timing, and tracking fields:",
    ]
    lines.extend(fields or ["  No fields matched the search keywords."])

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
        help="Path for the saved schema audit report.",
    )
    args = parser.parse_args()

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
        if output == args.parquet_archive.resolve() or (
            output.exists() and output.samefile(args.parquet_archive)
        ):
            parser.error("The output path points to the source archive. Choose a new path.")

        print(f"Scanning {args.parquet_archive.name} for one 18-month file.", flush=True)
        report = inspect_parquet_schema(args.parquet_archive, pa, pq)
        print(report, end="")

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
    except (OSError, EOFError, tarfile.TarError, pa.ArrowException, ValueError) as error:
        parser.exit(1, f"Could not complete the Parquet schema audit: {error}\n")

    print(f"\nAudit report saved to {output}")


if __name__ == "__main__":
    main()