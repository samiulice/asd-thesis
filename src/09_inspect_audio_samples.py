"""Decode bounded numeric NPY samples from the 18-month cohort, without extraction.

Select the first eligible member in each requested archive (default parts
01, 10 and 19). This checks complete numeric payloads only for those samples;
it does not establish cohort-wide usability, audio quality or behavior.
Requires only Python's standard library. Run with python -B to avoid bytecode.
"""

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import math
import platform
import struct
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HEADER_LIMIT = 8192
CHUNK_BYTES = 64 * 1024
FLOAT_DTYPES = {"<f4": "<f", ">f4": ">f", "<f8": "<d", ">f8": ">d"}
FIELDS = (
    "archive_path", "member_name", "member_index", "sub_id", "fold", "status", "error",
    "member_bytes", "member_sha256", "npy_version", "shape_json", "dtype",
    "fortran_order", "header_bytes", "payload_bytes", "expected_payload_bytes",
    "payload_size_exact", "array_cells", "finite_count", "nan_count",
    "positive_inf_count", "negative_inf_count", "finite_negative_count", "zero_count",
    "finite_min", "finite_max",
)


def load_audit_module(path):
    spec = importlib.util.spec_from_file_location("step9_audio_audit", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import cohort validator: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inspect_npy(source, member_bytes, max_member_bytes=64 * 1024 * 1024):
    """Validate a floating NPY payload with at most 64 KiB numeric buffering."""
    if not 0 < member_bytes <= max_member_bytes:
        raise ValueError(f"Member size {member_bytes} exceeds the positive sample limit.")
    digest = hashlib.sha256()

    def read_exact(length):
        data = source.read(length)
        if len(data) != length:
            raise ValueError(f"Truncated NPY member: wanted {length} bytes, got {len(data)}.")
        digest.update(data)
        return data

    magic = read_exact(8)
    if magic[:6] != b"\x93NUMPY":
        raise ValueError("Selected member does not have NPY magic; no deserialization attempted.")
    version = tuple(magic[6:8])
    if version == (1, 0):
        length = struct.unpack("<H", read_exact(2))[0]
        prefix_bytes, encoding = 10, "latin1"
    elif version in ((2, 0), (3, 0)):
        length = struct.unpack("<I", read_exact(4))[0]
        prefix_bytes, encoding = 12, "utf-8" if version == (3, 0) else "latin1"
    else:
        raise ValueError(f"Unsupported NPY version {version}.")
    if not 0 < length <= HEADER_LIMIT:
        raise ValueError(f"NPY header length {length} exceeds the bounded limit.")
    tree = ast.parse(read_exact(length).decode(encoding).strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 256:
        raise ValueError("NPY header exceeds the syntax complexity limit.")
    header = ast.literal_eval(tree)
    if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
        raise ValueError("Unexpected NPY header structure.")
    shape = header["shape"]
    if not isinstance(shape, tuple) or not 1 <= len(shape) <= 32 or any(
        type(value) is not int or value <= 0 for value in shape
    ):
        raise ValueError("Expected a nonempty numeric array with positive dimensions.")
    if type(header["fortran_order"]) is not bool:
        raise ValueError("Invalid NPY storage-order flag.")
    dtype = header["descr"]
    if not isinstance(dtype, str) or dtype not in FLOAT_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; only explicit-endian float32/64 are decoded.")
    code = FLOAT_DTYPES[dtype]
    item_bytes = struct.calcsize(code)
    cells = math.prod(shape)
    expected_payload = cells * item_bytes
    header_bytes = prefix_bytes + length
    if member_bytes != header_bytes + expected_payload:
        raise ValueError(
            f"NPY size mismatch: member={member_bytes}, header={header_bytes}, "
            f"expected numeric payload={expected_payload}."
        )
    counts = {
        "finite_count": 0, "nan_count": 0, "positive_inf_count": 0,
        "negative_inf_count": 0, "finite_negative_count": 0, "zero_count": 0,
    }
    minimum = maximum = None
    remaining = expected_payload
    while remaining:
        chunk = read_exact(min(CHUNK_BYTES, remaining))
        remaining -= len(chunk)
        for (value,) in struct.iter_unpack(code, chunk):
            if math.isnan(value):
                counts["nan_count"] += 1
            elif math.isinf(value):
                counts["positive_inf_count" if value > 0 else "negative_inf_count"] += 1
            else:
                counts["finite_count"] += 1
                counts["finite_negative_count"] += value < 0
                counts["zero_count"] += value == 0
                minimum = value if minimum is None else min(minimum, value)
                maximum = value if maximum is None else max(maximum, value)
    if source.read(1):
        raise ValueError("Extra bytes after the declared NPY member payload.")
    return {
        "member_bytes": member_bytes, "member_sha256": digest.hexdigest(),
        "npy_version": ".".join(map(str, version)), "shape_json": json.dumps(shape),
        "dtype": dtype, "fortran_order": header["fortran_order"],
        "header_bytes": header_bytes, "payload_bytes": expected_payload,
        "expected_payload_bytes": expected_payload, "payload_size_exact": True,
        "array_cells": cells, **counts, "finite_min": minimum, "finite_max": maximum,
    }


def inspect_archive(path, sessions, audit, max_member_bytes):
    row = {"archive_path": str(path.resolve()), "status": "no_eligible_member_found", "error": ""}
    with tarfile.open(path, mode="r|gz") as archive:
        for index, member in enumerate(archive, 1):
            stem = audit.full_stem(member.name)
            if not member.isfile() or member.size <= 0 or stem not in sessions:
                continue
            row.update({"member_name": member.name, "member_index": index,
                        "sub_id": sessions[stem]["sub_id"], "fold": sessions[stem]["fold"],
                        "member_bytes": member.size})
            source = archive.extractfile(member)
            if source is None:
                raise OSError(f"Could not read selected member: {member.name}")
            try:
                with source:
                    row.update(inspect_npy(source, member.size, max_member_bytes))
                row["status"] = "selected_numeric_payload_validated"
            except (OSError, EOFError, ValueError, TypeError, SyntaxError, UnicodeError,
                    struct.error, RecursionError) as error:
                row["status"] = "selected_member_validation_failed"
                row["error"] = f"{type(error).__name__}: {error}"
            break
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "data/raw/audio_features")
    parser.add_argument("--parts", type=int, nargs="+", default=[1, 10, 19])
    parser.add_argument("--metadata-dir", type=Path, default=ROOT / "data/raw/asd_feat_metadata")
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/visual_baseline_18m.csv")
    parser.add_argument("--folds", type=Path,
                        default=ROOT / "data/results/visual_baseline_18m_v2/fold_assignments.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data/audits/audio_18m_step9_samples_20261116")
    parser.add_argument("--max-member-mib", type=int, default=64)
    args = parser.parse_args()
    if len(args.parts) != len(set(args.parts)) or any(part not in range(1, 20) for part in args.parts):
        parser.error("--parts must contain unique release part numbers between 1 and 19.")
    if not 1 <= args.max_member_mib <= 512:
        parser.error("--max-member-mib must be between 1 and 512.")
    try:
        audit_path = ROOT / "src/09_audit_audio_features.py"
        audit = load_audit_module(audit_path)
        children, sessions, paths, schemas = audit.load_cohort(args.features, args.folds, args.metadata_dir)
        archives = [args.audio_dir / f"audio_features.part{part:02d}.tar.gz" for part in args.parts]
        for path in archives:
            if not path.is_file():
                raise ValueError(f"Requested sample archive not found: {path}")
        output_dir = args.output_dir.resolve()
        audit.validate_output(output_dir, [*paths.values(), *archives, audit_path, Path(__file__)], args.audio_dir)
        provenance = {name: audit.file_provenance(path) for name, path in paths.items()}
        provenance["cohort_validator"] = audit.file_provenance(audit_path)
        provenance["sample_script"] = audit.file_provenance(Path(__file__))
        output_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for path in archives:
            print(f"Inspecting first eligible member: {path.name}", flush=True)
            try:
                row = inspect_archive(path, sessions, audit, args.max_member_mib * 1024 * 1024)
            except (OSError, EOFError, tarfile.TarError, ValueError) as error:
                row = {"archive_path": str(path.resolve()), "status": "archive_scan_failed",
                       "error": f"{type(error).__name__}: {error}"}
            rows.append(row)
            print(f"  {row['status']}: {row.get('member_name', '(none)')}", flush=True)
        limitations = [
            "Deterministic first eligible member per selected archive; not a random or representative cohort sample.",
            "Full numeric finite-value checks apply only to the selected NPY payloads, not all 270 sessions.",
            "Finiteness, zero/negative values and value ranges describe encoding; they do not validate audio quality or behavior.",
            "No behavioral observability, annotation completeness, speaker identity or silence interpretation was established.",
            "Member SHA256 hashes cover complete selected NPY files. Archive checksum verification is a separate audit.",
            "Early-stopping sample scans cannot establish archive-wide completeness, uniqueness or duplicates.",
            "No temporal alignment, physical units or actual recording duration were verified.",
            "No files were extracted, no pickle/object payloads loaded, no features generated and no models trained.",
        ]
        metadata = {
            "completed_utc": datetime.now(timezone.utc).isoformat(), "command": [sys.executable, *sys.argv],
            "python_version": sys.version, "platform": platform.platform(),
            "working_directory": str(Path.cwd()), "inputs": provenance, "input_csv_columns": schemas,
            "child_count": len(children), "eligible_session_count": len(sessions), "parts": args.parts,
            "selection": "first nonempty regular member with exact eligible full session stem in each requested archive",
            "numeric_buffer_bytes": CHUNK_BYTES, "header_limit_bytes": HEADER_LIMIT,
            "max_member_bytes": args.max_member_mib * 1024 * 1024,
            "archive_paths_and_sizes": [{"path": str(path.resolve()), "bytes": path.stat().st_size}
                                       for path in archives],
            "archive_hash_verification": "not_performed_by_this_sample_script",
            "randomness": "none", "samples": rows, "limitations": limitations,
        }
        audit.write_csv(output_dir / "sample_payloads.csv", FIELDS, rows)
        with (output_dir / "run_metadata.json").open("x", encoding="utf-8") as destination:
            json.dump(metadata, destination, indent=2, allow_nan=False)
            destination.write("\n")
        lines = ["ASD-FEAT Step 9: bounded selected audio NPY payload audit",
                 f"Eligible cohort: {len(children)} children; {len(sessions)} sessions.",
                 f"Requested archive parts: {', '.join(f'{part:02d}' for part in args.parts)}", ""]
        for row in rows:
            lines.append(f"{row['archive_path']}: {row['status']}")
            lines.append(f"  Member: {row.get('member_name', '(none)')}")
            if row["status"] == "selected_numeric_payload_validated":
                lines.extend([
                    f"  Shape={row['shape_json']}; dtype={row['dtype']}; Fortran order={row['fortran_order']}",
                    f"  Exact payload bytes={row['payload_bytes']}; cells={row['array_cells']}",
                    f"  Finite={row['finite_count']}; NaN={row['nan_count']}; +Inf={row['positive_inf_count']}; -Inf={row['negative_inf_count']}",
                    f"  Finite negative={row['finite_negative_count']}; zero={row['zero_count']}; finite range=[{row['finite_min']}, {row['finite_max']}]",
                    f"  Member SHA256={row['member_sha256']}",
                ])
            elif row.get("error"):
                lines.append(f"  Error: {row['error']}")
        lines.extend(["", "Limitations:", *(f"- {item}" for item in limitations)])
        report = "\n".join(lines) + "\n"
        with (output_dir / "audit.txt").open("x", encoding="utf-8") as destination:
            destination.write(report)
        print(report, end="")
        print(f"Sample audit outputs: {output_dir}")
        return 0 if all(row["status"] == "selected_numeric_payload_validated" for row in rows) else 2
    except (OSError, ValueError, UnicodeError, csv.Error) as error:
        print(f"Audio sample audit failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
