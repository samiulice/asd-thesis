"""Build eight fixed audio summaries for the saved 18-month child cohort.

Stream each official archive once, hash its compressed bytes, validate every
selected numeric NPY payload, and retain the existing session/fold mapping.
Only a completely successful run publishes recording/child feature tables.
No fitting, logarithm, normalization, behavior inference or modeling occurs.
"""

import argparse
import ast
from array import array
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import platform
import struct
import sys
import tarfile
import time


ROOT = Path(__file__).resolve().parents[1]
FEATURES = tuple(f"audio_mel_group{group}_{stat}" for stat in ("median", "iqr") for group in range(1, 5))
HEADER_LIMIT = 8192
HASH_CHUNK_BYTES = 8 * 1024 * 1024
MANIFEST_MD5 = "122665aa1c55120cf28e006a699bb207"
VALIDATION_FIELDS = (
    "full_session_stem", "sub_id", "fold", "archive_name", "member_name", "status", "error",
    "member_bytes", "member_sha256", "shape_json", "dtype", "fortran_order", "time_columns",
    "header_bytes", "payload_bytes", "array_cells", "finite_count", "negative_count", "zero_count",
)
ARCHIVE_FIELDS = (
    "archive_name", "path", "bytes_read", "expected_sha256", "actual_sha256", "checksum_status",
    "scan_status", "selected_members", "excluded_18m_members", "error",
)
DATA_ERRORS = (OSError, EOFError, ValueError, TypeError, SyntaxError, UnicodeError,
               struct.error, RecursionError, OverflowError)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HashingReader:
    """Hash the actual compressed bytes read by tarfile and the final EOF drain."""
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size=-1):
        if size < 0:
            raise ValueError("Unbounded compressed-file reads are prohibited.")
        block = self.source.read(size)
        self.digest.update(block)
        self.bytes_read += len(block)
        return block


def linear_quantile(sorted_values, probability):
    if not sorted_values or not 0 <= probability <= 1:
        raise ValueError("Quantile needs a nonempty sorted sequence and probability in [0,1].")
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return (1.0 - weight) * sorted_values[lower] + weight * sorted_values[upper]


def summarize_recording(source, member_bytes, max_member_bytes=64 * 1024 * 1024):
    """Decode one row at a time; store only one group's temporal sums for sorting."""
    if not 0 < member_bytes <= max_member_bytes:
        raise ValueError(f"Member size {member_bytes} is outside the configured positive limit.")
    digest = hashlib.sha256()

    def read_exact(length):
        value = source.read(length)
        if len(value) != length:
            raise ValueError(f"Truncated NPY read: expected {length}, obtained {len(value)} bytes.")
        digest.update(value)
        return value

    magic = read_exact(8)
    if magic[:6] != b"\x93NUMPY":
        raise ValueError("NPY magic missing; no generic deserialization attempted.")
    version = tuple(magic[6:8])
    if version == (1, 0):
        header_length = struct.unpack("<H", read_exact(2))[0]
        prefix_bytes, encoding = 10, "latin1"
    elif version in ((2, 0), (3, 0)):
        header_length = struct.unpack("<I", read_exact(4))[0]
        prefix_bytes, encoding = 12, "utf-8" if version == (3, 0) else "latin1"
    else:
        raise ValueError(f"Unsupported NPY version: {version}")
    if not 0 < header_length <= HEADER_LIMIT:
        raise ValueError("NPY header exceeds the bounded length limit.")
    tree = ast.parse(read_exact(header_length).decode(encoding).strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 256:
        raise ValueError("NPY header exceeds syntax complexity limit.")
    header = ast.literal_eval(tree)
    if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
        raise ValueError("Unexpected NPY header structure.")
    shape = header["shape"]
    if (not isinstance(shape, tuple) or len(shape) != 2 or type(shape[0]) is not int
            or shape[0] != 112 or type(shape[1]) is not int or shape[1] <= 0):
        raise ValueError(f"Expected shape (112,T), T>0; obtained {shape!r}.")
    if header["fortran_order"] is not False:
        raise ValueError("Only C-order arrays are supported.")
    dtype = header["descr"]
    if not isinstance(dtype, str) or dtype not in ("<f4", ">f4", "<f8", ">f8"):
        raise ValueError(f"Unsupported dtype {dtype!r}; object/pickle data are never loaded.")
    typecode = "f" if dtype.endswith("4") else "d"
    item_bytes = int(dtype[-1])
    if array(typecode).itemsize != item_bytes:
        raise ValueError("Host array item size does not match the NPY dtype.")
    time_columns = shape[1]
    header_bytes = prefix_bytes + header_length
    payload_bytes = 112 * time_columns * item_bytes
    if header_bytes + payload_bytes != member_bytes:
        raise ValueError("NPY member size disagrees with header and expected payload length.")
    swap = (dtype[0] == "<") != (sys.byteorder == "little")
    medians, iqrs = [], []
    negative = zeros = finite = 0
    isfinite = math.isfinite
    for group in range(4):
        temporal = [0.0] * time_columns
        for bin_in_group in range(28):
            values = array(typecode)
            values.frombytes(read_exact(time_columns * item_bytes))
            if swap:
                values.byteswap()
            for column, value in enumerate(values):
                if not isfinite(value):
                    raise ValueError(f"Nonfinite numeric value at row {group * 28 + bin_in_group}, column {column}.")
                temporal[column] += value
                negative += value < 0
                zeros += value == 0
            finite += len(values)
            del values
        for column in range(time_columns):
            temporal[column] /= 28.0
            if not isfinite(temporal[column]):
                raise ValueError("Nonfinite derived group mean; refusing feature publication.")
        temporal.sort()
        median = linear_quantile(temporal, 0.5)
        iqr = linear_quantile(temporal, 0.75) - linear_quantile(temporal, 0.25)
        if not isfinite(median) or not isfinite(iqr) or iqr < 0:
            raise ValueError("Invalid derived recording summary.")
        medians.append(median)
        iqrs.append(iqr)
        del temporal
    if source.read(1):
        raise ValueError("Unexpected extra bytes after numeric NPY payload.")
    features = dict(zip(FEATURES, (*medians, *iqrs)))
    validation = {
        "member_bytes": member_bytes, "member_sha256": digest.hexdigest(),
        "shape_json": json.dumps(shape), "dtype": dtype, "fortran_order": False,
        "time_columns": time_columns, "header_bytes": header_bytes, "payload_bytes": payload_bytes,
        "array_cells": 112 * time_columns, "finite_count": finite,
        "negative_count": negative, "zero_count": zeros,
    }
    return features, validation


def aggregate_children(children, sessions, recording_features):
    if set(recording_features) != set(sessions):
        raise ValueError("Child aggregation requires exactly all predefined session features.")
    grouped = defaultdict(list)
    for stem, session in sessions.items():
        grouped[session["sub_id"]].append(recording_features[stem])
    rows = []
    for child, info in sorted(children.items()):
        recordings = grouped[child]
        if not recordings:
            raise ValueError(f"No validated recordings for {child}.")
        values = {name: math.fsum(row[name] / len(recordings) for row in recordings) for name in FEATURES}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("Nonfinite child feature; refusing publication.")
        rows.append({"sub_id": child, "asd_36": info["asd_36"], **values})
    return rows


def load_step9_mapping(path, sessions, audit, audio_dir):
    required = {"sub_id", "fold", "full_session_stem", "local_coverage_status",
                "nonempty_member_matches", "matching_members_json"}
    rows, _ = audit.read_csv(path, required)
    mapping = {}
    for row in rows:
        stem = row["full_session_stem"]
        if stem not in sessions or stem in mapping:
            raise ValueError("Step 9 coverage has an unexpected or repeated session stem.")
        if row["sub_id"] != sessions[stem]["sub_id"] or row["fold"] != str(sessions[stem]["fold"]):
            raise ValueError("Step 9 coverage child/fold disagrees with fixed cohort.")
        if row["local_coverage_status"] != "matched_member_unvalidated" or row["nonempty_member_matches"] != "1":
            raise ValueError("Step 9 coverage must have exactly one matched member per session.")
        matches = json.loads(row["matching_members_json"])
        if not isinstance(matches, list) or len(matches) != 1 or not isinstance(matches[0], dict):
            raise ValueError("Invalid Step 9 member mapping.")
        archive = Path(matches[0]["archive"]).resolve()
        member = matches[0]["member"]
        if archive.parent != audio_dir.resolve() or archive.name not in audit.EXPECTED_ARCHIVES:
            raise ValueError("Step 9 archive mapping is outside the selected official archive directory.")
        if not isinstance(member, str) or audit.full_stem(member) != stem:
            raise ValueError("Step 9 member name disagrees with the full session stem.")
        mapping[stem] = (archive.name, member)
    if set(mapping) != set(sessions):
        raise ValueError("Step 9 coverage does not contain exactly the predefined sessions.")
    return mapping


def scan_archives(audio_dir, expected, sessions, mapping, audit, max_bytes, log):
    recordings, validation_rows, archive_rows = {}, [], []
    matches, failures = Counter(), []
    for archive_index, name in enumerate(audit.EXPECTED_ARCHIVES, 1):
        path = audio_dir / name
        archive_row = {"archive_name": name, "path": str(path.resolve()), "bytes_read": 0,
                       "expected_sha256": expected[name], "actual_sha256": "", "checksum_status": "not_checked",
                       "scan_status": "not_started", "selected_members": 0, "excluded_18m_members": 0, "error": ""}
        log(f"[{archive_index:02d}/19] Streaming and hashing {name}")
        try:
            before = path.stat()
            with path.open("rb") as raw:
                hashed = HashingReader(raw)
                try:
                    with tarfile.open(name=str(path), fileobj=hashed, mode="r|gz") as archive:
                        for member in archive:
                            stem = audit.full_stem(member.name)
                            if not member.isfile():
                                continue
                            if stem not in sessions:
                                tokens = stem.split("_", 2)
                                archive_row["excluded_18m_members"] += len(tokens) == 3 and tokens[1] == "18"
                                continue
                            matches[stem] += 1
                            archive_row["selected_members"] += 1
                            row = {"full_session_stem": stem, "sub_id": sessions[stem]["sub_id"],
                                   "fold": sessions[stem]["fold"], "archive_name": name, "member_name": member.name,
                                   "member_bytes": member.size, "status": "invalid", "error": ""}
                            try:
                                if matches[stem] != 1:
                                    raise ValueError("Duplicate selected session member.")
                                if mapping[stem] != (name, member.name):
                                    raise ValueError("Current archive/member mapping differs from Step 9.")
                                source = archive.extractfile(member)
                                if source is None:
                                    raise ValueError("Cannot open selected member.")
                                with source:
                                    features, detail = summarize_recording(source, member.size, max_bytes)
                                recordings[stem] = features
                                row.update(detail)
                                row["status"] = "numeric_validated"
                            except DATA_ERRORS as error:
                                row["error"] = f"{type(error).__name__}: {error}"
                                failures.append(f"{name}/{member.name}: {row['error']}")
                            validation_rows.append(row)
                            if len(validation_rows) % 10 == 0 or row["status"] != "numeric_validated":
                                log(f"  Selected members inspected: {len(validation_rows)}; validated: {len(recordings)}; latest: {row['status']}")
                    archive_row["scan_status"] = "completed"
                except (tarfile.TarError, *DATA_ERRORS) as error:
                    archive_row["scan_status"] = "failed"
                    archive_row["error"] = f"{type(error).__name__}: {error}"
                while hashed.read(HASH_CHUNK_BYTES):
                    pass
                archive_row["actual_sha256"] = hashed.digest.hexdigest()
                archive_row["bytes_read"] = hashed.bytes_read
            after = path.stat()
            unchanged = (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
            archive_row["checksum_status"] = "match" if unchanged and hashed.bytes_read == after.st_size and (
                archive_row["actual_sha256"] == expected[name]
            ) else "mismatch_or_changed"
        except (OSError, EOFError, ValueError) as error:
            archive_row["scan_status"] = "failed"
            archive_row["error"] = f"{type(error).__name__}: {error}"
        if archive_row["scan_status"] != "completed" or archive_row["checksum_status"] != "match":
            failures.append(f"{name}: scan={archive_row['scan_status']}, checksum={archive_row['checksum_status']}, {archive_row['error']}")
        archive_rows.append(archive_row)
        log(f"[{archive_index:02d}/19] scan={archive_row['scan_status']}; SHA256={archive_row['checksum_status']}; selected={archive_row['selected_members']}")
    for stem in sessions:
        if matches[stem] != 1 or stem not in recordings:
            failures.append(f"{stem}: matches={matches[stem]}, validated={stem in recordings}")
    return recordings, validation_rows, archive_rows, matches, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "data/raw/audio_features")
    parser.add_argument("--metadata-dir", type=Path, default=ROOT / "data/raw/asd_feat_metadata")
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/visual_baseline_18m.csv")
    parser.add_argument("--folds", type=Path, default=ROOT / "data/results/visual_baseline_18m_v2/fold_assignments.csv")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/audits/audio_18m_step9_checksums_20261116/official_SHA256SUMS")
    parser.add_argument("--expected-manifest-md5", default=MANIFEST_MD5)
    parser.add_argument("--step9-coverage", type=Path, default=ROOT / "data/audits/audio_18m_step9_archives_20261116/session_coverage.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/audio_baseline_18m_v1")
    parser.add_argument("--audit-dir", type=Path, default=ROOT / "data/audits/audio_18m_step10_20261116")
    parser.add_argument("--max-member-mib", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.max_member_mib <= 512:
        parser.error("--max-member-mib must be between 1 and 512.")
    started = time.monotonic()
    try:
        audit_path = ROOT / "src/09_audit_audio_features.py"
        checksum_path = ROOT / "src/09_verify_audio_checksums.py"
        audit = load_module(audit_path, "audio_cohort")
        checksum = load_module(checksum_path, "audio_checksums")
        children, sessions, paths, schemas = audit.load_cohort(args.features, args.folds, args.metadata_dir)
        paths.update({"step9_coverage": args.step9_coverage, "official_manifest": args.manifest,
                      "cohort_helper": audit_path, "checksum_helper": checksum_path, "script": Path(__file__),
                      "feature_protocol": ROOT / "docs/STEP10_AUDIO_FEATURE_PROTOCOL.md"})
        output_dir, audit_dir = args.output_dir.resolve(), args.audit_dir.resolve()
        if output_dir == audit_dir or output_dir in audit_dir.parents or audit_dir in output_dir.parents:
            raise ValueError("Feature and audit directories must be separate and non-nested.")
        for destination in (output_dir, audit_dir):
            audit.validate_output(destination, paths.values(), args.audio_dir)
        provenance = {name: audit.file_provenance(path) for name, path in paths.items()}
        audit_dir.mkdir(parents=True, exist_ok=True)
        with (audit_dir / "run.log").open("x", encoding="utf-8") as log_file:
            def log(message):
                line = f"[{time.monotonic() - started:.1f}s] {message}"
                print(line, flush=True)
                log_file.write(line + "\n")
                log_file.flush()
            failures, recordings, validation_rows, archive_rows, matches = [], {}, [], [], Counter()
            try:
                if checksum.digest_file(args.manifest, "md5") != args.expected_manifest_md5.lower():
                    raise ValueError("Checksum manifest does not match the expected official MD5.")
                expected = checksum.parse_manifest(args.manifest)
                mapping = load_step9_mapping(args.step9_coverage, sessions, audit, args.audio_dir)
                recordings, validation_rows, archive_rows, matches, failures = scan_archives(
                    args.audio_dir, expected, sessions, mapping, audit, args.max_member_mib * 1024 * 1024, log
                )
                child_rows = aggregate_children(children, sessions, recordings) if not failures else []
            except (KeyError, tarfile.TarError, *DATA_ERRORS) as error:
                failures.append(f"Run failed: {type(error).__name__}: {error}")
                child_rows = []
            success = not failures
            coverage = []
            for child, info in sorted(children.items()):
                stems = [stem for stem, session in sessions.items() if session["sub_id"] == child]
                coverage.append({"sub_id": child, "fold": info["fold"], "asd_36": info["asd_36"],
                                 "listed_sessions": len(stems), "validated_sessions": sum(stem in recordings for stem in stems),
                                 "duplicate_sessions": sum(matches[stem] > 1 for stem in stems),
                                 "features_published": success, "acoustic_quality": "not_assessed"})
            specification = {
                "version": "audio_baseline_18m_v1", "predictors": FEATURES,
                "groups_zero_based_inclusive": [[0, 27], [28, 55], [56, 83], [84, 111]],
                "per_time_column": "Arithmetic mean of 28 stored numeric values; Python float64 accumulation.",
                "per_recording": "Temporal median and IQR for each of four group means; all T columns retained.",
                "quantile": "Linear interpolation at (n-1)*p, p=0.25,0.5,0.75; IQR=q75-q25.",
                "per_child": "Equal-weight arithmetic mean of each recording summary; no duration weighting.",
                "transformations": "No additional logarithm, normalization, scaling, imputation or learned selection.",
                "not_predictors": ["sub_id", "asd_36", "fold", "session_count", "length", "validation statistics"],
                "interpretation": "Fixed stored-scale mel-row-group summaries; not physical bands, quality or behavior labels.",
                "validation_policy": "All predefined sessions unique, checksum-matched, finite and shape-valid; otherwise publish no features.",
            }
            limitations = [
                "Finite stored-scale values do not establish acoustic quality, speaker identity, silence or behavioral absence.",
                "Scale/units, recording alignment and behavior-specific observation/annotation completeness remain unverified.",
                "Fixed mel-index groups are a compact pilot representation, not validated physical frequency bands.",
                "Only the predefined metadata sessions are included; additional archive recordings are excluded.",
                "No features are fitted using any children; model preprocessing and tuning belong inside training folds in Step 11.",
                "No outcome model was trained and no predictive or clinical benefit is established.",
            ]
            audit.write_csv(audit_dir / "recording_validation.csv", VALIDATION_FIELDS, validation_rows)
            audit.write_csv(audit_dir / "archive_validation.csv", ARCHIVE_FIELDS, archive_rows)
            audit.write_csv(audit_dir / "child_coverage.csv", coverage[0].keys(), coverage)
            if success:
                output_dir.mkdir(parents=True, exist_ok=True)
                recording_rows = [{"full_session_stem": stem, "sub_id": sessions[stem]["sub_id"], **recordings[stem]}
                                  for stem in sorted(sessions)]
                audit.write_csv(output_dir / "recording_features.csv", ("full_session_stem", "sub_id", *FEATURES), recording_rows)
                audit.write_csv(output_dir / "child_features.csv", ("sub_id", "asd_36", *FEATURES), child_rows)
                with (output_dir / "feature_spec.json").open("x", encoding="utf-8") as destination:
                    json.dump(specification, destination, indent=2, allow_nan=False)
                    destination.write("\n")
            metadata = {
                "completed_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - started,
                "command": [sys.executable, *sys.argv], "python_version": sys.version, "platform": platform.platform(),
                "working_directory": str(Path.cwd()), "status": "complete" if success else "failed_no_features_published",
                "inputs": provenance, "input_csv_columns": schemas, "feature_specification": specification,
                "child_count": len(children), "session_count": len(sessions), "validated_recordings": len(recordings),
                "archive_sha256_matches": sum(row["checksum_status"] == "match" for row in archive_rows),
                "excluded_18m_members": sum(row["excluded_18m_members"] for row in archive_rows),
                "finite_values": sum(row.get("finite_count", 0) for row in validation_rows),
                "max_member_bytes": args.max_member_mib * 1024 * 1024, "header_limit_bytes": HEADER_LIMIT,
                "numeric_buffer": "One decoded row plus one temporal group vector; in-place temporal sorting.",
                "compressed_hash_drain_chunk_bytes": HASH_CHUNK_BYTES, "randomness": "none",
                "expected_manifest_md5": args.expected_manifest_md5, "failures": failures, "limitations": limitations,
            }
            with (audit_dir / "run_metadata.json").open("x", encoding="utf-8") as destination:
                json.dump(metadata, destination, indent=2, allow_nan=False)
                destination.write("\n")
            lines = ["ASD-FEAT Step 10 audio feature audit", f"Status: {metadata['status']}",
                     f"Children: {len(children)}; predefined sessions: {len(sessions)}; validated recordings: {len(recordings)}",
                     f"Archive SHA256 matches: {metadata['archive_sha256_matches']}/19",
                     f"Excluded additional 18-month archive members: {metadata['excluded_18m_members']}",
                     f"Finite numeric values validated: {metadata['finite_values']}",
                     f"Published predictors per child: {len(FEATURES) if success else 0}",
                     f"Feature output directory: {output_dir}", "", "Limitations:",
                     *(f"- {item}" for item in limitations), "", "Failures:", *(f"- {item}" for item in failures)]
            with (audit_dir / "audit.txt").open("x", encoding="utf-8") as destination:
                destination.write("\n".join(lines) + "\n")
            log(f"Completed: {metadata['status']}; audit: {audit_dir}")
            return 0 if success else 2
    except (OSError, ValueError, UnicodeError, csv.Error) as error:
        print(f"Audio feature build failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
