"""Audit local 18-month audio archive availability without extracting or modeling.

Start with --inventory-only. Missing local files do not establish that source
recordings or behaviors are absent. Full mode lists tar members sequentially;
bounded header previews establish serialization clues, never usable audio.
All outputs go to a new/empty directory. Source data are opened read-only.
"""

import argparse
import ast
import csv
import hashlib
import json
import platform
import shutil
import struct
import sys
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EXPECTED_ARCHIVES = tuple(f"audio_features.part{i:02d}.tar.gz" for i in range(1, 20))
RELEASE_URL = "https://zenodo.org/records/22261227"
RELEASE_README_URL = "https://zenodo.org/records/22261227/files/README.md?download=1"
HEADER_LIMIT = 8192
ARCHIVE_FIELDS = (
    "archive_name", "expected_release_part", "local_status", "local_match_count",
    "path", "bytes", "scan_status", "member_count", "scan_error",
)
MEMBER_FIELDS = (
    "archive_path", "member_index", "member_name", "member_type", "bytes",
    "extension", "full_stem", "candidate_session_stem", "preview_evidence",
    "npy_shape_json", "npy_dtype_json", "npy_fortran_order", "preview_note",
)
SESSION_FIELDS = (
    "sub_id", "fold", "visit", "metadata_filename", "full_session_stem",
    "local_coverage_status", "nonempty_member_matches", "empty_member_matches",
    "matching_members_json", "archive_scan_complete", "audio_usability",
)
CHILD_FIELDS = (
    "sub_id", "fold", "asd_36", "listed_18m_sessions",
    "sessions_with_unique_member", "sessions_with_ambiguous_members",
    "sessions_with_no_nonempty_match", "local_coverage_status", "audio_usability",
)


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)):
            raise ValueError(f"Duplicate CSV column names: {path}")
        if not set(required).issubset(columns):
            raise ValueError(f"Missing columns in {path}: {sorted(set(required) - set(columns))}")
        rows = []
        for number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row {number}: {path}")
            rows.append({key: value.strip() for key, value in row.items()})
    return rows, columns


def unique_by_id(rows, name):
    result = {}
    for row in rows:
        child = row["sub_id"]
        if not child or child in result:
            raise ValueError(f"Blank or duplicate child ID in {name}: {child!r}")
        result[child] = row
    return result


def full_stem(filename):
    return PurePosixPath(filename.replace("\\", "/")).stem


def load_cohort(feature_path, fold_path, metadata_dir):
    """Use saved child IDs and folds; validate the original eligibility rules."""
    paths = {
        "features": feature_path,
        "folds": fold_path,
        "subjects": metadata_dir / "labels" / "subject_labels.csv",
        "sessions": metadata_dir / "labels" / "session_labels.csv",
    }
    requirements = {
        "features": {"sub_id", "asd_36"},
        "folds": {"sub_id", "fold", "asd_36"},
        "subjects": {"sub_id", "visit", "asd_36"},
        "sessions": {"sub_id", "visit", "filename"},
    }
    tables, schemas = {}, {}
    for name, path in paths.items():
        tables[name], schemas[name] = read_csv(path, requirements[name])
    features = unique_by_id(tables["features"], "feature table")
    folds = unique_by_id(tables["folds"], "saved folds")
    if not features or set(features) != set(folds):
        raise ValueError("Feature and saved-fold child IDs must be nonempty and identical.")
    outcomes = defaultdict(set)
    subject18 = set()
    for row in tables["subjects"]:
        if row["sub_id"]:
            if row["visit"] == "18":
                subject18.add(row["sub_id"])
            if row["asd_36"]:
                outcomes[row["sub_id"]].add(row["asd_36"])
    session18 = {row["sub_id"] for row in tables["sessions"] if row["visit"] == "18"}
    eligible = {
        child for child in subject18 & session18
        if outcomes[child] in ({"ASD"}, {"Not ASD"})
    }
    if set(features) != eligible:
        raise ValueError("Saved feature cohort differs from eligible raw metadata children.")
    children = {}
    for child, feature in sorted(features.items()):
        label = feature["asd_36"]
        if label not in ("ASD", "Not ASD") or outcomes[child] != {label}:
            raise ValueError(f"Outcome disagreement for {child}.")
        fold_row = folds[child]
        if fold_row["asd_36"] != str(int(label == "ASD")):
            raise ValueError(f"Saved-fold target disagrees for {child}.")
        if fold_row["fold"] not in {"1", "2", "3", "4", "5"}:
            raise ValueError(f"Invalid saved fold for {child}: {fold_row['fold']!r}")
        children[child] = {"sub_id": child, "fold": int(fold_row["fold"]), "asd_36": label}
    if {row["fold"] for row in children.values()} != {1, 2, 3, 4, 5}:
        raise ValueError("Saved assignments must contain all five original folds.")
    sessions = {}
    for row in tables["sessions"]:
        if row["visit"] != "18" or row["sub_id"] not in children:
            continue
        if not row["filename"]:
            raise ValueError("Eligible 18-month session has a blank filename.")
        stem = full_stem(row["filename"])
        expected_prefix = f"{row['sub_id']}_18_"
        if not stem.startswith(expected_prefix) or not stem[len(expected_prefix):].strip():
            raise ValueError(
                f"Session filename does not agree with child, visit and partner: {row['filename']!r}"
            )
        if stem in sessions:
            raise ValueError(f"Duplicate or cross-child session stem in metadata: {stem}")
        sessions[stem] = {
            "sub_id": row["sub_id"], "fold": children[row["sub_id"]]["fold"],
            "visit": "18", "metadata_filename": row["filename"], "full_session_stem": stem,
        }
    return children, dict(sorted(sessions.items())), paths, schemas


def inventory_archives(audio_dir):
    found = defaultdict(list)
    for path in sorted(audio_dir.rglob("audio_features*.tar.gz")):
        if path.is_file():
            found[path.name].append(path.resolve())
    rows = []
    names = [*EXPECTED_ARCHIVES, *sorted(set(found) - set(EXPECTED_ARCHIVES))]
    for name in names:
        paths = found[name]
        for path in paths or [None]:
            rows.append({
                "archive_name": name, "expected_release_part": name in EXPECTED_ARCHIVES,
                "local_status": "missing_local" if path is None else (
                    "duplicate_local_name" if len(paths) > 1 else "present"
                ),
                "local_match_count": len(paths), "path": str(path) if path else "",
                "bytes": path.stat().st_size if path else "", "scan_status": "not_scanned",
                "member_count": 0, "scan_error": "",
            })
    return rows


def preview_header(source):
    """Read at most 8 KiB; never deserialize pickle or load a numeric array."""
    prefix = source.read(HEADER_LIMIT)
    result = {
        "preview_evidence": "unknown_serialization", "npy_shape_json": "",
        "npy_dtype_json": "", "npy_fortran_order": "", "preview_note": "",
    }
    if prefix.startswith(b"\x93NUMPY"):
        result["preview_evidence"] = "npy_magic"
        try:
            version = tuple(prefix[6:8])
            if version == (1, 0):
                offset, length = 10, struct.unpack("<H", prefix[8:10])[0]
                encoding = "latin1"
            elif version in ((2, 0), (3, 0)):
                offset, length = 12, struct.unpack("<I", prefix[8:12])[0]
                encoding = "utf-8" if version == (3, 0) else "latin1"
            else:
                raise ValueError(f"unsupported NPY version {version}")
            if not 0 < length <= HEADER_LIMIT - offset or len(prefix) < offset + length:
                raise ValueError("header exceeds preview bound or is truncated")
            tree = ast.parse(prefix[offset:offset + length].decode(encoding).strip(), mode="eval")
            # Bound syntactic complexity before evaluating literal metadata.
            if sum(1 for _ in ast.walk(tree)) > 256:
                raise ValueError("header exceeds AST complexity limit")
            header = ast.literal_eval(tree)
            if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
                raise ValueError("unexpected NPY header dictionary")
            shape = header["shape"]
            if not isinstance(shape, tuple) or len(shape) > 32 or any(
                type(size) is not int or size < 0 for size in shape
            ):
                raise ValueError("invalid NPY shape")
            if type(header["fortran_order"]) is not bool:
                raise ValueError("invalid NPY order flag")
            if not isinstance(header["descr"], (str, list)):
                raise ValueError("invalid NPY dtype descriptor")
            result.update({
                "preview_evidence": "npy_header_only",
                "npy_shape_json": json.dumps(shape),
                "npy_dtype_json": json.dumps(header["descr"]),
                "npy_fortran_order": str(header["fortran_order"]),
                "preview_note": "Payload, finite values, units and usability were not validated.",
            })
        except (ValueError, SyntaxError, TypeError, UnicodeError, struct.error, RecursionError) as error:
            result["preview_note"] = f"NPY header not validated: {error}"
    elif prefix.startswith(b"PK\x03\x04"):
        result["preview_evidence"] = "zip_magic_not_decoded"
    elif prefix.startswith(b"\x89HDF\r\n\x1a\n"):
        result["preview_evidence"] = "hdf5_magic_not_decoded"
    elif prefix.startswith(b"RIFF") and prefix[8:12] == b"WAVE":
        result["preview_evidence"] = "riff_wave_magic_not_decoded"
    elif len(prefix) >= 2 and prefix[0] == 0x80 and prefix[1] <= 5:
        result["preview_evidence"] = "possible_pickle_not_loaded"
    return result


def scan_archives(inventory, sessions, output_dir, preview_limit):
    matches, empty_matches = defaultdict(list), Counter()
    preview_count = 0
    with (output_dir / "members.csv").open("x", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=MEMBER_FIELDS)
        writer.writeheader()
        for record in inventory:
            if not record["path"]:
                continue
            print(f"Streaming archive: {record['path']}", flush=True)
            record["scan_status"] = "scanning"
            try:
                with tarfile.open(record["path"], mode="r|gz") as archive:
                    for index, member in enumerate(archive, 1):
                        record["member_count"] = index
                        path = PurePosixPath(member.name.replace("\\", "/"))
                        stem = path.stem
                        candidate = stem in sessions and member.isfile()
                        row = {
                            "archive_path": record["path"], "member_index": index,
                            "member_name": member.name, "bytes": member.size,
                            "member_type": "file" if member.isfile() else (
                                "directory" if member.isdir() else "link_or_other"
                            ),
                            "extension": path.suffix, "full_stem": stem,
                            "candidate_session_stem": stem if candidate else "",
                            "preview_evidence": "not_previewed",
                        }
                        if candidate:
                            if member.size == 0:
                                empty_matches[stem] += 1
                            else:
                                matches[stem].append({"archive": record["path"], "member": member.name})
                                if preview_count < preview_limit:
                                    source = archive.extractfile(member)
                                    if source is None:
                                        raise OSError(f"Could not read member: {member.name}")
                                    with source:
                                        row.update(preview_header(source))
                                    preview_count += 1
                        writer.writerow(row)
                record["scan_status"] = "tar_iteration_completed"
            except (OSError, EOFError, tarfile.TarError, ValueError) as error:
                record["scan_status"] = "scan_failed"
                record["scan_error"] = f"{type(error).__name__}: {error}"
                print(f"Archive scan failed: {record['scan_error']}", file=sys.stderr, flush=True)
    return matches, empty_matches, preview_count


def build_coverage(children, sessions, inventory, matches, empty_matches, inventory_only):
    expected = [row for row in inventory if row["expected_release_part"]]
    complete = not inventory_only and all(
        row["local_match_count"] == 1 and row["scan_status"] == "tar_iteration_completed"
        for row in expected
    ) and all(row["scan_status"] == "tar_iteration_completed" for row in inventory if row["path"])
    no_local = not any(row["path"] for row in inventory)
    session_rows, by_child = [], defaultdict(list)
    for stem, session in sessions.items():
        count = len(matches.get(stem, []))
        if count > 1:
            status = "ambiguous_member_matches"
        elif count == 1:
            status = "matched_member_unvalidated"
        elif no_local:
            status = "unknown_missing_local_archives"
        elif inventory_only:
            status = "not_audited_inventory_only"
        elif complete:
            status = "not_found_in_scanned_archives"
        else:
            status = "unknown_incomplete_local_archive_scan"
        row = dict(session, local_coverage_status=status, nonempty_member_matches=count,
                   empty_member_matches=empty_matches[stem],
                   matching_members_json=json.dumps(matches.get(stem, []), ensure_ascii=True),
                   archive_scan_complete=complete, audio_usability="not_assessed")
        session_rows.append(row)
        by_child[session["sub_id"]].append(row)
    child_rows = []
    for child, info in children.items():
        rows = by_child[child]
        unique = sum(row["nonempty_member_matches"] == 1 for row in rows)
        ambiguous = sum(row["nonempty_member_matches"] > 1 for row in rows)
        if ambiguous:
            status = "has_ambiguous_member_matches"
        elif unique:
            status = "has_matched_members_usability_unvalidated"
        else:
            status = rows[0]["local_coverage_status"]
        child_rows.append(dict(info, listed_18m_sessions=len(rows),
                               sessions_with_unique_member=unique,
                               sessions_with_ambiguous_members=ambiguous,
                               sessions_with_no_nonempty_match=len(rows) - unique - ambiguous,
                               local_coverage_status=status, audio_usability="not_assessed"))
    return session_rows, child_rows, complete


def file_provenance(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_output(output_dir, input_paths, audio_dir):
    for protected in (RAW.resolve(), audio_dir.resolve()):
        if output_dir == protected or protected in output_dir.parents:
            raise ValueError(f"Output directory must be outside source-data directory: {protected}")
    for path in input_paths:
        resolved = path.resolve()
        if output_dir == resolved or output_dir in resolved.parents:
            raise ValueError(f"Output directory would contain an input: {resolved}")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"Output directory must be new or empty; refusing overwrite: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=RAW)
    parser.add_argument("--metadata-dir", type=Path, default=RAW / "asd_feat_metadata")
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/visual_baseline_18m.csv")
    parser.add_argument("--folds", type=Path,
                        default=ROOT / "data/results/visual_baseline_18m_v2/fold_assignments.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/audits/audio_18m_step9")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--preview-limit", type=int, default=6,
                        help="Maximum matched members with bounded header previews (default: 6).")
    args = parser.parse_args()
    if not 0 <= args.preview_limit <= 100:
        parser.error("--preview-limit must be between 0 and 100.")
    try:
        if not args.audio_dir.is_dir():
            raise ValueError(f"Audio search directory does not exist: {args.audio_dir}")
        output_dir = args.output_dir.resolve()
        children, sessions, paths, schemas = load_cohort(args.features, args.folds, args.metadata_dir)
        validate_output(output_dir, [*paths.values(), Path(__file__)], args.audio_dir)
        inventory = inventory_archives(args.audio_dir)
        provenance = {name: file_provenance(path) for name, path in paths.items()}
        provenance["script"] = file_provenance(Path(__file__))
        output_dir.mkdir(parents=True, exist_ok=True)
        matches, empty_matches, previews = defaultdict(list), Counter(), 0
        if not args.inventory_only:
            matches, empty_matches, previews = scan_archives(
                inventory, sessions, output_dir, args.preview_limit
            )
        session_rows, child_rows, complete = build_coverage(
            children, sessions, inventory, matches, empty_matches, args.inventory_only
        )
        missing = sum(row["local_status"] == "missing_local" for row in inventory)
        present = sum(bool(row["path"]) for row in inventory)
        failed = sum(row["scan_status"] == "scan_failed" for row in inventory)
        counts = Counter(row["local_coverage_status"] for row in session_rows)
        limitations = [
            "Missing local archives are not evidence of missing source recordings or behavioral absence.",
            "A matching member is unvalidated; serialization headers do not establish finite values or usable audio.",
            "Matching uses the exact complete filename stem, including interaction partner; no fuzzy mapping.",
            "Unique-member counts refer only to scanned local archives; absent or unscanned parts could contain further matches.",
            "No behavior labels, energy thresholds or silence measures define availability or quality.",
            "No independent audio quality assessment, behavioral observability or annotation completeness was established.",
            "Archive checksums were not computed or compared with the release; tar iteration is not full payload validation.",
            "No audio feature extraction, array/pickle deserialization, model training or raw-data writes were performed.",
        ]
        warnings = []
        if len(children) != 106 or len(sessions) != 270:
            warnings.append("Cohort counts differ from the documented 106 children / 270 sessions; review provenance.")
        lines = [
            "ASD-FEAT Step 9: local 18-month audio inventory and coverage audit",
            f"Mode: {'inventory_only' if args.inventory_only else 'streaming_member_audit'}",
            f"Release source: {RELEASE_URL}",
            f"Release README: {RELEASE_README_URL}",
            "Documentation expectation: 19 audio parts; nominal mel shape (112, T).",
            "Actual serialization, dimensions, finite-value coverage and quality remain unverified by inventory.",
            f"Children: {len(children)}; ASD: {sum(row['asd_36'] == 'ASD' for row in child_rows)}",
            f"Listed distinct 18-month sessions: {len(sessions)}",
            f"Expected release parts: {len(EXPECTED_ARCHIVES)}",
            f"Local archive files found: {present}; expected parts missing locally: {missing}",
            f"Failed archive scans: {failed}; all expected parts uniquely scanned: {complete}",
            f"Bounded member header previews: {previews}",
            "", "Session coverage statuses:",
            *(f"  {name}: {count}" for name, count in sorted(counts.items())),
            "", "Limitations:", *(f"- {item}" for item in limitations),
            "", "Next step: resolve local archive availability and verify formats/coverage before feature extraction.",
            *(f"WARNING: {warning}" for warning in warnings),
        ]
        report = "\n".join(lines) + "\n"
        metadata = {
            "audit_version": 1, "completed_utc": datetime.now(timezone.utc).isoformat(),
            "command": [sys.executable, *sys.argv], "python_version": sys.version,
            "platform": platform.platform(), "working_directory": str(Path.cwd()),
            "mode": "inventory_only" if args.inventory_only else "streaming_member_audit",
            "audio_search_directory": str(args.audio_dir.resolve()), "output_directory": str(output_dir),
            "inputs": provenance, "input_csv_columns": schemas,
            "expected_archive_names": EXPECTED_ARCHIVES, "expected_archive_source": RELEASE_URL,
            "release_readme_source": RELEASE_README_URL,
            "documented_representation_expectation": "Mel-spectrogram, nominal (112, T); not locally validated.",
            "expected_archive_provenance": "Names from project handoff; no live release query in this script.",
            "archive_checksum_verification": "not_performed", "randomness": "none",
            "child_count": len(children), "session_count": len(sessions),
            "fold_counts": dict(sorted(Counter(row["fold"] for row in child_rows).items())),
            "all_expected_parts_uniquely_scanned": complete, "failed_archive_scans": failed,
            "session_status_counts": dict(sorted(counts.items())),
            "preview_byte_limit_per_member": HEADER_LIMIT, "preview_member_limit": args.preview_limit,
            "header_previews_performed": previews,
            "output_disk_free_bytes": shutil.disk_usage(output_dir).free,
            "limitations": limitations, "warnings": warnings,
        }
        write_csv(output_dir / "archive_inventory.csv", ARCHIVE_FIELDS, inventory)
        write_csv(output_dir / "session_coverage.csv", SESSION_FIELDS, session_rows)
        write_csv(output_dir / "child_coverage.csv", CHILD_FIELDS, child_rows)
        with (output_dir / "audit.txt").open("x", encoding="utf-8") as destination:
            destination.write(report)
        with (output_dir / "run_metadata.json").open("x", encoding="utf-8") as destination:
            json.dump(metadata, destination, indent=2, ensure_ascii=True)
            destination.write("\n")
        print(report, end="")
        print(f"Audit outputs: {output_dir}")
        return 2 if failed else 0
    except (OSError, ValueError, UnicodeError, csv.Error) as error:
        print(f"Audio audit failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
