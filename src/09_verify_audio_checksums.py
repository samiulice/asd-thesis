"""Verify the 19 ASD-FEAT audio archives against the official SHA256SUMS.

Standard library only. Reads archives sequentially in bounded chunks; never
extracts or changes source files. Existing result files are never overwritten.
Download the small manifest separately and retain its exact original bytes.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


FILENAMES = tuple(f"audio_features.part{i:02d}.tar.gz" for i in range(1, 20))
CHUNK_BYTES = 8 * 1024 * 1024


def digest_file(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def parse_manifest(path):
    entries = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        match = re.fullmatch(r"([a-fA-F0-9]{64}) [ *](.+)", line)
        if not match:
            raise ValueError(f"Malformed manifest line {line_number}")
        checksum, filename = match.groups()
        if filename in entries:
            raise ValueError(f"Duplicate manifest entry: {filename}")
        entries[filename] = checksum.lower()
    missing = set(FILENAMES) - entries.keys()
    if missing:
        raise ValueError(f"Manifest omits expected audio archives: {sorted(missing)}")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--manifest-url", required=True)
    parser.add_argument("--expected-manifest-md5", required=True,
                        help="Manifest MD5 published by the official Zenodo record.")
    args = parser.parse_args()
    archive_dir = args.archive_dir.resolve(strict=True)
    manifest = args.manifest.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    if output_dir == archive_dir or archive_dir in output_dir.parents:
        raise ValueError("Output directory must be outside the source archive directory")
    if output_dir == raw_dir or raw_dir in output_dir.parents:
        raise ValueError("Output directory must be outside immutable data/raw")
    expected_manifest_md5 = args.expected_manifest_md5.lower()
    if not re.fullmatch(r"[a-f0-9]{32}", expected_manifest_md5):
        raise ValueError("Expected manifest MD5 must contain exactly 32 hex digits")
    manifest_md5 = digest_file(manifest, "md5")
    if manifest_md5 != expected_manifest_md5:
        raise ValueError("Downloaded checksum manifest does not match official MD5")
    expected = parse_manifest(manifest)
    result_names = ("checksums.csv", "run_metadata.json", "audit.txt")
    for name in result_names:
        if (output_dir / name).exists():
            raise FileExistsError(f"Refusing to overwrite {output_dir / name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    rows = []
    fields = ("filename", "bytes", "expected_sha256", "actual_sha256", "status", "error")
    with (output_dir / "checksums.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, filename in enumerate(FILENAMES, 1):
            source = archive_dir / filename
            row = dict(filename=filename, bytes=0, expected_sha256=expected[filename],
                       actual_sha256="", status="missing", error="")
            print(f"[{index:02d}/19] hashing {filename}", flush=True)
            try:
                before = source.stat()
                row["bytes"] = before.st_size
                row["actual_sha256"] = digest_file(source)
                after = source.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    row["status"] = "source_changed_during_hash"
                else:
                    row["status"] = "match" if row["actual_sha256"] == row["expected_sha256"] else "mismatch"
            except FileNotFoundError as error:
                row["error"] = str(error)
            except OSError as error:
                row["status"] = "read_error"
                row["error"] = str(error)
            rows.append(row)
            writer.writerow(row)
            stream.flush()
            print(f"[{index:02d}/19] {row['status']}: {row['actual_sha256']}", flush=True)
    matched = sum(row["status"] == "match" for row in rows)
    metadata = {
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "command_argv": [sys.executable, "-B", *sys.argv],
        "python_version": sys.version,
        "script_sha256": digest_file(Path(__file__).resolve()),
        "archive_dir": str(archive_dir),
        "manifest_path": str(manifest),
        "manifest_url": args.manifest_url,
        "manifest_md5": manifest_md5,
        "official_manifest_md5": expected_manifest_md5,
        "manifest_sha256": digest_file(manifest),
        "manifest_mtime_utc": datetime.fromtimestamp(manifest.stat().st_mtime, timezone.utc).isoformat(),
        "official_record": "https://zenodo.org/records/22261227",
        "expected_archives": len(FILENAMES),
        "matched_archives": matched,
        "total_bytes_read": sum(row["bytes"] for row in rows if row["actual_sha256"]),
        "chunk_bytes": CHUNK_BYTES,
        "random_seed": "not_applicable_deterministic_checksum",
        "scope": "Compressed-byte integrity only; no decoding, quality, coverage, or behavioral conclusions.",
    }
    with (output_dir / "run_metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    summary = (
        f"ASD-FEAT Step 9 audio checksum verification\n"
        f"Official record: {metadata['official_record']}\n"
        f"Official checksum source: {args.manifest_url}\n"
        f"Manifest MD5 matches Zenodo: {manifest_md5}\n"
        f"SHA256 matches: {matched}/{len(FILENAMES)}\n"
        f"Compressed bytes read: {metadata['total_bytes_read']}\n"
        f"Non-matching statuses: {[(row['filename'], row['status']) for row in rows if row['status'] != 'match']}\n"
        f"{metadata['scope']}\n"
        "Source archives were opened read-only; nothing was extracted.\n"
    )
    with (output_dir / "audit.txt").open("x", encoding="utf-8") as stream:
        stream.write(summary)
    print(summary, flush=True)
    return 0 if matched == len(FILENAMES) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
