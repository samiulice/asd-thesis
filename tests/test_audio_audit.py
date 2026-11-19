"""Standard-library regression tests for the Step 9 audio audit.

Run from the repository root:
    python -B -m unittest discover -s tests -p test_audio_audit.py -v

All synthetic inputs and outputs are confined to a temporary directory under
data/audits. No real archive is opened and no existing analysis result is changed.
"""

import csv
import hashlib
import importlib.util
import io
import json
import pickle
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDITS = ROOT / "data" / "audits"
SCRIPT = ROOT / "src" / "09_audit_audio_features.py"
SPEC = importlib.util.spec_from_file_location("step9_under_test", SCRIPT)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def npy_header(header):
    encoded = (repr(header) + "\n").encode("latin1")
    return b"\x93NUMPY" + bytes((1, 0)) + struct.pack("<H", len(encoded)) + encoded


def write_tar(path, members):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in members:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


class AudioAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            prefix="step9_validation_tmp_", dir=AUDITS
        )
        self.base = Path(self.temporary.name).resolve()
        self.assertEqual(self.base.parent, AUDITS.resolve())
        self.metadata = self.base / "metadata"
        self.audio = self.base / "audio"
        self.audio.mkdir()
        self.features = self.base / "features.csv"
        self.folds = self.base / "folds.csv"
        self.feature_rows, self.fold_rows, self.subjects, self.sessions = [], [], [], []
        for index in range(10):
            child = f"sub-test{index:02d}"
            label = "ASD" if index % 2 else "Not ASD"
            self.feature_rows.append({"sub_id": child, "asd_36": label})
            self.fold_rows.append({
                "sub_id": child, "fold": index // 2 + 1,
                "asd_36": int(label == "ASD"),
            })
            self.subjects.append({"sub_id": child, "visit": 18, "asd_36": label})
            for partner in ("Examiner", "Parent1", "Parent2"):
                self.sessions.append({
                    "sub_id": child, "visit": 18,
                    "filename": f"{child}_18_{partner}.csv",
                })
        self.write_fixture_csvs()
        self.header = npy_header({
            "descr": "<f4", "fortran_order": False, "shape": (112, 7),
        })

    def tearDown(self):
        # Validate the exact recursive-cleanup target before tempfile removes it.
        self.assertEqual(self.base.parent, AUDITS.resolve())
        self.assertTrue(self.base.name.startswith("step9_validation_tmp_"))
        self.temporary.cleanup()

    def write_fixture_csvs(self):
        write_csv(self.features, ("sub_id", "asd_36"), self.feature_rows)
        write_csv(self.folds, ("sub_id", "fold", "asd_36"), self.fold_rows)
        write_csv(self.metadata / "labels/subject_labels.csv",
                  ("sub_id", "visit", "asd_36"), self.subjects)
        write_csv(self.metadata / "labels/session_labels.csv",
                  ("sub_id", "visit", "filename"), self.sessions)

    def run_audit(self, name, *, extra=(), code=0, audio=None, output=None):
        output = output or self.base / name
        command = [
            sys.executable, "-B", str(SCRIPT), "--audio-dir", str(audio or self.audio),
            "--metadata-dir", str(self.metadata), "--features", str(self.features),
            "--folds", str(self.folds), "--output-dir", str(output), *extra,
        ]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return output, result

    def test_missing_archives_remain_unknown(self):
        output, _ = self.run_audit("missing", extra=("--inventory-only",))
        self.assertEqual(len(read_csv(output / "archive_inventory.csv")), 19)
        rows = read_csv(output / "session_coverage.csv")
        self.assertEqual({row["local_coverage_status"] for row in rows},
                         {"unknown_missing_local_archives"})
        self.assertEqual({row["audio_usability"] for row in rows}, {"not_assessed"})
        self.assertFalse((output / "members.csv").exists())

    def test_inventory_only_does_not_decode_archives(self):
        (self.audio / "audio_features.part01.tar.gz").write_bytes(b"not gzip")
        output, _ = self.run_audit("inventory", extra=("--inventory-only",))
        self.assertEqual(read_csv(output / "archive_inventory.csv")[0]["scan_status"],
                         "not_scanned")
        metadata = json.loads((output / "run_metadata.json").read_text())
        self.assertEqual(metadata["failed_archive_scans"], 0)

    def test_corrupt_archive_reports_uncertainty_and_failure(self):
        (self.audio / "audio_features.part01.tar.gz").write_bytes(b"not gzip")
        output, _ = self.run_audit("corrupt", code=2)
        self.assertEqual(read_csv(output / "archive_inventory.csv")[0]["scan_status"],
                         "scan_failed")
        self.assertEqual(
            {r["local_coverage_status"] for r in read_csv(output / "session_coverage.csv")},
            {"unknown_incomplete_local_archive_scan"},
        )

    def test_exact_stems_empty_and_duplicate_members(self):
        archive = self.audio / "audio_features.part01.tar.gz"
        write_tar(archive, [
            ("nested/sub-test00_18_Parent1.npy", self.header),
            ("nested/sub-test00_18_Parent.npy", self.header),
            ("sub-test00_18_Parent2.npy", b""),
            ("sub-test00_36_Examiner.npy", self.header),
            ("sub-test01_18_Examiner.npy", self.header),
            ("again/sub-test01_18_Examiner.npy", self.header),
        ])
        inputs = [archive, self.features, self.folds,
                  *self.metadata.joinpath("labels").glob("*.csv")]
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        output, _ = self.run_audit("exact")
        rows = {r["full_session_stem"]: r
                for r in read_csv(output / "session_coverage.csv")}
        self.assertEqual(rows["sub-test00_18_Parent1"]["local_coverage_status"],
                         "matched_member_unvalidated")
        self.assertEqual(rows["sub-test00_18_Parent2"]["empty_member_matches"], "1")
        self.assertEqual(rows["sub-test00_18_Parent2"]["nonempty_member_matches"], "0")
        self.assertEqual(rows["sub-test00_18_Examiner"]["nonempty_member_matches"], "0")
        self.assertEqual(rows["sub-test01_18_Examiner"]["local_coverage_status"],
                         "ambiguous_member_matches")
        previews = [r for r in read_csv(output / "members.csv") if r["npy_shape_json"]]
        self.assertTrue(previews)
        self.assertTrue(all(json.loads(r["npy_shape_json"]) == [112, 7] for r in previews))
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})

    def test_duplicate_archive_names_preserve_ambiguity(self):
        for directory in (self.audio, self.audio / "copy"):
            write_tar(directory / "audio_features.part01.tar.gz",
                      [("sub-test00_18_Parent1.npy", self.header)])
        output, _ = self.run_audit("duplicates")
        inventory = read_csv(output / "archive_inventory.csv")
        self.assertEqual(sum(r["local_status"] == "duplicate_local_name" for r in inventory), 2)
        rows = {r["full_session_stem"]: r
                for r in read_csv(output / "session_coverage.csv")}
        self.assertEqual(rows["sub-test00_18_Parent1"]["local_coverage_status"],
                         "ambiguous_member_matches")
        self.assertFalse(json.loads((output / "run_metadata.json").read_text())[
            "all_expected_parts_uniquely_scanned"])

    def test_complete_scan_can_report_not_found(self):
        for name in AUDIT.EXPECTED_ARCHIVES:
            write_tar(self.audio / name, [])
        output, _ = self.run_audit("complete")
        self.assertEqual(
            {r["local_coverage_status"] for r in read_csv(output / "session_coverage.csv")},
            {"not_found_in_scanned_archives"},
        )
        self.assertTrue(json.loads((output / "run_metadata.json").read_text())[
            "all_expected_parts_uniquely_scanned"])

    def test_existing_outputs_are_not_overwritten(self):
        output = self.base / "existing"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("unchanged")
        _, result = self.run_audit("overwrite", output=output, code=1)
        self.assertIn("refusing overwrite", result.stderr)
        self.assertEqual(sentinel.read_text(), "unchanged")

    def test_raw_and_audio_output_paths_are_rejected(self):
        for output in (ROOT / "data/raw" / self.base.name, self.audio / "new_output"):
            with self.subTest(output=output):
                self.assertFalse(output.exists())
                _, result = self.run_audit("protected", output=output, code=1)
                self.assertIn("outside source-data", result.stderr)
                self.assertFalse(output.exists())

    def test_invalid_cohort_and_fold_inputs_fail_before_writing(self):
        original = [dict(row) for row in self.fold_rows]
        invalid_sets = []
        mismatch = [dict(row) for row in original]
        mismatch[0]["asd_36"] = 1
        invalid_sets.append(("target", mismatch, "Saved-fold target disagrees"))
        invalid_sets.append(("missing", original[:-1], "identical"))
        invalid_sets.append(("duplicate", original + [original[0]], "duplicate child ID"))
        badfold = [dict(row) for row in original]
        badfold[0]["fold"] = "1.5"
        invalid_sets.append(("fold", badfold, "Invalid saved fold"))
        for name, rows, message in invalid_sets:
            with self.subTest(case=name):
                write_csv(self.folds, ("sub_id", "fold", "asd_36"), rows)
                output, result = self.run_audit(name, code=1)
                self.assertIn(message, result.stderr)
                self.assertFalse(output.exists())
        self.write_fixture_csvs()
        write_csv(self.features, ("sub_id", "asd_36"), self.feature_rows[:-1])
        output, result = self.run_audit("cohort", code=1)
        self.assertIn("identical", result.stderr)
        self.assertFalse(output.exists())

    def test_session_filename_must_agree_with_child_visit_and_partner(self):
        for index, filename in enumerate((
            "sub-test00_36_Examiner.csv", "sub-other_18_Examiner.csv", "sub-test00_18_.csv",
        )):
            with self.subTest(filename=filename):
                self.sessions[0]["filename"] = filename
                self.write_fixture_csvs()
                output, result = self.run_audit(f"bad_session_{index}", code=1)
                self.assertIn("does not agree with child, visit and partner", result.stderr)
                self.assertFalse(output.exists())

    def test_npy_header_and_pickle_payload_never_execute_code(self):
        marker = self.base / "must_not_be_created"
        expression = "__import__('pathlib').Path(" + repr(str(marker)) + ").write_text('unsafe')"
        malicious = ("{'descr': " + expression
                     + ", 'fortran_order': False, 'shape': (112, 1)}\n").encode()
        data = b"\x93NUMPY" + bytes((1, 0)) + struct.pack("<H", len(malicious)) + malicious
        self.assertEqual(AUDIT.preview_header(io.BytesIO(data))["preview_evidence"], "npy_magic")

        class Payload:
            def __reduce__(self):
                return eval, (expression,)

        result = AUDIT.preview_header(io.BytesIO(pickle.dumps(Payload(), protocol=4)))
        self.assertEqual(result["preview_evidence"], "possible_pickle_not_loaded")
        self.assertFalse(marker.exists())
        result = AUDIT.preview_header(io.BytesIO(npy_header({
            "descr": "|O", "fortran_order": False, "shape": (112, 7),
        })))
        self.assertEqual(result["preview_evidence"], "npy_header_only")
        self.assertIn("Payload", result["preview_note"])

    def test_header_reads_are_bounded(self):
        class BoundedReader:
            def read(reader, count):
                self.assertLessEqual(count, 8192)
                return b"unknown" * 100

        self.assertEqual(AUDIT.preview_header(BoundedReader())["preview_evidence"],
                         "unknown_serialization")
        data = b"\x93NUMPY" + bytes((1, 0)) + struct.pack("<H", 65535) + b"x"
        result = AUDIT.preview_header(io.BytesIO(data))
        self.assertEqual(result["preview_evidence"], "npy_magic")
        self.assertIn("bound", result["preview_note"])


if __name__ == "__main__":
    unittest.main()
