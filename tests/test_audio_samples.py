"""Small synthetic tests for bounded NPY inspection; no real archive reads."""

import csv
import hashlib
import importlib.util
import io
import json
import math
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDITS = ROOT / "data/audits"
SCRIPT = ROOT / "src/09_inspect_audio_samples.py"
SPEC = importlib.util.spec_from_file_location("samples_under_test", SCRIPT)
SAMPLES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SAMPLES)
AUDIT = SAMPLES.load_audit_module(ROOT / "src/09_audit_audio_features.py")


def npy(values, *, dtype="<f4", shape=None, version=(1, 0), fortran=False):
    header = {"descr": dtype, "fortran_order": fortran,
              "shape": shape if shape is not None else (len(values),)}
    encoded = (repr(header) + "\n").encode("utf-8")
    size = struct.pack("<H" if version == (1, 0) else "<I", len(encoded))
    payload = b"".join(struct.pack(SAMPLES.FLOAT_DTYPES[dtype], value) for value in values)
    return b"\x93NUMPY" + bytes(version) + size + encoded + payload


def write_tar(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in members:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


class AudioSampleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="step9_sample_test_", dir=AUDITS)
        self.base = Path(self.temporary.name).resolve()

    def tearDown(self):
        self.assertEqual(self.base.parent, AUDITS.resolve())
        self.assertTrue(self.base.name.startswith("step9_sample_test_"))
        self.temporary.cleanup()

    def inspect(self, data, **kwargs):
        return SAMPLES.inspect_npy(io.BytesIO(data), len(data), **kwargs)

    def test_supported_endianness_precision_versions_and_hashes(self):
        for dtype in ("<f4", ">f4", "<f8", ">f8"):
            for version in ((1, 0), (2, 0), (3, 0)):
                with self.subTest(dtype=dtype, version=version):
                    data = npy([-2.5, 0.0, 3.25, 1.5], dtype=dtype,
                               shape=(2, 2), version=version, fortran=True)
                    result = self.inspect(data)
                    self.assertEqual(result["finite_count"], 4)
                    self.assertEqual(result["finite_negative_count"], 1)
                    self.assertEqual(result["zero_count"], 1)
                    self.assertEqual((result["finite_min"], result["finite_max"]), (-2.5, 3.25))
                    self.assertEqual(json.loads(result["shape_json"]), [2, 2])
                    self.assertEqual(result["member_sha256"], hashlib.sha256(data).hexdigest())
                    self.assertEqual(result["payload_bytes"], 4 * struct.calcsize(SAMPLES.FLOAT_DTYPES[dtype]))

    def test_nan_infinities_and_signed_zero_are_counted_without_quality_claims(self):
        result = self.inspect(npy([float("nan"), float("inf"), -float("inf"), -0.0, -2.0, 3.0]))
        self.assertEqual(result["array_cells"], 6)
        self.assertEqual(result["finite_count"], 3)
        self.assertEqual(result["nan_count"], 1)
        self.assertEqual(result["positive_inf_count"], 1)
        self.assertEqual(result["negative_inf_count"], 1)
        self.assertEqual(result["finite_negative_count"], 1)
        self.assertEqual(result["zero_count"], 1)
        self.assertEqual((result["finite_min"], result["finite_max"]), (-2.0, 3.0))
        self.assertNotIn("audio_quality", result)
        all_bad = self.inspect(npy([float("nan"), float("inf")]))
        self.assertIsNone(all_bad["finite_min"])
        self.assertIsNone(all_bad["finite_max"])
        json.dumps(all_bad, allow_nan=False)

    def test_payload_shape_truncation_and_trailing_bytes_rejected(self):
        data = npy([1.0, 2.0])
        for invalid in (data[:-1], data + b"x", npy([1.0], shape=(112, 5))):
            with self.subTest(length=len(invalid)):
                with self.assertRaisesRegex(ValueError, "size mismatch"):
                    self.inspect(invalid)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            SAMPLES.inspect_npy(io.BytesIO(data[:-1]), len(data))
        with self.assertRaisesRegex(ValueError, "Extra bytes"):
            SAMPLES.inspect_npy(io.BytesIO(data + b"x"), len(data))

    def test_object_payload_and_executable_header_rejected(self):
        marker = self.base / "must_not_exist"
        expression = "__import__('pathlib').Path(" + repr(str(marker)) + ").write_text('unsafe')"
        headers = [
            "{'descr': '|O', 'fortran_order': False, 'shape': (1,)}\n",
            "{'descr': " + expression + ", 'fortran_order': False, 'shape': (1,)}\n",
        ]
        for text in headers:
            encoded = text.encode()
            data = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(encoded)) + encoded + b"pickle"
            with self.assertRaises(ValueError):
                self.inspect(data)
        self.assertFalse(marker.exists())
        with self.assertRaisesRegex(ValueError, "NPY magic"):
            self.inspect(b"\x80\x04pickle payload")

    def test_invalid_header_shapes_and_limits(self):
        for shape in ((), (0,), (-1,), (True,), (1.5,)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "positive dimensions"):
                    self.inspect(npy([1.0], shape=shape))
        with self.assertRaisesRegex(ValueError, "bounded limit"):
            self.inspect(b"\x93NUMPY\x01\x00" + struct.pack("<H", 8193) + b"x" * 8193)
        data = npy([1.0])
        with self.assertRaisesRegex(ValueError, "sample limit"):
            self.inspect(data, max_member_bytes=len(data) - 1)

    def test_numeric_reads_are_bounded(self):
        data = npy([1.0] * 20000)
        lengths = []

        class Reader(io.BytesIO):
            def read(reader, count=-1):
                lengths.append(count)
                self.assertGreaterEqual(count, 0)
                self.assertLessEqual(count, 65536)
                return super().read(count)

        result = SAMPLES.inspect_npy(Reader(data), len(data))
        self.assertEqual(result["finite_count"], 20000)
        self.assertIn(65536, lengths)

    def test_archive_selection_keeps_exact_child_visit_partner(self):
        archive = self.base / "sample.tar.gz"
        valid = npy([1.0, 2.0])
        write_tar(archive, [
            ("sub-a_36_Parent1.npy", valid), ("sub-a_18_Parent.npy", valid),
            ("sub-a_18_Parent1.npy", b""), ("nested/sub-a_18_Parent1.npy", valid),
            ("later/sub-a_18_Parent1.npy", b"not NPY"),
        ])
        sessions = {"sub-a_18_Parent1": {"sub_id": "sub-a", "fold": 3}}
        before = hashlib.sha256(archive.read_bytes()).hexdigest()
        result = SAMPLES.inspect_archive(archive, sessions, AUDIT, 1024 * 1024)
        self.assertEqual(result["status"], "selected_numeric_payload_validated")
        self.assertEqual(result["member_name"], "nested/sub-a_18_Parent1.npy")
        self.assertEqual(result["member_index"], 4)
        self.assertEqual(result["fold"], 3)
        self.assertEqual(before, hashlib.sha256(archive.read_bytes()).hexdigest())
        result = SAMPLES.inspect_archive(archive, {}, AUDIT, 1024 * 1024)
        self.assertEqual(result["status"], "no_eligible_member_found")

    def test_invalid_selected_member_is_reported(self):
        archive = self.base / "invalid.tar.gz"
        write_tar(archive, [("sub-a_18_Parent1.npy", b"not numpy at all")])
        result = SAMPLES.inspect_archive(
            archive, {"sub-a_18_Parent1": {"sub_id": "sub-a", "fold": 1}},
            AUDIT, 1024 * 1024,
        )
        self.assertEqual(result["status"], "selected_member_validation_failed")
        self.assertIn("NPY magic", result["error"])

    def test_cli_success_failures_and_output_guards(self):
        audio = self.base / "audio"
        audio.mkdir()
        metadata = self.base / "metadata/labels"
        metadata.mkdir(parents=True)
        features = self.base / "features.csv"
        folds = self.base / "folds.csv"
        specs = [
            (features, ("sub_id", "asd_36"),
             [(f"sub-{i}", "ASD" if i % 2 else "Not ASD") for i in range(5)]),
            (folds, ("sub_id", "fold", "asd_36"),
             [(f"sub-{i}", i + 1, i % 2) for i in range(5)]),
            (metadata / "subject_labels.csv", ("sub_id", "visit", "asd_36"),
             [(f"sub-{i}", 18, "ASD" if i % 2 else "Not ASD") for i in range(5)]),
            (metadata / "session_labels.csv", ("sub_id", "visit", "filename"),
             [(f"sub-{i}", 18, f"sub-{i}_18_Parent1.csv") for i in range(5)]),
        ]
        for path, fields, rows in specs:
            with path.open("w", newline="", encoding="utf-8") as destination:
                writer = csv.writer(destination)
                writer.writerow(fields)
                writer.writerows(rows)
        write_tar(audio / "audio_features.part01.tar.gz", [("sub-0_18_Parent1.npy", npy([1.0]))])
        base_command = [sys.executable, "-B", str(SCRIPT), "--audio-dir", str(audio),
                        "--metadata-dir", str(metadata.parent), "--features", str(features),
                        "--folds", str(folds), "--parts", "1"]

        def run(output, expected, *extra):
            result = subprocess.run([*base_command, "--output-dir", str(output), *extra],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            return result

        output = self.base / "success"
        run(output, 0)
        report = json.loads((output / "run_metadata.json").read_text())
        self.assertEqual(report["samples"][0]["finite_count"], 1)
        self.assertIn("not a random", report["limitations"][0])
        self.assertIn("refusing overwrite", run(output, 1).stderr)
        for protected in (audio / "new", ROOT / "data/raw" / self.base.name):
            self.assertFalse(protected.exists())
            self.assertIn("outside source-data", run(protected, 1).stderr)
            self.assertFalse(protected.exists())
        self.assertIn("unique release part", run(self.base / "duplicate", 2, "--parts", "1", "1").stderr)
        self.assertIn("not found", run(self.base / "missing", 1, "--parts", "19").stderr)


if __name__ == "__main__":
    unittest.main()
