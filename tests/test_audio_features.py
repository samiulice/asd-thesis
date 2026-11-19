"""Independent numerical and safety tests for Step 10; synthetic archives only.

Run: python -B -m unittest discover -s tests -p test_audio_features.py -v
"""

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
SCRIPT = ROOT / "src/10_build_audio_baseline_features.py"
SPEC = importlib.util.spec_from_file_location("audio_features_under_test", SCRIPT)
FEATURES = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FEATURES)
PART_NAMES = tuple(f"audio_features.part{i:02d}.tar.gz" for i in range(1, 20))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def npy_payload(rows, *, dtype="<f4", version=(1, 0), fortran=False, shape=None):
    header = {"descr": dtype, "fortran_order": fortran,
              "shape": shape if shape is not None else (len(rows), len(rows[0]))}
    encoded = (repr(header) + "\n").encode()
    prefix = b"\x93NUMPY" + bytes(version)
    prefix += struct.pack("<H" if version == (1, 0) else "<I", len(encoded))
    code = {"<f4": "<f", ">f4": ">f", "<f8": "<d", ">f8": ">d"}.get(dtype)
    payload = b"".join(struct.pack(code, v) for row in rows for v in row) if code else b"not_numeric"
    return prefix + encoded + payload


def constant_rows(value, timepoints):
    return [[value] * timepoints for _ in range(112)]


def write_tar(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name, data in members:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


class AudioFeatureMathTests(unittest.TestCase):
    def summarize(self, data):
        return FEATURES.summarize_recording(io.BytesIO(data), len(data))

    def assert_features(self, result, medians, iqrs):
        self.assertEqual(set(result), set(FEATURES.FEATURES))
        self.assertEqual(len(result), 8)
        for name, expected in zip(FEATURES.FEATURES, [*medians, *iqrs]):
            self.assertAlmostEqual(result[name], expected, places=10, msg=name)

    def test_hand_calculated_variable_length_quantiles(self):
        # Across 28 rows, mean within-group row index is exactly 13.5.
        # These expected answers are hand-derived from sorted temporal values.
        cases = [([-2], 11.5, 0.0), ([-2, 6], 15.5, 4.0),
                 ([-4, 0, 2, 10], 14.5, 5.0)]
        for offsets, median, iqr in cases:
            with self.subTest(timepoints=len(offsets)):
                rows = [[10 * (row // 28) + row % 28 + t for t in offsets]
                        for row in range(112)]
                values, _ = self.summarize(npy_payload(rows))
                self.assert_features(values, [median + 10 * g for g in range(4)], [iqr] * 4)

    def test_temporal_order_does_not_change_distribution_summaries(self):
        a = [[row // 28 + t for t in [9, -3, 1, 5]] for row in range(112)]
        b = [list(reversed(row)) for row in a]
        first, _ = self.summarize(npy_payload(a))
        second, _ = self.summarize(npy_payload(b))
        self.assertEqual(first, second)

    def test_zero_negative_and_small_values_are_retained(self):
        for number in (0.0, -32.0, -1e-12, 1e-12):
            with self.subTest(value=number):
                result, _ = self.summarize(npy_payload(constant_rows(number, 2), dtype="<f8"))
                for name in FEATURES.FEATURES[:4]:
                    self.assertTrue(math.isfinite(result[name]))
                    self.assertAlmostEqual(result[name], number, delta=max(abs(number) * 1e-12, 1e-30))
                self.assertTrue(all(result[name] == 0 for name in FEATURES.FEATURES[4:]))

    def test_endianness_precision_and_npy_versions(self):
        rows = [[-2.0 + row // 28, 6.0 + row // 28] for row in range(112)]
        for dtype in ("<f4", ">f4", "<f8", ">f8"):
            for version in ((1, 0), (2, 0), (3, 0)):
                with self.subTest(dtype=dtype, version=version):
                    data = npy_payload(rows, dtype=dtype, version=version)
                    result, validation = self.summarize(data)
                    self.assert_features(result, [2.0, 3.0, 4.0, 5.0], [4.0] * 4)
                    self.assertEqual(validation["member_sha256"], hashlib.sha256(data).hexdigest())

    def test_nonfinite_payloads_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                rows = constant_rows(1.0, 2)
                rows[60][1] = value
                with self.assertRaises(ValueError):
                    self.summarize(npy_payload(rows))

    def test_object_fortran_and_wrong_dimensions_rejected(self):
        data = constant_rows(1.0, 2)
        for invalid in (npy_payload(data, dtype="|O"), npy_payload(data, fortran=True),
                        npy_payload(data[:111]), npy_payload(data, shape=(224,)),
                        npy_payload(data, shape=(112, 0))):
            with self.subTest(length=len(invalid)):
                with self.assertRaises(ValueError):
                    self.summarize(invalid)

    def test_payload_truncation_trailing_bytes_and_budget_rejected(self):
        data = npy_payload(constant_rows(1.0, 2))
        for invalid in (data[:-1], data + b"x"):
            with self.assertRaises(ValueError):
                self.summarize(invalid)
        with self.assertRaises(ValueError):
            FEATURES.summarize_recording(io.BytesIO(data[:-1]), len(data))
        with self.assertRaises(ValueError):
            FEATURES.summarize_recording(io.BytesIO(data), len(data), max_member_bytes=len(data) - 1)

    def test_numeric_reads_are_bounded_to_a_row(self):
        timepoints = 3000
        data = npy_payload(constant_rows(1.0, timepoints))
        read_lengths = []

        class Reader(io.BytesIO):
            def read(reader, length=-1):
                self.assertGreaterEqual(length, 0)
                self.assertLessEqual(length, timepoints * 4)
                read_lengths.append(length)
                return super().read(length)

        result, validation = FEATURES.summarize_recording(Reader(data), len(data))
        self.assert_features(result, [1.0] * 4, [0.0] * 4)
        self.assertEqual(validation["finite_count"], 112 * timepoints)
        self.assertLess(max(read_lengths), len(data) // 100)

    def test_finite_input_overflow_does_not_produce_infinite_features(self):
        with self.assertRaisesRegex(ValueError, "Nonfinite derived"):
            self.summarize(npy_payload(constant_rows(1e308, 1), dtype="<f8"))

    def test_linear_quantile_known_answers(self):
        self.assertEqual(FEATURES.linear_quantile([7.0], 0.25), 7.0)
        self.assertEqual(FEATURES.linear_quantile([-2.0, 6.0], 0.25), 0.0)
        self.assertEqual(FEATURES.linear_quantile([-2.0, 6.0], 0.75), 4.0)
        self.assertEqual(FEATURES.linear_quantile([-4.0, 0.0, 2.0, 10.0], 0.25), -1.0)
        self.assertEqual(FEATURES.linear_quantile([-4.0, 0.0, 2.0, 10.0], 0.75), 4.0)


class AudioFeaturePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="step10_feature_test_", dir=AUDITS)
        self.base = Path(self.temporary.name).resolve()
        self.audio = self.base / "audio"
        self.audio.mkdir()
        self.metadata = self.base / "metadata"
        self.features = self.base / "visual.csv"
        self.folds = self.base / "folds.csv"
        self.coverage = self.base / "coverage.csv"
        self.manifest = self.base / "SHA256SUMS"
        self.feature_rows, self.fold_rows, self.subject_rows, self.session_rows = [], [], [], []
        self.coverage_rows, self.members = [], []
        for index in range(10):
            child = f"sub-{index:02d}"
            label = "ASD" if index % 2 else "Not ASD"
            self.feature_rows.append({"sub_id": child, "asd_36": label})
            self.fold_rows.append({"sub_id": child, "fold": index // 2 + 1, "asd_36": index % 2})
            self.subject_rows.append({"sub_id": child, "visit": 18, "asd_36": label})
            for partner in (["Parent1", "Parent2"] if index == 0 else ["Parent1"]):
                stem = f"{child}_18_{partner}"
                member = f"audio_features/{stem}.npy"
                value, timepoints = (100.0, 5) if index == 0 and partner == "Parent2" else (float(index), 1)
                self.members.append((member, npy_payload(constant_rows(value, timepoints))))
                self.session_rows.append({"sub_id": child, "visit": 18, "filename": stem + ".csv"})
                self.coverage_rows.append({
                    "sub_id": child, "fold": index // 2 + 1, "full_session_stem": stem,
                    "local_coverage_status": "matched_member_unvalidated", "nonempty_member_matches": 1,
                    "matching_members_json": json.dumps([{
                        "archive": str((self.audio / PART_NAMES[0]).resolve()), "member": member,
                    }]),
                })
        # Deliberately invalid unlisted recordings must not become predictors.
        self.members.extend([("audio_features/sub-00_18_Examiner.npy", b"invalid unlisted"),
                             ("audio_features/sub-00_36_Parent1.npy", b"invalid future visit")])
        self.write_csvs()
        for name in PART_NAMES:
            write_tar(self.audio / name, self.members if name == PART_NAMES[0] else [])
        self.write_manifest()

    def tearDown(self):
        self.assertEqual(self.base.parent, AUDITS.resolve())
        self.assertTrue(self.base.name.startswith("step10_feature_test_"))
        self.temporary.cleanup()

    def write_csvs(self):
        write_csv(self.features, ("sub_id", "asd_36"), self.feature_rows)
        write_csv(self.folds, ("sub_id", "fold", "asd_36"), self.fold_rows)
        write_csv(self.metadata / "labels/subject_labels.csv", ("sub_id", "visit", "asd_36"), self.subject_rows)
        write_csv(self.metadata / "labels/session_labels.csv", ("sub_id", "visit", "filename"), self.session_rows)
        write_csv(self.coverage, tuple(self.coverage_rows[0]), self.coverage_rows)

    def write_manifest(self):
        self.manifest.write_text("".join(
            f"{hashlib.sha256((self.audio / name).read_bytes()).hexdigest()}  {name}\n"
            for name in PART_NAMES), encoding="utf-8")

    def run_pipeline(self, name, *, expect_success=True, output=None, audit=None):
        output = output or self.base / (name + "_features")
        audit = audit or self.base / (name + "_audit")
        command = [sys.executable, "-B", str(SCRIPT),
                   "--audio-dir", str(self.audio), "--metadata-dir", str(self.metadata),
                   "--features", str(self.features), "--folds", str(self.folds),
                   "--manifest", str(self.manifest),
                   "--expected-manifest-md5", hashlib.md5(self.manifest.read_bytes()).hexdigest(),
                   "--step9-coverage", str(self.coverage),
                   "--output-dir", str(output), "--audit-dir", str(audit)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if expect_success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse((output / "child_features.csv").exists(), result.stdout + result.stderr)
        return output, audit, result

    def test_equal_recording_weighting_fixed_cohort_and_immutable_sources(self):
        inputs = [self.features, self.folds, self.coverage, self.manifest,
                  *self.metadata.joinpath("labels").glob("*.csv"), *self.audio.iterdir()]
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        output, audit, _ = self.run_pipeline("success")
        rows = read_csv(output / "child_features.csv")
        self.assertEqual(len(rows), 10)
        self.assertEqual({r["sub_id"] for r in rows}, {r["sub_id"] for r in self.feature_rows})
        first = next(r for r in rows if r["sub_id"] == "sub-00")
        # Equal average of record medians 0 and 100 is 50, despite T=1 versus T=5.
        for name in FEATURES.FEATURES[:4]:
            self.assertEqual(float(first[name]), 50.0)
        for name in FEATURES.FEATURES[4:]:
            self.assertEqual(float(first[name]), 0.0)
        recordings = read_csv(output / "recording_features.csv")
        self.assertEqual(len(recordings), 11)
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})

    def test_feature_values_do_not_depend_on_outcome_labels(self):
        output, _, _ = self.run_pipeline("labels_original")
        original = {r["sub_id"]: [r[k] for k in FEATURES.FEATURES]
                    for r in read_csv(output / "child_features.csv")}
        for row in self.feature_rows + self.subject_rows:
            row["asd_36"] = "Not ASD" if row["asd_36"] == "ASD" else "ASD"
        for row in self.fold_rows:
            row["asd_36"] = 1 - row["asd_36"]
        self.write_csvs()
        output, _, _ = self.run_pipeline("labels_flipped")
        flipped = {r["sub_id"]: [r[k] for k in FEATURES.FEATURES]
                   for r in read_csv(output / "child_features.csv")}
        self.assertEqual(original, flipped)

    def test_invalid_numeric_member_prevents_child_publication(self):
        invalid = constant_rows(1.0, 2)
        invalid[3][1] = float("nan")
        modified = list(self.members)
        modified[0] = (modified[0][0], npy_payload(invalid))
        write_tar(self.audio / PART_NAMES[0], modified)
        self.write_manifest()
        before = hashlib.sha256((self.audio / PART_NAMES[0]).read_bytes()).hexdigest()
        self.run_pipeline("invalid_numeric", expect_success=False)
        self.assertEqual(before, hashlib.sha256((self.audio / PART_NAMES[0]).read_bytes()).hexdigest())

    def test_missing_and_duplicate_members_prevent_child_publication(self):
        write_tar(self.audio / PART_NAMES[0], self.members[1:])
        self.write_manifest()
        self.run_pipeline("missing", expect_success=False)
        write_tar(self.audio / PART_NAMES[0], self.members)
        write_tar(self.audio / PART_NAMES[1], [self.members[0]])
        self.write_manifest()
        self.run_pipeline("duplicate", expect_success=False)

    def test_checksum_mismatch_prevents_child_publication(self):
        lines = self.manifest.read_text().splitlines()
        lines[0] = "0" * 64 + "  " + PART_NAMES[0]
        self.manifest.write_text("\n".join(lines) + "\n")
        self.run_pipeline("checksum_mismatch", expect_success=False)

    def test_target_fold_and_session_provenance_guards(self):
        self.fold_rows[0]["asd_36"] = 1
        self.write_csvs()
        self.run_pipeline("bad_target", expect_success=False)
        self.fold_rows[0]["asd_36"] = 0
        self.fold_rows[0]["fold"] = 2
        self.write_csvs()
        self.run_pipeline("changed_fold", expect_success=False)
        self.fold_rows[0]["fold"] = 1
        self.session_rows[0]["filename"] = "sub-00_36_Parent1.csv"
        self.write_csvs()
        self.run_pipeline("wrong_age", expect_success=False)

    def test_existing_and_raw_outputs_are_protected(self):
        output = self.base / "existing"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("unchanged")
        self.run_pipeline("existing", expect_success=False, output=output)
        self.assertEqual(sentinel.read_text(), "unchanged")
        for protected in (self.audio / "new", ROOT / "data/raw" / self.base.name):
            with self.subTest(path=protected):
                self.assertFalse(protected.exists())
                self.run_pipeline("protected", expect_success=False, output=protected)
                self.assertFalse(protected.exists())


if __name__ == "__main__":
    unittest.main()
