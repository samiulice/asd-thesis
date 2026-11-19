"""Synthetic checksum-audit regression tests; no real archive reads."""

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDITS = ROOT / "data/audits"
SCRIPT = ROOT / "src/09_verify_audio_checksums.py"
SPEC = importlib.util.spec_from_file_location("checksum_under_test", SCRIPT)
CHECKSUM = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKSUM)


class AudioChecksumTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="step9_checksum_test_", dir=AUDITS)
        self.base = Path(self.temporary.name).resolve()
        self.audio = self.base / "audio"
        self.audio.mkdir()
        self.manifest = self.base / "SHA256SUMS"
        self.lines = []
        for index, name in enumerate(CHECKSUM.FILENAMES):
            payload = f"synthetic compressed-byte fixture {index}".encode()
            (self.audio / name).write_bytes(payload)
            self.lines.append(f"{hashlib.sha256(payload).hexdigest()}  {name}\n")
        self.manifest.write_text("".join(self.lines), encoding="utf-8")

    def tearDown(self):
        # Confine automatic recursive cleanup to this generated workspace path.
        self.assertEqual(self.base.parent, AUDITS.resolve())
        self.assertTrue(self.base.name.startswith("step9_checksum_test_"))
        self.temporary.cleanup()

    def run_audit(self, name, *, code=0, md5=None, output=None):
        output = output or self.base / name
        expected_md5 = md5 or hashlib.md5(self.manifest.read_bytes()).hexdigest()
        command = [sys.executable, "-B", str(SCRIPT),
                   "--archive-dir", str(self.audio), "--manifest", str(self.manifest),
                   "--output-dir", str(output), "--manifest-url", "https://example.invalid/fixture",
                   "--expected-manifest-md5", expected_md5]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return output, result

    @staticmethod
    def read_rows(path):
        with path.open(encoding="utf-8", newline="") as source:
            return list(csv.DictReader(source))

    def test_all_parts_match_without_changing_inputs(self):
        inputs = [self.manifest, *self.audio.iterdir()]
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        output, _ = self.run_audit("matched")
        rows = self.read_rows(output / "checksums.csv")
        self.assertEqual(len(rows), 19)
        self.assertEqual({row["status"] for row in rows}, {"match"})
        self.assertTrue(all(row["expected_sha256"] == row["actual_sha256"] for row in rows))
        metadata = json.loads((output / "run_metadata.json").read_text())
        self.assertEqual(metadata["matched_archives"], 19)
        self.assertEqual(metadata["manifest_sha256"], before[self.manifest])
        self.assertEqual(metadata["total_bytes_read"], sum(p.stat().st_size for p in self.audio.iterdir()))
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})

    def test_mismatch_and_missing_are_reported_separately(self):
        (self.audio / CHECKSUM.FILENAMES[0]).write_bytes(b"changed")
        # Move only a known generated fixture inside its own verified directory.
        missing = self.audio / CHECKSUM.FILENAMES[1]
        self.assertEqual(missing.resolve().parent, self.audio.resolve())
        missing.rename(self.base / "held_aside_fixture")
        output, _ = self.run_audit("incomplete", code=1)
        rows = self.read_rows(output / "checksums.csv")
        self.assertEqual(rows[0]["status"], "mismatch")
        self.assertEqual(rows[1]["status"], "missing")
        self.assertTrue(all(row["status"] == "match" for row in rows[2:]))
        self.assertEqual(json.loads((output / "run_metadata.json").read_text())["matched_archives"], 17)

    def test_manifest_md5_mismatch_fails_before_outputs(self):
        output, result = self.run_audit("bad_md5", md5="0" * 32, code=2)
        self.assertIn("does not match official MD5", result.stderr)
        self.assertFalse(output.exists())

    def test_invalid_manifest_md5_fails_before_outputs(self):
        output, result = self.run_audit("invalid_md5", md5="not-a-digest", code=2)
        self.assertIn("exactly 32 hex digits", result.stderr)
        self.assertFalse(output.exists())

    def test_malformed_duplicate_and_incomplete_manifests_rejected(self):
        cases = [
            ("malformed", "invalid\n", "Malformed manifest"),
            ("duplicate", "".join(self.lines + [self.lines[0]]), "Duplicate manifest"),
            ("incomplete", "".join(self.lines[:-1]), "omits expected audio archives"),
        ]
        for name, content, message in cases:
            with self.subTest(case=name):
                self.manifest.write_text(content, encoding="utf-8")
                output, result = self.run_audit(name, code=2)
                self.assertIn(message, result.stderr)
                self.assertFalse(output.exists())

    def test_output_protection(self):
        for output in (self.audio / "output", ROOT / "data/raw" / self.base.name):
            with self.subTest(output=output):
                self.assertFalse(output.exists())
                _, result = self.run_audit("source_output", output=output, code=2)
                self.assertIn("outside", result.stderr)
                self.assertFalse(output.exists())
        output = self.base / "existing"
        output.mkdir()
        sentinel = output / "checksums.csv"
        sentinel.write_text("preserve me")
        _, result = self.run_audit("existing", output=output, code=2)
        self.assertIn("Refusing to overwrite", result.stderr)
        self.assertEqual(sentinel.read_text(), "preserve me")


if __name__ == "__main__":
    unittest.main()
