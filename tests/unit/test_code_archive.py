import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from rpfm.runtime import archive_code_snapshot


class CodeArchiveTests(unittest.TestCase):
    def test_archive_contains_hash_manifest_and_excludes_caches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project"
            (project / "src").mkdir(parents=True)
            (project / "src" / "module.py").write_text("value = 1\n", encoding="utf-8")
            (project / "__pycache__").mkdir()
            (project / "__pycache__" / "module.pyc").write_bytes(b"cache")
            prefix = root / "archives" / "qc-20260620"
            result = archive_code_snapshot(project, prefix, run_label="qc-test")
            self.assertEqual(len(result["archive_sha256"]), 64)
            with tarfile.open(f"{prefix}.tar.gz", "r:gz") as handle:
                names = handle.getnames()
                self.assertIn("src/module.py", names)
                self.assertIn("CODE_ARCHIVE_MANIFEST.json", names)
                self.assertNotIn("__pycache__/module.pyc", names)
            manifest = json.loads(Path(f"{prefix}.manifest.json").read_text())
            self.assertEqual(manifest["run_label"], "qc-test")


if __name__ == "__main__":
    unittest.main()
