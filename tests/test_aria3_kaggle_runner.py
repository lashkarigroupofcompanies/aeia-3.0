"""Regression tests for the ARIA3 Kaggle entry point."""
import json
from contextlib import closing
import sqlite3
import tempfile
import unittest
from pathlib import Path

import kaggle_fast


class KaggleRunnerTests(unittest.TestCase):
    def test_requires_manifest(self):
        with self.assertRaises(SystemExit):
            kaggle_fast.main(["--manifest", "missing-manifest.json"])

    def test_missing_db_does_not_autocreate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "data.txt"
            source.write_text("a small sentence\n", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps([{"path": "data.txt", "kind": "text"}]))
            with self.assertRaises(SystemExit):
                kaggle_fast.main(["--manifest", str(manifest), "--db", str(root / "model.db")])
            self.assertFalse((root / "model.db").exists())

    def test_backup_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root / "src.db", root / "backup.db"
            with closing(sqlite3.connect(source)) as db:
                db.execute("CREATE TABLE sample(value TEXT)")
                db.execute("INSERT INTO sample VALUES('ok')")
                db.commit()
            kaggle_fast.backup_database(source, target)
            with closing(sqlite3.connect(target)) as db:
                self.assertEqual(db.execute("SELECT value FROM sample").fetchone()[0], "ok")
            with self.assertRaises(FileExistsError):
                kaggle_fast.backup_database(source, target)


if __name__ == "__main__":
    unittest.main()
