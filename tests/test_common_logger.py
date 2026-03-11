from __future__ import annotations

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.common.logger import CSVLogger


class TestCSVLogger(unittest.TestCase):
    def test_writes_header_and_rows(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir)
            logger = CSVLogger(run_dir=run_dir)
            logger.log({"step": 1, "episode": 1, "episode_return": 10.0})
            logger.log({"step": 2, "episode": 2, "episode_return": 20.0})
            logger.close()

            metrics_path = run_dir / "metrics.csv"
            self.assertTrue(metrics_path.exists())

            with metrics_path.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["step"], "1")
            self.assertEqual(rows[1]["episode_return"], "20.0")

    def test_rejects_new_unseen_columns(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            logger = CSVLogger(run_dir=Path(tmp_dir))
            logger.log({"step": 1, "episode": 1})
            with self.assertRaises(ValueError):
                logger.log({"step": 2, "episode": 2, "new_key": 123})
            logger.close()


if __name__ == "__main__":
    unittest.main()
