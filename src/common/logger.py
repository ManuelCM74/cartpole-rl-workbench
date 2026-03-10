from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


class CSVLogger:
    """Minimal CSV logger with automatic header creation."""

    def __init__(self, run_dir: str | Path, filename: str = "metrics.csv") -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.path = self.run_dir / filename
        self._fieldnames: list[str] | None = None
        self._file = self.path.open("a", newline="", encoding="utf-8")
        self._writer: csv.DictWriter[str] | None = None

        if self.path.stat().st_size > 0:
            with self.path.open("r", newline="", encoding="utf-8") as existing:
                reader = csv.DictReader(existing)
                if reader.fieldnames:
                    self._fieldnames = list(reader.fieldnames)
                    self._writer = csv.DictWriter(self._file, fieldnames=self._fieldnames)

    def log(self, row: dict[str, Any]) -> None:
        if self._writer is None or self._fieldnames is None:
            self._fieldnames = list(row.keys())
            self._writer = csv.DictWriter(self._file, fieldnames=self._fieldnames)
            if self.path.stat().st_size == 0:
                self._writer.writeheader()

        unknown = [key for key in row.keys() if key not in self._fieldnames]
        if unknown:
            raise ValueError(
                f"CSVLogger received keys not present in header: {unknown}. "
                "Use a consistent row schema per file."
            )

        normalized_row = {key: row.get(key, "") for key in self._fieldnames}
        self._writer.writerow(normalized_row)

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        self.flush()
        self._file.close()

    def __enter__(self) -> "CSVLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self.close()
