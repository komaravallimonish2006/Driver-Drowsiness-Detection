"""Thread-safe CSV event logger for driver drowsiness monitoring sessions."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile
import threading
from typing import Dict, List

import config


CSV_HEADERS = [
    "timestamp_utc",
    "status",
    "alert_level",
    "ear",
    "mar",
    "perclos",
    "cnn_eye_closed_prob",
    "cnn_yawn_prob",
    "duration_sec",
]


class SessionLogger:
    """Appends fatigue events cleanly to CSV with minimum log interval throttling."""

    def __init__(
        self,
        log_path: Path = config.EVENTS_LOG_PATH,
        min_log_interval_sec: float = 1.0,
    ) -> None:
        self.log_path = Path(log_path)
        self.min_log_interval_sec = min_log_interval_sec
        self._lock = threading.Lock()
        self._last_logged_ts = 0.0
        self._last_status = ""
        self._ensure_header()

    def _ensure_header(self) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if not self.log_path.exists() or self.log_path.stat().st_size == 0:
                with open(self.log_path, "w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(CSV_HEADERS)
        except OSError:
            # Fallback to writable temp directory in read-only serverless containers
            fallback = Path(tempfile.gettempdir()) / "safedrive_events.csv"
            self.log_path = fallback
            if not self.log_path.exists() or self.log_path.stat().st_size == 0:
                with open(self.log_path, "w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(CSV_HEADERS)

    def log_event(
        self,
        status: str,
        alert_level: int,
        ear: float,
        mar: float,
        perclos: float,
        cnn_eye_closed_prob: float,
        cnn_yawn_prob: float,
        duration_sec: float,
        monotonic_now: float | None = None,
        force: bool = False,
    ) -> bool:
        """Record an alert event to CSV, throttling repeated identical events."""
        import time

        now = time.monotonic() if monotonic_now is None else monotonic_now
        with self._lock:
            if not force and status == self._last_status and (now - self._last_logged_ts) < self.min_log_interval_sec:
                return False

            self._ensure_header()
            row = [
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                status,
                int(alert_level),
                f"{ear:.4f}",
                f"{mar:.4f}",
                f"{perclos:.4f}",
                f"{cnn_eye_closed_prob:.4f}",
                f"{cnn_yawn_prob:.4f}",
                f"{duration_sec:.2f}",
            ]
            with open(self.log_path, "a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(row)

            self._last_logged_ts = now
            self._last_status = status
            return True

    def read_recent(self, limit: int = 25) -> List[Dict[str, str]]:
        """Read the latest `limit` logged rows newest-first."""
        with self._lock:
            if not self.log_path.exists() or self.log_path.stat().st_size == 0:
                return []
            with open(self.log_path, "r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            return list(reversed(rows[-limit:]))
