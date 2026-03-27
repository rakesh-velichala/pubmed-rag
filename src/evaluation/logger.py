"""JSON-lines query logger.

Appends each QueryResult to a daily log file for audit trail and evaluation.
"""

import json
import logging
import threading
from datetime import datetime
from pathlib import Path

from src.models.schemas import QueryResult

logger = logging.getLogger(__name__)


class QueryLogger:
    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _get_log_path(self) -> Path:
        """Daily log file: queries_YYYY-MM-DD.jsonl"""
        date_str = datetime.now().strftime("%Y-%m-%d")
        return self.log_dir / f"queries_{date_str}.jsonl"

    def log(self, result: QueryResult) -> None:
        """Append a query result to the daily log."""
        with self._lock:
            path = self._get_log_path()
            with open(path, "a") as f:
                f.write(result.model_dump_json() + "\n")

    def get_recent_queries(self, n: int = 10) -> list[QueryResult]:
        """Load the n most recent query results across all log files."""
        log_files = sorted(self.log_dir.glob("queries_*.jsonl"), reverse=True)
        results = []
        for log_file in log_files:
            with open(log_file) as f:
                for line in f:
                    results.append(QueryResult.model_validate_json(line.strip()))
                    if len(results) >= n:
                        return results
        return results
