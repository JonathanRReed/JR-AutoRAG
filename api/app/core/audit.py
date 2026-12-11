"""Enhanced audit logging for enterprise compliance.

Provides persistent audit trail for:
- Query operations
- Document ingestion/deletion
- Configuration changes
- Authentication events

Designed for internal company hosting with file-based persistence.
"""

from __future__ import annotations

import csv
import io
import json
import threading
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from .paths import bind_to_data_dir, data_path, is_stale

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _escape_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection in CSV export cells."""
    text = "" if value is None else str(value)
    if text and text[0] in _CSV_FORMULA_PREFIXES:
        return "'" + text
    return text


class AuditAction(str, Enum):
    """Types of auditable actions."""
    QUERY = "query"
    INGEST = "ingest"
    DELETE = "delete"
    CONFIG_CHANGE = "config_change"
    TRUST_CHANGE = "trust_change"
    AUTH_SUCCESS = "auth_success"
    AUTH_FAILURE = "auth_failure"
    EXPORT = "export"
    EVAL_RUN = "eval_run"
    SYSTEM = "system"


@dataclass
class AuditEntry:
    """A single audit log entry."""
    timestamp: datetime
    action: AuditAction
    details: dict[str, Any]
    user_id: str | None = None
    ip_address: str | None = None
    success: bool = True
    duration_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "action": self.action.value,
            "details": self.details,
            "user_id": self.user_id,
            "ip_address": self.ip_address,
            "success": self.success,
            "duration_ms": self.duration_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AuditEntry:
        return cls(
            timestamp=datetime.fromisoformat(data["timestamp"]),
            action=AuditAction(data["action"]),
            details=data.get("details", {}),
            user_id=data.get("user_id"),
            ip_address=data.get("ip_address"),
            success=data.get("success", True),
            duration_ms=data.get("duration_ms"),
        )


class AuditLog:
    """Persistent audit logging for enterprise compliance.

    Features:
    - File-based persistence (JSONL format)
    - Automatic log rotation by date
    - Query filtering by time, action, user
    - Export capabilities

    Usage:
        audit = AuditLog()
        audit.log(AuditEntry(
            timestamp=datetime.now(UTC),
            action=AuditAction.QUERY,
            details={"query": "...", "documents": [...]},
            user_id="user123",
        ))
    """

    DEFAULT_LOG_SUBDIR = "audit"
    MAX_ENTRIES_IN_MEMORY = 1000

    def __init__(self, log_dir: str | Path | None = None) -> None:
        """Initialize audit log.

        Args:
            log_dir: Directory for log files. Defaults to <data dir>/audit.
        """
        self._log_dir = Path(log_dir) if log_dir else data_path(self.DEFAULT_LOG_SUBDIR)
        self._log_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._buffer: deque[AuditEntry] = deque(maxlen=self.MAX_ENTRIES_IN_MEMORY)
        self._current_date: str | None = None
        self._current_file: Path | None = None

    def _get_log_file(self, date: datetime | None = None) -> Path:
        """Get log file path for a given date."""
        if date is None:
            date = datetime.now(UTC)
        date_str = date.strftime("%Y-%m-%d")
        return self._log_dir / f"audit_{date_str}.jsonl"

    def _ensure_file_for_today(self) -> None:
        """Ensure we have the correct file handle for today (caller holds self._lock)."""
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        if self._current_date != today:
            self._current_date = today
            self._current_file = self._get_log_file()

    def log(self, entry: AuditEntry) -> None:
        """Record an audit entry.

        Writes to disk immediately for durability.
        """
        with self._lock:
            self._ensure_file_for_today()
            assert self._current_file is not None

            with open(self._current_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry.to_dict()) + "\n")

            self._buffer.append(entry)

    def log_query(
        self,
        query: str,
        documents: list[str] | None = None,
        user_id: str | None = None,
        ip_address: str | None = None,
        success: bool = True,
        duration_ms: float | None = None,
    ) -> None:
        """Convenience method to log a query operation."""
        self.log(AuditEntry(
            timestamp=datetime.now(UTC),
            action=AuditAction.QUERY,
            details={
                "query": query[:500],  # Truncate for storage
                "documents": documents or [],
            },
            user_id=user_id,
            ip_address=ip_address,
            success=success,
            duration_ms=duration_ms,
        ))

    def log_ingest(
        self,
        document_id: str,
        filename: str,
        size_bytes: int,
        user_id: str | None = None,
        ip_address: str | None = None,
        success: bool = True,
    ) -> None:
        """Convenience method to log document ingestion."""
        self.log(AuditEntry(
            timestamp=datetime.now(UTC),
            action=AuditAction.INGEST,
            details={
                "document_id": document_id,
                "filename": filename,
                "size_bytes": size_bytes,
            },
            user_id=user_id,
            ip_address=ip_address,
            success=success,
        ))

    def log_delete(
        self,
        document_id: str,
        user_id: str | None = None,
        ip_address: str | None = None,
        success: bool = True,
    ) -> None:
        """Convenience method to log document deletion."""
        self.log(AuditEntry(
            timestamp=datetime.now(UTC),
            action=AuditAction.DELETE,
            details={"document_id": document_id},
            user_id=user_id,
            ip_address=ip_address,
            success=success,
        ))

    def log_auth(
        self,
        success: bool,
        user_id: str | None = None,
        ip_address: str | None = None,
        reason: str | None = None,
    ) -> None:
        """Log an authentication attempt."""
        action = AuditAction.AUTH_SUCCESS if success else AuditAction.AUTH_FAILURE
        self.log(AuditEntry(
            timestamp=datetime.now(UTC),
            action=action,
            details={"reason": reason} if reason else {},
            user_id=user_id,
            ip_address=ip_address,
            success=success,
        ))

    def query(
        self,
        since: datetime | None = None,
        until: datetime | None = None,
        action: AuditAction | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[AuditEntry]:
        """Query audit log entries.

        Args:
            since: Start time filter
            until: End time filter
            action: Filter by action type
            user_id: Filter by user
            limit: Maximum entries to return

        Returns:
            List of matching entries (newest first)
        """
        with self._lock:
            buffer_snapshot = list(self._buffer)
            entries: list[AuditEntry] = []
            for entry in reversed(buffer_snapshot):
                if self._matches_filter(entry, since, until, action, user_id):
                    entries.append(entry)
                    if len(entries) >= limit:
                        return entries

            if len(entries) < limit:
                log_files = sorted(self._log_dir.glob("audit_*.jsonl"), reverse=True)

                for log_file in log_files:
                    file_date_str = log_file.stem.replace("audit_", "")
                    try:
                        file_date = datetime.strptime(file_date_str, "%Y-%m-%d")
                        if since and file_date.date() < since.date():
                            continue
                        if until and file_date.date() > until.date():
                            continue
                    except ValueError:
                        continue

                    file_entries = self._read_log_file(log_file)
                    for entry in reversed(file_entries):
                        if entry not in buffer_snapshot and self._matches_filter(entry, since, until, action, user_id):  # Avoid duplicates
                            entries.append(entry)
                            if len(entries) >= limit:
                                return entries

            return entries

    def _matches_filter(
        self,
        entry: AuditEntry,
        since: datetime | None,
        until: datetime | None,
        action: AuditAction | None,
        user_id: str | None,
    ) -> bool:
        """Check if entry matches filter criteria."""
        if since and entry.timestamp < since:
            return False
        if until and entry.timestamp > until:
            return False
        if action and entry.action != action:
            return False
        return not (user_id and entry.user_id != user_id)

    def _read_log_file(self, path: Path) -> list[AuditEntry]:
        """Read entries from a log file."""
        entries = []
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            entries.append(AuditEntry.from_dict(data))
                        except (json.JSONDecodeError, KeyError, ValueError):
                            continue
        except FileNotFoundError:
            pass
        return entries

    def export(
        self,
        since: datetime | None = None,
        until: datetime | None = None,
        format: str = "json",
    ) -> str:
        """Export audit log entries.

        Args:
            since: Start time
            until: End time
            format: "json" or "csv"

        Returns:
            Formatted string of entries
        """
        entries = self.query(since=since, until=until, limit=10000)

        if format == "json":
            return json.dumps([e.to_dict() for e in entries], indent=2)
        elif format == "csv":
            output = io.StringIO()
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(["timestamp", "action", "user_id", "ip_address", "success", "details"])
            for e in entries:
                writer.writerow([
                    _escape_csv_cell(e.timestamp.isoformat()),
                    _escape_csv_cell(e.action.value),
                    _escape_csv_cell(e.user_id or ""),
                    _escape_csv_cell(e.ip_address or ""),
                    _escape_csv_cell(str(e.success)),
                    _escape_csv_cell(json.dumps(e.details)),
                ])
            return output.getvalue().rstrip("\n")
        else:
            raise ValueError(f"Unknown format: {format}")

    def get_stats(
        self,
        since: datetime | None = None,
    ) -> dict[str, Any]:
        """Get audit log statistics."""
        entries = self.query(since=since, limit=10000)

        by_action: dict[str, int] = {}
        by_user: dict[str, int] = {}
        success_count = 0
        failure_count = 0

        for entry in entries:
            by_action[entry.action.value] = by_action.get(entry.action.value, 0) + 1
            if entry.user_id:
                by_user[entry.user_id] = by_user.get(entry.user_id, 0) + 1
            if entry.success:
                success_count += 1
            else:
                failure_count += 1

        return {
            "total_entries": len(entries),
            "by_action": by_action,
            "by_user": by_user,
            "success_count": success_count,
            "failure_count": failure_count,
        }


_audit_instance: AuditLog | None = None


def get_audit_log() -> AuditLog:
    """Get the global audit log instance."""
    global _audit_instance
    if is_stale(_audit_instance):
        _audit_instance = bind_to_data_dir(AuditLog())
    return _audit_instance


__all__ = [
    "AuditAction",
    "AuditEntry",
    "AuditLog",
    "get_audit_log",
]
