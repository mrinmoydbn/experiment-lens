"""A local SQLite history of analysis results."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from experiment_lens.schemas import AuditKind, AuditRecord, AuditResult, DecisionResult, DiDResult, SequentialResult

_RESULT_TYPES = {"ab": DecisionResult, "sequential": SequentialResult, "did": DiDResult}


class AuditStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    result_json TEXT NOT NULL
                )
            """)
            yield connection

    def record(self, kind: AuditKind, result: AuditResult) -> None:
        if not isinstance(result, _RESULT_TYPES[kind]):
            raise TypeError("Audit kind must match the analysis result")
        with self._transaction() as connection:
            connection.execute("INSERT INTO audit (created_at, kind, result_json) VALUES (?, ?, ?)",
                               (datetime.now(UTC).isoformat(), kind, result.model_dump_json()))

    def history(self, limit: int = 20, offset: int = 0) -> list[AuditRecord]:
        if not 1 <= limit <= 100 or offset < 0:
            raise ValueError("Use a history limit between 1 and 100 and a nonnegative offset")
        with self._transaction() as connection:
            rows = connection.execute("""
                SELECT id, created_at, kind, result_json FROM audit
                ORDER BY id DESC LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()
        return [
            AuditRecord(id=identifier, created_at=created, kind=kind,
                        result=_RESULT_TYPES[kind].model_validate_json(payload))
            for identifier, created, kind, payload in rows
        ]
