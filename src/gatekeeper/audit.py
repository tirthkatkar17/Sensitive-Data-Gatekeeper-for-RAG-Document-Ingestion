"""Append-only, SHA-256 hash-chained audit log for ingestion, review, query, and deletion."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from threading import RLock
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field
from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    JSON,
    MetaData,
    String,
    Table,
    select,
)
from sqlalchemy.engine import Engine

GENESIS_HASH = "0" * 64


class AuditEntry(BaseModel):
    """Single immutable entry in the hash-chained audit log."""

    seq: int
    entry_id: str
    timestamp: datetime
    event_type: str
    actor_clearance: str
    doc_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    entry_hash: str


def compute_entry_hash(
    *,
    seq: int,
    entry_id: str,
    timestamp_iso: str,
    event_type: str,
    actor_clearance: str,
    doc_id: str | None,
    details: dict[str, Any],
    prev_hash: str,
) -> str:
    payload = {
        "seq": seq,
        "entry_id": entry_id,
        "timestamp": timestamp_iso,
        "event_type": event_type,
        "actor_clearance": actor_clearance,
        "doc_id": doc_id,
        "details": details,
        "prev_hash": prev_hash,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_audit_chain(entries: list[AuditEntry]) -> tuple[bool, str | None]:
    """Verify hash-chain integrity across ordered AuditEntry records."""
    expected_prev = GENESIS_HASH
    for idx, entry in enumerate(entries, start=1):
        if entry.seq != idx:
            return False, f"Sequence gap at index {idx}: got seq={entry.seq}"
        if entry.prev_hash != expected_prev:
            return False, f"Broken prev_hash link at seq={entry.seq}"
        recomputed = compute_entry_hash(
            seq=entry.seq,
            entry_id=entry.entry_id,
            timestamp_iso=entry.timestamp.astimezone(timezone.utc).isoformat(),
            event_type=entry.event_type,
            actor_clearance=entry.actor_clearance,
            doc_id=entry.doc_id,
            details=entry.details,
            prev_hash=entry.prev_hash,
        )
        if entry.entry_hash != recomputed:
            return False, f"Tampered entry_hash detected at seq={entry.seq}"
        expected_prev = entry.entry_hash
    return True, None


class InMemoryAuditLog:
    """Thread-safe in-memory append-only hash-chained audit log."""

    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []
        self._lock = RLock()

    def initialize(self) -> None:
        return None

    def record(
        self,
        event_type: str,
        actor_clearance: str,
        doc_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> AuditEntry:
        with self._lock:
            seq = len(self._entries) + 1
            entry_id = str(uuid4())
            ts = datetime.now(timezone.utc)
            prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
            clean_details = details or {}
            entry_hash = compute_entry_hash(
                seq=seq,
                entry_id=entry_id,
                timestamp_iso=ts.isoformat(),
                event_type=event_type,
                actor_clearance=actor_clearance,
                doc_id=doc_id,
                details=clean_details,
                prev_hash=prev_hash,
            )
            entry = AuditEntry(
                seq=seq,
                entry_id=entry_id,
                timestamp=ts,
                event_type=event_type,
                actor_clearance=actor_clearance,
                doc_id=doc_id,
                details=clean_details,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
            )
            self._entries.append(entry)
            return entry

    def list_entries(self, limit: int = 100) -> list[AuditEntry]:
        with self._lock:
            return list(self._entries[-limit:])

    def verify(self) -> tuple[bool, str | None]:
        with self._lock:
            return verify_audit_chain(self._entries)


class PgAuditLog:
    """PostgreSQL-backed append-only hash-chained audit log."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        metadata = MetaData()
        self.table = Table(
            "gatekeeper_audit_log",
            metadata,
            Column("seq", Integer, primary_key=True, autoincrement=False),
            Column("entry_id", String(64), nullable=False, unique=True),
            Column("timestamp", DateTime(timezone=True), nullable=False),
            Column("event_type", String(64), nullable=False, index=True),
            Column("actor_clearance", String(32), nullable=False),
            Column("doc_id", String(255), nullable=True, index=True),
            Column("details", JSON, nullable=False),
            Column("prev_hash", String(64), nullable=False),
            Column("entry_hash", String(64), nullable=False),
        )
        self.metadata = metadata
        self._lock = RLock()

    def initialize(self) -> None:
        with self.engine.begin() as connection:
            self.metadata.create_all(connection)

    def record(
        self,
        event_type: str,
        actor_clearance: str,
        doc_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> AuditEntry:
        with self._lock:
            with self.engine.begin() as connection:
                last = connection.execute(
                    select(self.table.c.seq, self.table.c.entry_hash)
                    .order_by(self.table.c.seq.desc())
                    .limit(1)
                ).first()
                seq = (last.seq + 1) if last else 1
                prev_hash = last.entry_hash if last else GENESIS_HASH
                entry_id = str(uuid4())
                ts = datetime.now(timezone.utc)
                clean_details = details or {}
                entry_hash = compute_entry_hash(
                    seq=seq,
                    entry_id=entry_id,
                    timestamp_iso=ts.isoformat(),
                    event_type=event_type,
                    actor_clearance=actor_clearance,
                    doc_id=doc_id,
                    details=clean_details,
                    prev_hash=prev_hash,
                )
                connection.execute(
                    self.table.insert().values(
                        seq=seq,
                        entry_id=entry_id,
                        timestamp=ts,
                        event_type=event_type,
                        actor_clearance=actor_clearance,
                        doc_id=doc_id,
                        details=clean_details,
                        prev_hash=prev_hash,
                        entry_hash=entry_hash,
                    )
                )
                return AuditEntry(
                    seq=seq,
                    entry_id=entry_id,
                    timestamp=ts,
                    event_type=event_type,
                    actor_clearance=actor_clearance,
                    doc_id=doc_id,
                    details=clean_details,
                    prev_hash=prev_hash,
                    entry_hash=entry_hash,
                )

    def list_entries(self, limit: int = 100) -> list[AuditEntry]:
        with self.engine.connect() as connection:
            rows = (
                connection.execute(
                    select(self.table).order_by(self.table.c.seq.asc())
                )
                .mappings()
                .all()
            )
        entries = [AuditEntry(**dict(row)) for row in rows]
        return entries[-limit:]

    def verify(self) -> tuple[bool, str | None]:
        with self.engine.connect() as connection:
            rows = (
                connection.execute(
                    select(self.table).order_by(self.table.c.seq.asc())
                )
                .mappings()
                .all()
            )
        return verify_audit_chain([AuditEntry(**dict(row)) for row in rows])
