"""Core domain models for detection, policy evaluation, and evaluation harnesses."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PolicyAction(str, Enum):
    ALLOW = "allow"
    REDACT = "redact"
    QUARANTINE = "quarantine"
    BLOCK = "block"


class ClearanceLevel(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


class DetectionSpan(BaseModel):
    """A single sensitive span detected in a document or chunk."""

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str
    category: str
    confidence: float = Field(ge=0.0, le=1.0)
    detector: str
    reason: str = ""

    def overlaps(self, other: DetectionSpan) -> bool:
        return self.start < other.end and other.start < self.end

    def exact_matches(self, start: int, end: int, category: str | None = None) -> bool:
        if category is not None and self.category != category:
            return False
        return self.start == start and self.end == end


class GroundTruthSpan(BaseModel):
    """Ground-truth labeled span in the synthetic evaluation corpus."""

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str
    category: str


class BenignLookalikeSpan(BaseModel):
    """Labeled benign look-alike span (should NOT be flagged as sensitive)."""

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str
    lookalike_for: str
    description: str = ""


class ParsedDocument(BaseModel):
    """Parsed plain-text representation of an uploaded file."""

    doc_id: str
    filename: str
    file_type: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SyntheticDocumentRecord(BaseModel):
    """Metadata + ground-truth record for one document in the synthetic dataset."""

    doc_id: str
    filename: str
    file_type: str
    domain: str
    clearance: ClearanceLevel
    has_secrets: bool
    text: str
    spans: list[GroundTruthSpan] = Field(default_factory=list)
    benign_lookalikes: list[BenignLookalikeSpan] = Field(default_factory=list)
    qa_pairs: list[dict[str, str]] = Field(default_factory=list)


class DocumentDisposition(str, Enum):
    READY = "ready"
    QUARANTINED = "quarantined"
    BLOCKED = "blocked"


class RedactionStatus(str, Enum):
    CLEAN = "clean"
    REDACTED = "redacted"


class RedactionApplied(BaseModel):
    """Record of a redaction applied (stores masked preview, not raw secret)."""

    start: int
    end: int
    category: str
    placeholder: str
    confidence: float
    detector: str
    reason: str = ""


class DocumentChunk(BaseModel):
    """Chunk ready for embedding/storage after document scan + chunk re-scan."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    start_char: int
    end_char: int
    text: str
    clearance: ClearanceLevel
    redaction_status: RedactionStatus
    redaction_count: int = 0
    rescan_findings: list[DetectionSpan] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class QuarantineStatus(str, Enum):
    PENDING = "pending"
    APPROVED_REDACT = "approved_redact"
    APPROVED_ALLOW = "approved_allow"
    REJECTED = "rejected"


class QuarantineItem(BaseModel):
    """Document held in human-review quarantine due to medium-confidence findings."""

    item_id: str
    doc_id: str
    filename: str
    clearance: ClearanceLevel
    raw_text: str
    redacted_preview: str
    flagged_spans: list[DetectionSpan]
    applied_redactions: list[RedactionApplied] = Field(default_factory=list)
    status: QuarantineStatus = QuarantineStatus.PENDING
    reviewer: str | None = None
    review_notes: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    reviewed_at: datetime | None = None


class IngestionResult(BaseModel):
    """Full output of Gatekeeper ingestion pipeline before vector store insertion."""

    doc_id: str
    filename: str
    disposition: DocumentDisposition
    clearance: ClearanceLevel
    spans_detected: list[DetectionSpan] = Field(default_factory=list)
    applied_redactions: list[RedactionApplied] = Field(default_factory=list)
    quarantined_spans: list[DetectionSpan] = Field(default_factory=list)
    blocked_spans: list[DetectionSpan] = Field(default_factory=list)
    chunks: list[DocumentChunk] = Field(default_factory=list)
    quarantine_item_id: str | None = None
    reason: str = ""

