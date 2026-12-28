"""Document scanning, policy enforcement, chunk re-scanning, and review queue."""

from __future__ import annotations

from datetime import datetime, timezone
from threading import RLock
from uuid import uuid4

from gatekeeper.config import PolicyConfig, load_policy
from gatekeeper.detectors.fusion import FusionDetector
from gatekeeper.models import (
    ClearanceLevel,
    DetectionSpan,
    DocumentChunk,
    DocumentDisposition,
    ParsedDocument,
    PolicyAction,
    QuarantineItem,
    QuarantineStatus,
    RedactionApplied,
    RedactionStatus,
    IngestionResult,
)


def _canonical_text(value: str) -> str:
    return " ".join(value.casefold().split())


class QuarantineReviewQueue:
    """Thread-safe in-memory store for documents awaiting human review."""

    def __init__(self) -> None:
        self._items: dict[str, QuarantineItem] = {}
        self._documents: dict[str, ParsedDocument] = {}
        self._lock = RLock()

    def add(self, item: QuarantineItem, document: ParsedDocument) -> None:
        with self._lock:
            self._items[item.item_id] = item
            self._documents[item.item_id] = document

    def pending(self) -> list[QuarantineItem]:
        with self._lock:
            return [
                item.model_copy(deep=True)
                for item in self._items.values()
                if item.status == QuarantineStatus.PENDING
            ]

    def get_for_review(self, item_id: str) -> tuple[QuarantineItem, ParsedDocument]:
        with self._lock:
            item = self._items.get(item_id)
            document = self._documents.get(item_id)
            if item is None or document is None:
                raise KeyError(f"Unknown quarantine item: {item_id}")
            if item.status != QuarantineStatus.PENDING:
                raise ValueError(f"Quarantine item {item_id} has already been reviewed")
            return item.model_copy(deep=True), document.model_copy(deep=True)

    def complete(
        self,
        item_id: str,
        status: QuarantineStatus,
        reviewer: str,
        notes: str,
    ) -> None:
        with self._lock:
            item = self._items[item_id]
            if item.status != QuarantineStatus.PENDING:
                raise ValueError(f"Quarantine item {item_id} has already been reviewed")
            item.status = status
            item.reviewer = reviewer
            item.review_notes = notes
            item.reviewed_at = datetime.now(timezone.utc)


class IngestionPipeline:
    """Scan documents, redact policy-approved spans, and emit rescanned chunks."""

    def __init__(
        self,
        detector: FusionDetector | None = None,
        policy: PolicyConfig | None = None,
        quarantine_queue: QuarantineReviewQueue | None = None,
    ) -> None:
        self.detector = detector or FusionDetector()
        self.policy = policy or load_policy()
        self.quarantine_queue = quarantine_queue or QuarantineReviewQueue()

    def ingest(
        self,
        document: ParsedDocument,
        clearance: ClearanceLevel = ClearanceLevel.INTERNAL,
    ) -> IngestionResult:
        return self._ingest(document, clearance, {})

    def pending_reviews(self) -> list[QuarantineItem]:
        return self.quarantine_queue.pending()

    def review(
        self,
        item_id: str,
        decision: QuarantineStatus,
        reviewer: str,
        notes: str = "",
    ) -> IngestionResult:
        decision = QuarantineStatus(decision)
        reviewer = reviewer.strip()
        if not reviewer.strip():
            raise ValueError("reviewer must not be empty")
        if decision not in {
            QuarantineStatus.APPROVED_REDACT,
            QuarantineStatus.APPROVED_ALLOW,
            QuarantineStatus.REJECTED,
        }:
            raise ValueError("Review decision must approve redaction, approve allow, or reject")

        item, document = self.quarantine_queue.get_for_review(item_id)
        if decision == QuarantineStatus.REJECTED:
            result = IngestionResult(
                doc_id=item.doc_id,
                filename=item.filename,
                disposition=DocumentDisposition.BLOCKED,
                clearance=item.clearance,
                spans_detected=item.flagged_spans,
                quarantined_spans=item.flagged_spans,
                reason="Document rejected during quarantine review",
            )
        else:
            override_action = (
                PolicyAction.REDACT
                if decision == QuarantineStatus.APPROVED_REDACT
                else PolicyAction.ALLOW
            )
            overrides = {
                (span.category, _canonical_text(span.text)): override_action
                for span in item.flagged_spans
            }
            result = self._ingest(document, item.clearance, overrides)

        self.quarantine_queue.complete(item_id, decision, reviewer, notes)
        return result

    def _ingest(
        self,
        document: ParsedDocument,
        clearance: ClearanceLevel,
        overrides: dict[tuple[str, str], PolicyAction],
    ) -> IngestionResult:
        detected = self.detector.detect(document.text)
        redactions: list[RedactionApplied] = []
        entity_ids: dict[tuple[str, str], int] = {}
        actions = {
            id(span): overrides.get(
                (span.category, _canonical_text(span.text)),
                self.policy.action_for(span.category, span.confidence),
            )
            for span in detected
        }
        blocked = [span for span in detected if actions[id(span)] == PolicyAction.BLOCK]
        if blocked:
            return IngestionResult(
                doc_id=document.doc_id,
                filename=document.filename,
                disposition=DocumentDisposition.BLOCKED,
                clearance=clearance,
                spans_detected=detected,
                blocked_spans=blocked,
                reason="Document contains a high-confidence blocked category",
            )

        to_redact = [span for span in detected if actions[id(span)] == PolicyAction.REDACT]
        working_text, applied, applied_post_ranges = _redact_spans_with_ranges(
            document.text, to_redact, self.policy, entity_ids
        )
        redactions.extend(applied)
        to_quarantine = [
            span for span in detected if actions[id(span)] == PolicyAction.QUARANTINE
        ]
        if to_quarantine:
            return self._quarantine(
                document,
                clearance,
                detected,
                to_quarantine,
                redactions,
            )

        chunks: list[DocumentChunk] = []
        chunk_findings: list[DetectionSpan] = []
        quarantine_findings: list[DetectionSpan] = []
        blocked_findings: list[DetectionSpan] = []
        for index, (start, end) in enumerate(_chunk_ranges(
            len(working_text),
            self.policy.chunking.chunk_size_chars,
            self.policy.chunking.chunk_overlap_chars,
        )):
            chunk_text = working_text[start:end]
            findings: list[DetectionSpan] = []
            chunk_redactions: list[RedactionApplied] = []
            for _ in range(3):
                local_findings = self.detector.detect(chunk_text)
                findings.extend(_offset_spans(local_findings, start))
                local_actions = [
                    overrides.get(
                        (span.category, _canonical_text(span.text)),
                        self.policy.action_for(span.category, span.confidence),
                    )
                    for span in local_findings
                ]
                blocked_findings.extend(
                    _offset_spans([span], start)[0]
                    for span, action in zip(local_findings, local_actions)
                    if action == PolicyAction.BLOCK
                )
                quarantine_findings.extend(
                    _offset_spans([span], start)[0]
                    for span, action in zip(local_findings, local_actions)
                    if action == PolicyAction.QUARANTINE
                )
                if blocked_findings or quarantine_findings:
                    break

                local_redactions = [
                    span
                    for span, action in zip(local_findings, local_actions)
                    if action == PolicyAction.REDACT
                ]
                if not local_redactions:
                    break
                chunk_text, applied_chunk = _redact_spans(
                    chunk_text, local_redactions, self.policy, entity_ids
                )
                chunk_redactions.extend(
                    _offset_redactions(applied_chunk, start)
                )
            else:
                remaining = self.detector.detect(chunk_text)
                for span in remaining:
                    action = overrides.get(
                        (span.category, _canonical_text(span.text)),
                        self.policy.action_for(span.category, span.confidence),
                    )
                    if action == PolicyAction.BLOCK:
                        blocked_findings.append(_offset_spans([span], start)[0])
                    elif action == PolicyAction.QUARANTINE or action == PolicyAction.REDACT:
                        quarantine_findings.append(_offset_spans([span], start)[0])

            if blocked_findings or quarantine_findings:
                break

            chunk_findings.extend(findings)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document.doc_id}-chunk-{index:04d}",
                    doc_id=document.doc_id,
                    chunk_index=index,
                    start_char=start,
                    end_char=end,
                    text=chunk_text,
                    clearance=clearance,
                    redaction_status=(
                        RedactionStatus.REDACTED
                        if chunk_redactions
                        or any(
                            post_start < end and start < post_end
                            for post_start, post_end in applied_post_ranges
                        )
                        else RedactionStatus.CLEAN
                    ),
                    redaction_count=len(chunk_redactions)
                    + sum(
                        1
                        for post_start, post_end in applied_post_ranges
                        if post_start < end and start < post_end
                    ),
                    rescan_findings=findings,
                )
            )
            redactions.extend(chunk_redactions)

        if blocked_findings:
            return IngestionResult(
                doc_id=document.doc_id,
                filename=document.filename,
                disposition=DocumentDisposition.BLOCKED,
                clearance=clearance,
                spans_detected=detected,
                applied_redactions=redactions,
                blocked_spans=_deduplicate_spans(blocked_findings),
                reason="Chunk re-scan found a blocked category",
            )
        if quarantine_findings:
            sanitized_doc = document.model_copy(update={"text": working_text})
            return self._quarantine(
                sanitized_doc,
                clearance,
                detected + chunk_findings,
                _deduplicate_spans(quarantine_findings),
                redactions,
                preview_text=working_text,
            )

        return IngestionResult(
            doc_id=document.doc_id,
            filename=document.filename,
            disposition=DocumentDisposition.READY,
            clearance=clearance,
            spans_detected=detected + chunk_findings,
            applied_redactions=redactions,
            chunks=chunks,
        )

    def _quarantine(
        self,
        document: ParsedDocument,
        clearance: ClearanceLevel,
        detected: list[DetectionSpan],
        flagged: list[DetectionSpan],
        applied_redactions: list[RedactionApplied],
        preview_text: str | None = None,
    ) -> IngestionResult:
        if preview_text is None:
            preview_spans = _deduplicate_spans(
                [
                    *flagged,
                    *[
                        span
                        for span in detected
                        if self.policy.action_for(span.category, span.confidence)
                        == PolicyAction.REDACT
                    ],
                ]
            )
            preview, _ = _redact_spans(document.text, preview_spans, self.policy, {})
        else:
            preview, _ = _redact_spans(preview_text, flagged, self.policy, {})
        item = QuarantineItem(
            item_id=str(uuid4()),
            doc_id=document.doc_id,
            filename=document.filename,
            clearance=clearance,
            raw_text=document.text,
            redacted_preview=preview,
            flagged_spans=flagged,
            applied_redactions=applied_redactions,
        )
        self.quarantine_queue.add(item, document)
        return IngestionResult(
            doc_id=document.doc_id,
            filename=document.filename,
            disposition=DocumentDisposition.QUARANTINED,
            clearance=clearance,
            spans_detected=detected,
            applied_redactions=applied_redactions,
            quarantined_spans=flagged,
            quarantine_item_id=item.item_id,
            reason="Document withheld pending human review",
        )


def _chunk_ranges(length: int, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    if not length:
        return []
    step = chunk_size - overlap
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < length:
        end = min(start + chunk_size, length)
        ranges.append((start, end))
        if end == length:
            break
        start += step
    return ranges


def _redact_spans_with_ranges(
    text: str,
    spans: list[DetectionSpan],
    policy: PolicyConfig,
    entity_ids: dict[tuple[str, str], int],
) -> tuple[str, list[RedactionApplied], list[tuple[int, int]]]:
    """Redact spans and also return each placeholder's (start, end) range in the redacted text."""
    ordered = sorted(spans, key=lambda span: (span.start, span.end))
    previous_end = 0
    replacements: list[tuple[DetectionSpan, str]] = []
    applied: list[RedactionApplied] = []
    for span in ordered:
        if span.end > len(text) or text[span.start : span.end] != span.text:
            raise ValueError(
                f"Detector returned invalid offsets for {span.category} span at {span.start}:{span.end}"
            )
        if span.start < previous_end:
            raise ValueError("Detector returned overlapping spans after overlap resolution")
        previous_end = span.end
        if span.category in {"PERSON", "ORG", "LOC"}:
            key = (span.category, _canonical_text(span.text))
            if key not in entity_ids:
                entity_ids[key] = 1 + sum(
                    1 for category, _ in entity_ids if category == span.category
                )
            placeholder = f"[{span.category}_{entity_ids[key]}]"
        else:
            placeholder = policy.placeholder_for(span.category)
        replacements.append((span, placeholder))
        applied.append(
            RedactionApplied(
                start=span.start,
                end=span.end,
                category=span.category,
                placeholder=placeholder,
                confidence=span.confidence,
                detector=span.detector,
                reason=span.reason,
            )
        )
    redacted = text
    for span, placeholder in reversed(replacements):
        redacted = redacted[: span.start] + placeholder + redacted[span.end :]

    post_ranges: list[tuple[int, int]] = []
    shift = 0
    for span, placeholder in replacements:
        new_start = span.start + shift
        new_end = new_start + len(placeholder)
        post_ranges.append((new_start, new_end))
        shift += len(placeholder) - (span.end - span.start)

    return redacted, applied, post_ranges


def _redact_spans(
    text: str,
    spans: list[DetectionSpan],
    policy: PolicyConfig,
    entity_ids: dict[tuple[str, str], int],
) -> tuple[str, list[RedactionApplied]]:
    redacted, applied, _ = _redact_spans_with_ranges(text, spans, policy, entity_ids)
    return redacted, applied


def _offset_spans(spans: list[DetectionSpan], offset: int) -> list[DetectionSpan]:
    return [
        span.model_copy(update={"start": span.start + offset, "end": span.end + offset})
        for span in spans
    ]


def _offset_redactions(
    redactions: list[RedactionApplied], offset: int
) -> list[RedactionApplied]:
    return [
        redaction.model_copy(
            update={"start": redaction.start + offset, "end": redaction.end + offset}
        )
        for redaction in redactions
    ]


def _deduplicate_spans(spans: list[DetectionSpan]) -> list[DetectionSpan]:
    unique: dict[tuple[int, int, str], DetectionSpan] = {}
    for span in spans:
        unique[(span.start, span.end, span.category)] = span
    return list(unique.values())
