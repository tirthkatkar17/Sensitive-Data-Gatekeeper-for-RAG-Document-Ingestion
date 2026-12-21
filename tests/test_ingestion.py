import pytest

from gatekeeper.config import load_policy
from gatekeeper.detectors.fusion import FusionDetector
from gatekeeper.detectors.ner import NerDetector
from gatekeeper.detectors.rules import RulesDetector
from gatekeeper.ingestion import IngestionPipeline
from gatekeeper.models import (
    ClearanceLevel,
    DocumentDisposition,
    ParsedDocument,
    QuarantineStatus,
)


def make_pipeline(chunk_size: int = 800, overlap: int = 150) -> IngestionPipeline:
    policy = load_policy()
    policy.chunking.chunk_size_chars = chunk_size
    policy.chunking.chunk_overlap_chars = overlap
    detector = FusionDetector(
        rules_detector=RulesDetector(),
        ner_detector=NerDetector(backend="contextual"),
    )
    return IngestionPipeline(detector=detector, policy=policy)


def parsed(text: str) -> ParsedDocument:
    return ParsedDocument(
        doc_id="test-doc",
        filename="test.txt",
        file_type="txt",
        text=text,
    )


def test_document_scan_redacts_sensitive_values_and_preserves_person_coreference():
    pipeline = make_pipeline()
    text = (
        "Employee Name: Alice Smith\n"
        "Alice Smith has billing card 4111111111111111."
    )

    result = pipeline.ingest(parsed(text))

    assert result.disposition == DocumentDisposition.READY
    combined = "\n".join(chunk.text for chunk in result.chunks)
    assert combined.count("[PERSON_1]") == 2
    assert "Alice Smith" not in combined
    assert "[REDACTED:CREDIT_CARD]" in combined
    assert "4111111111111111" not in combined


def test_document_scan_catches_sensitive_span_crossing_chunk_boundary():
    pipeline = make_pipeline(chunk_size=100, overlap=20)
    secret = "4111111111111111"
    text = "x" * 91 + secret + " end"

    result = pipeline.ingest(parsed(text))

    assert result.disposition == DocumentDisposition.READY
    assert len(result.chunks) > 1
    assert all(secret not in chunk.text for chunk in result.chunks)
    assert any("[REDACTED:CREDIT_CARD]" in chunk.text for chunk in result.chunks)


def test_quarantine_withholds_chunks_until_review_approves_redaction():
    pipeline = make_pipeline()
    result = pipeline.ingest(parsed("Employee Name: Alice Smith"))

    assert result.disposition == DocumentDisposition.QUARANTINED
    assert result.chunks == []
    assert result.quarantine_item_id is not None
    pending = pipeline.pending_reviews()
    assert len(pending) == 1
    assert "Alice Smith" not in pending[0].redacted_preview
    assert pending[0].raw_text == "Employee Name: Alice Smith"

    reviewed = pipeline.review(
        result.quarantine_item_id,
        QuarantineStatus.APPROVED_REDACT,
        reviewer="reviewer-1",
        notes="Confirmed identity should be redacted",
    )

    assert reviewed.disposition == DocumentDisposition.READY
    assert all("Alice Smith" not in chunk.text for chunk in reviewed.chunks)
    assert "[PERSON_1]" in "\n".join(chunk.text for chunk in reviewed.chunks)
    assert pipeline.pending_reviews() == []
    with pytest.raises(ValueError, match="already been reviewed"):
        pipeline.review(
            result.quarantine_item_id,
            QuarantineStatus.APPROVED_ALLOW,
            reviewer="reviewer-2",
        )


def test_quarantine_can_reject_document_without_emitting_chunks():
    pipeline = make_pipeline()
    result = pipeline.ingest(parsed("Employee Name: Alice Smith"))
    assert result.quarantine_item_id

    rejected = pipeline.review(
        result.quarantine_item_id,
        QuarantineStatus.REJECTED,
        reviewer="reviewer-1",
    )

    assert rejected.disposition == DocumentDisposition.BLOCKED
    assert rejected.chunks == []
    assert rejected.clearance == ClearanceLevel.INTERNAL


def test_location_detection_is_quarantined_then_coreference_redacted():
    pipeline = make_pipeline()
    result = pipeline.ingest(parsed("Office Location: Seattle"))

    assert result.disposition == DocumentDisposition.QUARANTINED
    item = pipeline.pending_reviews()[0]
    assert [(span.category, span.text) for span in item.flagged_spans] == [("LOC", "Seattle")]
    assert "Seattle" not in item.redacted_preview

    reviewed = pipeline.review(
        item.item_id,
        QuarantineStatus.APPROVED_REDACT,
        reviewer="reviewer-1",
    )

    assert reviewed.disposition == DocumentDisposition.READY
    assert "[LOC_1]" in "\n".join(chunk.text for chunk in reviewed.chunks)


def test_block_policy_prevents_chunk_creation_for_private_key():
    pipeline = make_pipeline()
    text = (
        "-----BEGIN PRIVATE KEY-----\n"
        "synthetic private key material\n"
        "-----END PRIVATE KEY-----"
    )

    result = pipeline.ingest(parsed(text))

    assert result.disposition == DocumentDisposition.BLOCKED
    assert result.chunks == []
    assert result.blocked_spans[0].category == "PRIVATE_KEY"
