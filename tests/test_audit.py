"""Tests for the append-only SHA-256 hash-chained audit log."""

from gatekeeper.audit import GENESIS_HASH, InMemoryAuditLog, verify_audit_chain


def test_audit_log_forms_valid_hash_chain():
    log = InMemoryAuditLog()
    e1 = log.record("document.ready", "internal", doc_id="doc-1", details={"redactions": 2})
    e2 = log.record("query.executed", "public", details={"top_k": 5, "result_count": 1})
    e3 = log.record("document.deleted", "restricted", doc_id="doc-1", details={"deleted_records": 3})

    assert e1.prev_hash == GENESIS_HASH
    assert e2.prev_hash == e1.entry_hash
    assert e3.prev_hash == e2.entry_hash

    valid, error = log.verify()
    assert valid is True
    assert error is None


def test_audit_log_detects_tampering_and_sequence_gaps():
    log = InMemoryAuditLog()
    e1 = log.record("document.ready", "internal", doc_id="doc-1", details={"redactions": 2})
    e2 = log.record("document.deleted", "restricted", doc_id="doc-1", details={"deleted_records": 2})

    # Tamper with details field -> hash mismatch must be detected
    tampered = e1.model_copy(update={"details": {"redactions": 0}})
    valid, error = verify_audit_chain([tampered, e2])
    assert valid is False
    assert error is not None and "Tampered entry_hash" in error

    # Drop an entry -> sequence gap must be detected
    valid, error = verify_audit_chain([e2])
    assert valid is False
    assert error is not None and "Sequence gap" in error
