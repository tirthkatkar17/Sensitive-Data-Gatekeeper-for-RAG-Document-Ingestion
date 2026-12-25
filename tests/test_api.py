from fastapi.testclient import TestClient

from gatekeeper.api import create_app
from gatekeeper.development import HashingEmbedder, InMemoryVectorStore
from gatekeeper.models import ClearanceLevel, QuarantineStatus


class FakeEmbedder:
    dimension = 384

    def encode(self, texts):
        return [[0.0] * self.dimension for _ in texts]


class FakeStore:
    def __init__(self):
        self.documents = []
        self.clearance_queries = []

    def initialize(self):
        return None

    def close(self):
        return None

    def replace_document(self, document, clearance, chunks, embeddings):
        self.documents.append((document, clearance, chunks, embeddings))

    def search(self, query_embedding, clearance, limit):
        self.clearance_queries.append(clearance)
        return [
            {
                "chunk_id": "chunk-1",
                "doc_id": "doc-1",
                "text": "Redacted demo result",
                "clearance": "public",
                "score": 0.9,
            }
        ][:limit]


def make_client():
    store = FakeStore()
    app = create_app(
        vector_store=store,
        embedder=FakeEmbedder(),
        api_keys={
            "public-token": ClearanceLevel.PUBLIC,
            "admin-token": ClearanceLevel.RESTRICTED,
        },
    )
    return TestClient(app), store


def test_upload_redacts_before_persisting_and_does_not_return_detected_values():
    client, store = make_client()
    with client:
        response = client.post(
            "/documents",
            headers={"X-API-Key": "public-token"},
            data={"clearance": "public"},
            files={
                "file": (
                    "billing.txt",
                    b"Billing card: 4111111111111111",
                    "text/plain",
                )
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["disposition"] == "ready"
    assert body["detected_categories"] == ["CREDIT_CARD"]
    assert "4111111111111111" not in response.text
    assert len(store.documents) == 1
    stored_text = "\n".join(chunk.text for chunk in store.documents[0][2])
    assert "4111111111111111" not in stored_text
    assert "[REDACTED:CREDIT_CARD]" in stored_text


def test_user_cannot_assign_or_query_above_api_key_clearance():
    client, store = make_client()
    with client:
        denied_upload = client.post(
            "/documents",
            headers={"X-API-Key": "public-token"},
            data={"clearance": "restricted"},
            files={"file": ("doc.txt", b"public text", "text/plain")},
        )
        denied_query = client.post(
            "/query",
            headers={"X-API-Key": "unknown"},
            json={"query": "find restricted data"},
        )
        allowed_query = client.post(
            "/query",
            headers={"X-API-Key": "public-token"},
            json={"query": "find public data"},
        )

    assert denied_upload.status_code == 403
    assert denied_query.status_code == 401
    assert allowed_query.status_code == 200
    assert store.clearance_queries == [ClearanceLevel.PUBLIC]


def test_upload_requires_explicit_api_key_configuration():
    store = FakeStore()
    app = create_app(vector_store=store, embedder=FakeEmbedder(), api_keys={})
    with TestClient(app) as client:
        response = client.post(
            "/documents",
            data={"clearance": "public"},
            files={"file": ("doc.txt", b"public text", "text/plain")},
        )

    assert response.status_code == 401
    assert store.documents == []


def test_quarantine_review_requires_restricted_key_and_never_returns_raw_text():
    client, store = make_client()
    with client:
        queued = client.post(
            "/documents",
            headers={"X-API-Key": "admin-token"},
            data={"clearance": "internal"},
            files={
                "file": (
                    "onboarding.txt",
                    b"Employee Name: Alice Smith",
                    "text/plain",
                )
            },
        )
        item_id = queued.json()["quarantine_item_id"]
        denied = client.get(
            "/quarantine", headers={"X-API-Key": "public-token"}
        )
        pending = client.get(
            "/quarantine", headers={"X-API-Key": "admin-token"}
        )
        reviewed = client.post(
            f"/quarantine/{item_id}/review",
            headers={"X-API-Key": "admin-token"},
            json={
                "decision": QuarantineStatus.APPROVED_REDACT.value,
                "reviewer": "admin",
                "notes": "Confirmed test entity",
            },
        )

    assert queued.status_code == 200
    assert queued.json()["disposition"] == "quarantined"
    assert denied.status_code == 403, denied.text
    assert pending.status_code == 200
    assert "raw_text" not in pending.text
    assert "Alice Smith" not in pending.text
    assert reviewed.status_code == 200
    assert reviewed.json()["disposition"] == "ready"
    assert len(store.documents) == 1


def test_local_memory_backends_support_upload_and_clearance_filtered_query():
    store = InMemoryVectorStore()
    app = create_app(
        vector_store=store,
        embedder=HashingEmbedder(),
        api_keys={
            "reader": ClearanceLevel.PUBLIC,
            "restricted": ClearanceLevel.RESTRICTED,
        },
    )
    with TestClient(app) as client:
        uploaded = client.post(
            "/documents",
            headers={"X-API-Key": "reader"},
            data={"clearance": "public"},
            files={
                "file": (
                    "release.txt",
                    b"Public release about vector retrieval.",
                    "text/plain",
                )
            },
        )
        queried = client.post(
            "/query",
            headers={"X-API-Key": "reader"},
            json={"query": "vector retrieval", "top_k": 3},
        )

    assert uploaded.status_code == 200
    assert uploaded.json()["disposition"] == "ready"
    assert queried.status_code == 200
    assert queried.json()["results"][0]["text"].startswith("Public release")


def test_delete_document_answer_citations_and_audit_chain_verification():
    store = InMemoryVectorStore()
    app = create_app(
        vector_store=store,
        embedder=HashingEmbedder(),
        api_keys={
            "reader": ClearanceLevel.PUBLIC,
            "admin": ClearanceLevel.RESTRICTED,
        },
    )
    with TestClient(app) as client:
        uploaded = client.post(
            "/documents",
            headers={"X-API-Key": "admin"},
            data={"clearance": "public"},
            files={
                "file": (
                    "notes.md",
                    b"Median P50 retrieval latency is 18 ms.",
                    "text/plain",
                )
            },
        )
        doc_id = uploaded.json()["doc_id"]

        answered = client.post(
            "/answer",
            headers={"X-API-Key": "reader"},
            json={"query": "What is the median P50 latency?", "top_k": 3},
        )
        assert answered.status_code == 200
        assert "18 ms" in answered.json()["answer"]
        assert answered.json()["citations"][0]["doc_id"] == doc_id

        # Non-restricted caller cannot view audit log or delete documents
        assert client.get("/audit", headers={"X-API-Key": "reader"}).status_code == 403
        assert client.delete(f"/documents/{doc_id}", headers={"X-API-Key": "reader"}).status_code == 403

        deleted = client.delete(f"/documents/{doc_id}", headers={"X-API-Key": "admin"})
        assert deleted.status_code == 200
        assert deleted.json()["verified_absent"] is True
        assert deleted.json()["deleted_records"] >= 2

        after_delete = client.post(
            "/query",
            headers={"X-API-Key": "admin"},
            json={"query": "median P50 latency", "top_k": 5},
        )
        assert after_delete.json()["results"] == []

        audit_entries = client.get("/audit", headers={"X-API-Key": "admin"})
        assert audit_entries.status_code == 200
        assert len(audit_entries.json()) >= 4

        verify = client.get("/audit/verify", headers={"X-API-Key": "admin"})
        assert verify.status_code == 200
        assert verify.json()["valid"] is True

