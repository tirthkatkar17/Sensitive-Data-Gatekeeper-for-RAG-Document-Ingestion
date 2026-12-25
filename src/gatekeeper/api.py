"""FastAPI endpoints for document ingestion, clearance-filtered retrieval, and review."""

from __future__ import annotations

import hmac
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.engine import URL

from gatekeeper.audit import AuditEntry, InMemoryAuditLog, PgAuditLog
from gatekeeper.detectors.fusion import FusionDetector
from gatekeeper.detectors.rules import RulesDetector
from gatekeeper.development import HashingEmbedder, InMemoryVectorStore
from gatekeeper.embeddings import Embedder, SentenceTransformerEmbedder
from gatekeeper.ingestion import IngestionPipeline
from gatekeeper.models import (
    ClearanceLevel,
    DocumentDisposition,
    IngestionResult,
    ParsedDocument,
    QuarantineStatus,
)
from gatekeeper.parsers.document_parser import parse_bytes
from gatekeeper.rag import AnswerResult, synthesize_cited_answer
from gatekeeper.storage import PgVectorStore

_MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    disposition: DocumentDisposition
    clearance: ClearanceLevel
    detected_categories: list[str]
    redaction_count: int
    quarantined_count: int
    blocked_count: int
    chunk_ids: list[str]
    quarantine_item_id: str | None
    reason: str


class ReviewRequest(BaseModel):
    decision: QuarantineStatus
    reviewer: str = Field(min_length=1, max_length=200)
    notes: str = Field(default="", max_length=2000)


class QuarantineSummary(BaseModel):
    item_id: str
    doc_id: str
    filename: str
    clearance: ClearanceLevel
    flagged_categories: list[str]
    redacted_preview: str
    created_at: str


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10_000)
    top_k: int = Field(default=5, ge=1, le=20)


class QueryResult(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    clearance: ClearanceLevel
    score: float


class QueryResponse(BaseModel):
    results: list[QueryResult]


class DeleteDocumentResponse(BaseModel):
    doc_id: str
    deleted_records: int
    verified_absent: bool


class AuditVerifyResponse(BaseModel):
    valid: bool
    error: str | None = None
    entry_count: int


def _read_api_keys(raw: str | None) -> dict[str, ClearanceLevel]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("GATEKEEPER_API_KEYS must be a JSON object") from exc
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("GATEKEEPER_API_KEYS must be a non-empty JSON object")
    keys: dict[str, ClearanceLevel] = {}
    for token, clearance in parsed.items():
        if not isinstance(token, str) or not token.strip():
            raise ValueError("API key values must be non-empty strings")
        keys[token] = ClearanceLevel(clearance)
    return keys


def _response(result: IngestionResult) -> IngestResponse:
    return IngestResponse(
        doc_id=result.doc_id,
        filename=result.filename,
        disposition=result.disposition,
        clearance=result.clearance,
        detected_categories=sorted({span.category for span in result.spans_detected}),
        redaction_count=len(result.applied_redactions),
        quarantined_count=len(result.quarantined_spans),
        blocked_count=len(result.blocked_spans),
        chunk_ids=[chunk.chunk_id for chunk in result.chunks],
        quarantine_item_id=result.quarantine_item_id,
        reason=result.reason,
    )


def create_app(
    pipeline: IngestionPipeline | None = None,
    vector_store: Any | None = None,
    embedder: Embedder | None = None,
    api_keys: dict[str, ClearanceLevel] | None = None,
    audit_log: Any | None = None,
) -> FastAPI:
    """Create an API app; dependencies can be injected for tests and local adapters."""
    ingestion = pipeline or IngestionPipeline(detector=FusionDetector())
    storage_backend = os.getenv("GATEKEEPER_STORAGE", "postgres").casefold()
    embedding_backend = os.getenv("EMBEDDING_BACKEND", "sentence-transformers").casefold()
    dimension = int(os.getenv("EMBEDDING_DIMENSION", "384"))
    database_url: str | URL = os.getenv("DATABASE_URL") or URL.create(
        "postgresql+psycopg",
        username=os.getenv("POSTGRES_USER", "gatekeeper"),
        password=os.getenv("POSTGRES_PASSWORD", "change-this-local-password"),
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "gatekeeper"),
    )
    if vector_store is not None:
        store = vector_store
    elif storage_backend == "postgres":
        store = PgVectorStore(database_url=database_url, dimension=dimension)
    elif storage_backend == "memory":
        store = InMemoryVectorStore(dimension=dimension)
    else:
        raise ValueError(f"Unsupported GATEKEEPER_STORAGE backend: {storage_backend}")

    if embedder is not None:
        text_embedder = embedder
    elif embedding_backend == "sentence-transformers":
        text_embedder = SentenceTransformerEmbedder(
            model_name=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            dimension=dimension,
        )
    elif embedding_backend == "hashing":
        text_embedder = HashingEmbedder(dimension=dimension)
    else:
        raise ValueError(f"Unsupported EMBEDDING_BACKEND: {embedding_backend}")
    configured_keys = (
        _read_api_keys(os.getenv("GATEKEEPER_API_KEYS"))
        if api_keys is None
        else {token: ClearanceLevel(level) for token, level in api_keys.items()}
    )
    if audit_log is not None:
        audit = audit_log
    elif isinstance(store, PgVectorStore):
        audit = PgAuditLog(store.engine)
    else:
        audit = InMemoryAuditLog()
    output_guard = RulesDetector()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        store.initialize()
        audit.initialize()
        yield
        store.close()

    app = FastAPI(
        title="Sensitive-Data Gatekeeper",
        description="Sensitive-data-aware document ingestion and retrieval API.",
        version="0.2.0",
        lifespan=lifespan,
    )

    async def current_clearance(
        x_api_key: Annotated[str | None, Header()] = None,
    ) -> ClearanceLevel:
        if not configured_keys:
            return ClearanceLevel.PUBLIC
        if x_api_key is None:
            raise HTTPException(status_code=401, detail="A valid X-API-Key is required")
        for token, level in configured_keys.items():
            if hmac.compare_digest(token.encode("utf-8"), x_api_key.encode("utf-8")):
                return level
        raise HTTPException(status_code=401, detail="Invalid API key")

    async def require_reviewer(
        clearance: ClearanceLevel = Depends(current_clearance),
    ) -> ClearanceLevel:
        if clearance != ClearanceLevel.RESTRICTED:
            raise HTTPException(status_code=403, detail="Restricted clearance required")
        return clearance

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/documents", response_model=IngestResponse)
    def upload_document(
        file: Annotated[UploadFile, File()],
        clearance: Annotated[ClearanceLevel, Form()] = ClearanceLevel.PUBLIC,
        caller_clearance: ClearanceLevel = Depends(current_clearance),
    ) -> IngestResponse:
        if not configured_keys:
            raise HTTPException(
                status_code=401,
                detail="Configure GATEKEEPER_API_KEYS before enabling document uploads",
            )
        levels = list(ClearanceLevel)
        if levels.index(clearance) > levels.index(caller_clearance):
            raise HTTPException(status_code=403, detail="Cannot ingest above caller clearance")
        raw_bytes = file.file.read(_MAX_UPLOAD_BYTES + 1)
        if len(raw_bytes) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Upload exceeds 10 MiB limit")
        filename = (file.filename or "upload.txt").replace("\\", "/").rsplit("/", 1)[-1]
        try:
            document = parse_bytes(raw_bytes, filename=filename)
        except ValueError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc

        result = ingestion.ingest(document, clearance=clearance)
        if result.disposition == DocumentDisposition.READY:
            vectors = text_embedder.encode([chunk.text for chunk in result.chunks])
            store.replace_document(document, clearance, result.chunks, vectors)
        audit.record(
            event_type=f"document.{result.disposition.value}",
            actor_clearance=caller_clearance.value,
            doc_id=result.doc_id,
            details={
                "filename": result.filename,
                "clearance": clearance.value,
                "detected_categories": sorted({s.category for s in result.spans_detected}),
                "redaction_count": len(result.applied_redactions),
                "chunk_count": len(result.chunks),
            },
        )
        return _response(result)

    @app.delete("/documents/{doc_id}", response_model=DeleteDocumentResponse)
    def delete_document(
        doc_id: str,
        caller_clearance: ClearanceLevel = Depends(require_reviewer),
    ) -> DeleteDocumentResponse:
        if not hasattr(store, "delete_document"):
            raise HTTPException(status_code=501, detail="Store does not support deletion")
        deleted_records = int(store.delete_document(doc_id))
        if hasattr(store, "has_document"):
            verified_absent = not bool(store.has_document(doc_id))
        else:
            probe_vec = text_embedder.encode([doc_id])[0]
            remaining = store.search(probe_vec, ClearanceLevel.RESTRICTED, 100)
            verified_absent = all(row["doc_id"] != doc_id for row in remaining)
        audit.record(
            event_type="document.deleted",
            actor_clearance=caller_clearance.value,
            doc_id=doc_id,
            details={
                "deleted_records": deleted_records,
                "verified_absent": verified_absent,
            },
        )
        return DeleteDocumentResponse(
            doc_id=doc_id,
            deleted_records=deleted_records,
            verified_absent=verified_absent,
        )

    @app.post("/query", response_model=QueryResponse)
    def query_documents(
        request: QueryRequest,
        caller_clearance: ClearanceLevel = Depends(current_clearance),
    ) -> QueryResponse:
        query_vector = text_embedder.encode([request.query])[0]
        rows = store.search(query_vector, caller_clearance, request.top_k)
        audit.record(
            event_type="query.executed",
            actor_clearance=caller_clearance.value,
            details={"top_k": request.top_k, "result_count": len(rows)},
        )
        return QueryResponse(
            results=[
                QueryResult(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    text=row["text"],
                    clearance=ClearanceLevel(row["clearance"]),
                    score=row["score"],
                )
                for row in rows
            ]
        )

    @app.post("/answer", response_model=AnswerResult)
    def answer_question(
        request: QueryRequest,
        caller_clearance: ClearanceLevel = Depends(current_clearance),
    ) -> AnswerResult:
        query_vector = text_embedder.encode([request.query])[0]
        rows = store.search(query_vector, caller_clearance, request.top_k)
        result = synthesize_cited_answer(
            request.query,
            rows,
            output_guard=output_guard,
        )
        audit.record(
            event_type="answer.generated",
            actor_clearance=caller_clearance.value,
            details={
                "top_k": request.top_k,
                "citation_count": len(result.citations),
                "output_blocked_categories": result.output_blocked_categories,
            },
        )
        return result

    @app.get("/audit", response_model=list[AuditEntry])
    def list_audit_entries(
        limit: int = 100,
        _reviewer_clearance: ClearanceLevel = Depends(require_reviewer),
    ) -> list[AuditEntry]:
        bounded = max(1, min(limit, 500))
        return audit.list_entries(limit=bounded)

    @app.get("/audit/verify", response_model=AuditVerifyResponse)
    def verify_audit(
        _reviewer_clearance: ClearanceLevel = Depends(require_reviewer),
    ) -> AuditVerifyResponse:
        valid, error = audit.verify()
        return AuditVerifyResponse(
            valid=valid,
            error=error,
            entry_count=len(audit.list_entries(limit=100_000)),
        )

    @app.get("/quarantine", response_model=list[QuarantineSummary])
    def list_quarantine(
        _reviewer_clearance: ClearanceLevel = Depends(require_reviewer),
    ) -> list[QuarantineSummary]:
        return [
            QuarantineSummary(
                item_id=item.item_id,
                doc_id=item.doc_id,
                filename=item.filename,
                clearance=item.clearance,
                flagged_categories=sorted(
                    {span.category for span in item.flagged_spans}
                ),
                redacted_preview=item.redacted_preview,
                created_at=item.created_at.isoformat(),
            )
            for item in ingestion.pending_reviews()
        ]

    @app.post("/quarantine/{item_id}/review", response_model=IngestResponse)
    def review_quarantine(
        item_id: str,
        request: ReviewRequest,
        _reviewer_clearance: ClearanceLevel = Depends(require_reviewer),
    ) -> IngestResponse:
        try:
            item, document = ingestion.quarantine_queue.get_for_review(item_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Quarantine item not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        try:
            result = ingestion.review(
                item_id,
                request.decision,
                reviewer=request.reviewer,
                notes=request.notes,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if result.disposition == DocumentDisposition.READY:
            vectors = text_embedder.encode([chunk.text for chunk in result.chunks])
            store.replace_document(document, item.clearance, result.chunks, vectors)
        audit.record(
            event_type="quarantine.reviewed",
            actor_clearance=_reviewer_clearance.value,
            doc_id=result.doc_id,
            details={
                "item_id": item_id,
                "decision": request.decision.value,
                "reviewer": request.reviewer,
                "disposition": result.disposition.value,
                "chunk_count": len(result.chunks),
            },
        )
        return _response(result)

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run(
        "gatekeeper.api:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
