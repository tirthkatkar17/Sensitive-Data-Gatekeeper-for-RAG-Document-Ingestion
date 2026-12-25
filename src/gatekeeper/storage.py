"""PostgreSQL/pgvector storage for redacted chunks with clearance-filtered search."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Column,
    JSON,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    select,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine, URL

from gatekeeper.models import ClearanceLevel, DocumentChunk, ParsedDocument

_CLEARANCE_ORDER = (
    ClearanceLevel.PUBLIC,
    ClearanceLevel.INTERNAL,
    ClearanceLevel.CONFIDENTIAL,
    ClearanceLevel.RESTRICTED,
)


def allowed_clearances(clearance: ClearanceLevel) -> tuple[str, ...]:
    """Return all clearance levels a caller may retrieve, in policy order."""
    try:
        max_index = _CLEARANCE_ORDER.index(ClearanceLevel(clearance))
    except ValueError as exc:
        raise ValueError(f"Unknown clearance level: {clearance}") from exc
    return tuple(level.value for level in _CLEARANCE_ORDER[: max_index + 1])


class PgVectorStore:
    """Persist document chunks and enforce ACL in the vector-search SQL query."""

    def __init__(
        self,
        database_url: str | URL,
        dimension: int = 384,
        engine: Engine | None = None,
    ) -> None:
        if dimension < 1:
            raise ValueError("Embedding dimension must be positive")
        self.dimension = dimension
        self.engine = engine or create_engine(database_url, pool_pre_ping=True)
        metadata = MetaData()
        self.documents = Table(
            "gatekeeper_documents",
            metadata,
            Column("doc_id", String(255), primary_key=True),
            Column("filename", String(1024), nullable=False),
            Column("clearance", String(32), nullable=False),
            Column("created_at", DateTime(timezone=True), nullable=False),
            Column("metadata", JSON, nullable=False),
        )
        self.chunks = Table(
            "gatekeeper_chunks",
            metadata,
            Column("chunk_id", String(512), primary_key=True),
            Column(
                "doc_id",
                String(255),
                ForeignKey("gatekeeper_documents.doc_id", ondelete="CASCADE"),
                nullable=False,
                index=True,
            ),
            Column("chunk_index", Integer, nullable=False),
            Column("text", Text, nullable=False),
            Column("clearance", String(32), nullable=False, index=True),
            Column("redaction_status", String(32), nullable=False),
            Column("redaction_count", Integer, nullable=False),
            Column("metadata", JSON, nullable=False),
            Column("embedding", Vector(dimension), nullable=False),
            Index(
                "ix_gatekeeper_chunks_embedding_hnsw",
                "embedding",
                postgresql_using="hnsw",
                postgresql_ops={"embedding": "vector_cosine_ops"},
            ),
        )
        self.metadata = metadata

    def initialize(self) -> None:
        """Enable pgvector and create tables; fail loudly if the DB is unavailable."""
        with self.engine.begin() as connection:
            connection.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector")
            self.metadata.create_all(connection)

    def replace_document(
        self,
        document: ParsedDocument,
        clearance: ClearanceLevel,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")
        requested_clearance = ClearanceLevel(clearance)
        if any(chunk.doc_id != document.doc_id for chunk in chunks):
            raise ValueError("All chunks must belong to the document being replaced")
        if any(chunk.clearance != requested_clearance for chunk in chunks):
            raise ValueError("All chunks must match the document clearance")
        if any(len(vector) != self.dimension for vector in embeddings):
            raise ValueError(f"All embeddings must have {self.dimension} dimensions")

        now = datetime.now(timezone.utc)
        document_values = {
            "doc_id": document.doc_id,
            "filename": document.filename,
            "clearance": requested_clearance.value,
            "created_at": now,
            "metadata": document.metadata,
        }
        with self.engine.begin() as connection:
            statement = insert(self.documents).values(**document_values)
            connection.execute(
                statement.on_conflict_do_update(
                    index_elements=[self.documents.c.doc_id],
                    set_={
                        "filename": statement.excluded.filename,
                        "clearance": statement.excluded.clearance,
                        "created_at": statement.excluded.created_at,
                        "metadata": statement.excluded.metadata,
                    },
                )
            )
            connection.execute(
                delete(self.chunks).where(self.chunks.c.doc_id == document.doc_id)
            )
            if chunks:
                connection.execute(
                    insert(self.chunks),
                    [
                        {
                            "chunk_id": chunk.chunk_id,
                            "doc_id": chunk.doc_id,
                            "chunk_index": chunk.chunk_index,
                            "text": chunk.text,
                            "clearance": chunk.clearance.value,
                            "redaction_status": chunk.redaction_status.value,
                            "redaction_count": chunk.redaction_count,
                            "metadata": chunk.metadata,
                            "embedding": vector,
                        }
                        for chunk, vector in zip(chunks, embeddings)
                    ],
                )

    def search(
        self,
        query_embedding: list[float],
        clearance: ClearanceLevel,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if len(query_embedding) != self.dimension:
            raise ValueError(f"Query embedding must have {self.dimension} dimensions")
        if not 1 <= limit <= 100:
            raise ValueError("Search limit must be between 1 and 100")

        distance = self.chunks.c.embedding.cosine_distance(query_embedding)
        statement = (
            select(
                self.chunks.c.chunk_id,
                self.chunks.c.doc_id,
                self.chunks.c.chunk_index,
                self.chunks.c.text,
                self.chunks.c.clearance,
                self.chunks.c.redaction_status,
                distance.label("distance"),
            )
            .where(self.chunks.c.clearance.in_(allowed_clearances(clearance)))
            .order_by(distance)
            .limit(limit)
        )
        with self.engine.connect() as connection:
            rows = connection.execute(statement).mappings().all()
        return [
            {
                **dict(row),
                "score": 1.0 - float(row["distance"]),
            }
            for row in rows
        ]

    def delete_document(self, doc_id: str) -> int:
        """Delete a document and its chunks/embeddings (right to be forgotten)."""
        with self.engine.begin() as connection:
            chunk_res = connection.execute(
                delete(self.chunks).where(self.chunks.c.doc_id == doc_id)
            )
            doc_res = connection.execute(
                delete(self.documents).where(self.documents.c.doc_id == doc_id)
            )
        return int(chunk_res.rowcount or 0) + int(doc_res.rowcount or 0)

    def has_document(self, doc_id: str) -> bool:
        """Return True if either the document record or any of its chunks remain."""
        with self.engine.connect() as connection:
            doc_hit = connection.execute(
                select(self.documents.c.doc_id).where(self.documents.c.doc_id == doc_id).limit(1)
            ).first()
            if doc_hit is not None:
                return True
            chunk_hit = connection.execute(
                select(self.chunks.c.chunk_id).where(self.chunks.c.doc_id == doc_id).limit(1)
            ).first()
            return chunk_hit is not None + int(doc_res.rowcount or 0)

    def close(self) -> None:
        self.engine.dispose()
