"""Local-only in-memory adapters for running the API without PostgreSQL or model downloads."""

from __future__ import annotations

import hashlib
import math
import re
from threading import RLock
from typing import Any

from gatekeeper.models import ClearanceLevel, DocumentChunk, ParsedDocument
from gatekeeper.storage import allowed_clearances

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class HashingEmbedder:
    """Create deterministic signed feature-hash embeddings without external model files."""

    def __init__(self, dimension: int = 384) -> None:
        if dimension < 1:
            raise ValueError("Embedding dimension must be positive")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimension
            features = _TOKEN_RE.findall(text.casefold())
            features.extend(
                text.casefold()[index : index + 3]
                for index in range(max(0, len(text) - 2))
                if text[index : index + 3].strip()
            )
            if not features:
                features = [text.casefold() or "<empty>"]
            for feature in features:
                digest = hashlib.sha256(feature.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self.dimension
                vector[index] += 1.0 if digest[4] & 1 else -1.0
            norm = math.sqrt(sum(value * value for value in vector))
            vectors.append(
                [value / norm for value in vector] if norm else vector
            )
        return vectors


class InMemoryVectorStore:
    """Process-local development store; data disappears when the API stops."""

    def __init__(self, dimension: int = 384) -> None:
        if dimension < 1:
            raise ValueError("Embedding dimension must be positive")
        self.dimension = dimension
        self._documents: dict[str, dict[str, Any]] = {}
        self._chunks: dict[str, dict[str, Any]] = {}
        self._lock = RLock()

    def initialize(self) -> None:
        return None

    def close(self) -> None:
        return None

    def replace_document(
        self,
        document: ParsedDocument,
        clearance: ClearanceLevel,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        requested_clearance = ClearanceLevel(clearance)
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")
        if any(chunk.doc_id != document.doc_id for chunk in chunks):
            raise ValueError("All chunks must belong to the document being replaced")
        if any(chunk.clearance != requested_clearance for chunk in chunks):
            raise ValueError("All chunks must match the document clearance")
        if any(len(vector) != self.dimension for vector in embeddings):
            raise ValueError(f"All embeddings must have {self.dimension} dimensions")

        with self._lock:
            self._documents[document.doc_id] = {
                "filename": document.filename,
                "clearance": requested_clearance.value,
                "metadata": document.metadata.copy(),
            }
            self._chunks = {
                chunk_id: row
                for chunk_id, row in self._chunks.items()
                if row["doc_id"] != document.doc_id
            }
            for chunk, vector in zip(chunks, embeddings):
                self._chunks[chunk.chunk_id] = {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "clearance": chunk.clearance.value,
                    "redaction_status": chunk.redaction_status.value,
                    "embedding": vector.copy(),
                }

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
        allowed = set(allowed_clearances(clearance))
        query_norm = math.sqrt(sum(value * value for value in query_embedding))

        with self._lock:
            candidates = [
                row.copy()
                for row in self._chunks.values()
                if row["clearance"] in allowed
            ]

        results: list[dict[str, Any]] = []
        for row in candidates:
            stored = row.pop("embedding")
            stored_norm = math.sqrt(sum(value * value for value in stored))
            score = (
                sum(left * right for left, right in zip(query_embedding, stored))
                / (query_norm * stored_norm)
                if query_norm and stored_norm
                else 0.0
            )
            row["score"] = score
            results.append(row)
        return sorted(results, key=lambda row: row["score"], reverse=True)[:limit]

    def delete_document(self, doc_id: str) -> int:
        """Delete a document and all of its chunks/embeddings."""
        with self._lock:
            doc_existed = 1 if doc_id in self._documents else 0
            self._documents.pop(doc_id, None)
            before = len(self._chunks)
            self._chunks = {
                cid: row for cid, row in self._chunks.items() if row["doc_id"] != doc_id
            }
            removed_chunks = before - len(self._chunks)
        return doc_existed + removed_chunks

    def has_document(self, doc_id: str) -> bool:
        """Return True if the document or any chunk belonging to it still exists."""
        with self._lock:
            if doc_id in self._documents:
                return True
            return any(row["doc_id"] == doc_id for row in self._chunks.values())
