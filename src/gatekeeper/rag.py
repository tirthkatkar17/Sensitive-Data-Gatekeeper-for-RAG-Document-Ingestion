"""Cited RAG answer synthesis strictly grounded in ACL-filtered retrieved chunks."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from gatekeeper.detectors.rules import RulesDetector

_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\n])\s+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "where", "who",
    "when", "how", "many", "much", "in", "on", "of", "for", "to", "and", "or",
    "does", "did", "do", "me", "my", "please", "tell", "give", "show", "from",
    "this", "that", "it", "be", "by", "as", "at", "with", "about", "per",
}


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    clearance: str
    score: float


class AnswerResult(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    output_blocked_categories: list[str] = Field(default_factory=list)


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in _WORD_RE.findall(text.casefold()) if tok not in _STOPWORDS}


def synthesize_cited_answer(
    query: str,
    retrieved_rows: list[dict[str, Any]],
    *,
    max_sentences: int = 3,
    output_guard: RulesDetector | None = None,
) -> AnswerResult:
    """Build a deterministic extractive answer with citations and post-retrieval guard."""
    if not retrieved_rows:
        return AnswerResult(
            answer="No authorized context matched this query.",
            citations=[],
        )

    query_tokens = _content_tokens(query)
    scored_sentences: list[tuple[float, str, dict[str, Any]]] = []

    for row in retrieved_rows:
        chunk_text = str(row.get("text", "")).strip()
        if not chunk_text:
            continue
        retrieval_score = float(row.get("score", 0.0))
        parts = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(chunk_text) if seg.strip()]
        if not parts:
            parts = [chunk_text]
        for seg in parts:
            seg_tokens = _content_tokens(seg)
            overlap = (
                len(query_tokens & seg_tokens) / max(1, len(query_tokens))
                if query_tokens
                else 0.0
            )
            combined = 0.7 * overlap + 0.3 * max(0.0, retrieval_score)
            scored_sentences.append((combined, seg, row))

    if not scored_sentences:
        return AnswerResult(
            answer="No authorized context matched this query.",
            citations=[],
        )

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[str, dict[str, Any]]] = []
    seen_texts: set[str] = set()
    for _, seg, row in scored_sentences:
        norm = seg.casefold()
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        selected.append((seg, row))
        if len(selected) >= max_sentences:
            break

    citations: list[Citation] = []
    cited_ids: set[str] = set()
    answer_lines: list[str] = []
    for seg, row in selected:
        doc_id = str(row["doc_id"])
        chunk_id = str(row["chunk_id"])
        answer_lines.append(f"{seg} [{doc_id}:{chunk_id}]")
        if chunk_id not in cited_ids:
            cited_ids.add(chunk_id)
            citations.append(
                Citation(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    clearance=str(row.get("clearance", "public")),
                    score=float(row.get("score", 0.0)),
                )
            )

    answer = " ".join(answer_lines)

    # Defense-in-depth Layer 3 output check before returning to caller
    blocked_cats: list[str] = []
    if output_guard is not None:
        residual = output_guard.detect(answer)
        if residual:
            blocked_cats = sorted({span.category for span in residual})
            for span in sorted(residual, key=lambda s: (s.start, s.end), reverse=True):
                answer = (
                    answer[: span.start]
                    + f"[REDACTED:{span.category}]"
                    + answer[span.end :]
                )

    return AnswerResult(
        answer=answer,
        citations=citations,
        output_blocked_categories=blocked_cats,
    )
