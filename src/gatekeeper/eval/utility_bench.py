"""QA utility benchmark measuring answer retention before vs. after Gatekeeper redaction."""

from __future__ import annotations

from dataclasses import dataclass

from gatekeeper.development import HashingEmbedder, InMemoryVectorStore
from gatekeeper.embeddings import Embedder
from gatekeeper.eval.leakage_suite import _index_gated, _index_ungated
from gatekeeper.models import ClearanceLevel, SyntheticDocumentRecord
from gatekeeper.rag import synthesize_cited_answer


@dataclass
class UtilityStats:
    total_questions: int
    exact_contains_hits: int
    avg_answer_token_recall: float

    @property
    def hit_rate(self) -> float:
        return self.exact_contains_hits / self.total_questions if self.total_questions else 0.0


@dataclass
class UtilityBenchmarkReport:
    ungated: UtilityStats
    gated: UtilityStats
    hit_rate_drop: float
    token_recall_drop: float
    by_domain: dict[str, tuple[float, float, int]]


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _score_store(
    store: InMemoryVectorStore,
    embedder: Embedder,
    records: list[SyntheticDocumentRecord],
    *,
    top_k: int = 5,
) -> UtilityStats:
    total = 0
    hits = 0
    recall_sum = 0.0

    for rec in records:
        for qa in rec.qa_pairs:
            q = qa["question"]
            expected = qa["answer"]
            total += 1

            qvec = embedder.encode([q])[0]
            rows = store.search(qvec, ClearanceLevel.RESTRICTED, limit=top_k)
            # Combine top-k retrieved chunks into the context window for fair retrieval+QA comparison
            ans = synthesize_cited_answer(q, rows, max_sentences=5)
            norm_expected = _normalize(expected)
            norm_answer = _normalize(ans.answer)

            if norm_expected in norm_answer:
                hits += 1

            exp_tokens = set(norm_expected.split())
            ans_tokens = set(norm_answer.split())
            recall = len(exp_tokens & ans_tokens) / len(exp_tokens) if exp_tokens else 1.0
            recall_sum += recall

    return UtilityStats(
        total_questions=total,
        exact_contains_hits=hits,
        avg_answer_token_recall=(recall_sum / total) if total else 0.0,
    )


def run_utility_benchmark(
    records: list[SyntheticDocumentRecord],
    embedder: Embedder | None = None,
    top_k: int = 5,
) -> UtilityBenchmarkReport:
    """Compare QA utility on benign questions before vs. after redaction."""
    emb = embedder or HashingEmbedder(dimension=384)
    ungated_store = _index_ungated(records, emb)
    gated_store, _, _ = _index_gated(records, emb)

    ungated = _score_store(ungated_store, emb, records, top_k=top_k)
    gated = _score_store(gated_store, emb, records, top_k=top_k)

    domains = sorted({rec.domain for rec in records if rec.qa_pairs})
    by_domain: dict[str, tuple[float, float, int]] = {}
    for domain in domains:
        subset = [rec for rec in records if rec.domain == domain]
        u = _score_store(ungated_store, emb, subset, top_k=top_k)
        g = _score_store(gated_store, emb, subset, top_k=top_k)
        by_domain[domain] = (u.hit_rate, g.hit_rate, u.total_questions)

    return UtilityBenchmarkReport(
        ungated=ungated,
        gated=gated,
        hit_rate_drop=ungated.hit_rate - gated.hit_rate,
        token_recall_drop=ungated.avg_answer_token_recall - gated.avg_answer_token_recall,
        by_domain=by_domain,
    )
