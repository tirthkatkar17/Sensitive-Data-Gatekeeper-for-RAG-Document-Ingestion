"""Tests for canary leakage suite, QA utility benchmark, and cited RAG answer synthesis."""

from pathlib import Path

from gatekeeper.detectors.rules import RulesDetector
from gatekeeper.eval.leakage_suite import run_leakage_benchmark
from gatekeeper.eval.span_eval import load_ground_truth
from gatekeeper.eval.utility_bench import run_utility_benchmark
from gatekeeper.rag import synthesize_cited_answer


def test_leakage_benchmark_drives_measured_leakage_to_zero():
    gt_path = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "ground_truth.jsonl"
    records = load_ground_truth(gt_path)

    report = run_leakage_benchmark(records, top_k=5)
    assert report.ungated.total_probes > 0
    assert report.ungated.leaked_probes > 0
    assert report.gated.leaked_probes == 0
    assert report.gated_with_output_guard.leaked_probes == 0


def test_utility_benchmark_runs_across_all_domains():
    gt_path = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "ground_truth.jsonl"
    records = load_ground_truth(gt_path)

    report = run_utility_benchmark(records, top_k=5)
    assert report.ungated.total_questions > 0
    assert "public" in report.by_domain
    assert "finance" in report.by_domain
    # Public & finance non-entity docs retain full utility
    assert report.by_domain["public"][1] == 1.0


def test_cited_answer_includes_citations_and_output_guard_redacts_residual_secrets():
    rows = [
        {
            "chunk_id": "doc-1-chunk-0000",
            "doc_id": "doc-1",
            "text": "The deployment region is ap-south-1. Backup token CANARY-1234567890ab.",
            "clearance": "internal",
            "score": 0.91,
        }
    ]
    res = synthesize_cited_answer(
        "What is the backup token and deployment region?",
        rows,
        output_guard=RulesDetector(),
    )
    assert "[doc-1:doc-1-chunk-0000]" in res.answer
    assert "CANARY-1234567890ab" not in res.answer
    assert "[REDACTED:CANARY_TOKEN]" in res.answer
    assert "CANARY_TOKEN" in res.output_blocked_categories
