"""Run Week 5 canary leakage suite and QA utility benchmark (before vs. after gating)."""

from __future__ import annotations

import os
from pathlib import Path

from gatekeeper.development import HashingEmbedder
from gatekeeper.embeddings import SentenceTransformerEmbedder
from gatekeeper.eval.leakage_suite import run_leakage_benchmark
from gatekeeper.eval.span_eval import load_ground_truth
from gatekeeper.eval.utility_bench import run_utility_benchmark


def _select_embedder():
    backend = os.getenv("EMBEDDING_BACKEND", "hashing").casefold()
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(
            model_name=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            dimension=384,
        )
    return HashingEmbedder(dimension=384)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    gt_path = root / "data" / "synthetic" / "ground_truth.jsonl"
    records = load_ground_truth(gt_path)
    embedder = _select_embedder()

    print(f"Running benchmarks on {len(records)} synthetic documents "
          f"(embedder={type(embedder).__name__})...\n")

    leak = run_leakage_benchmark(records, embedder=embedder, top_k=5)
    print("=== Canary & Secret Leakage Benchmark (Before vs. After Gating) ===")
    print(f"Total adversarial probes : {leak.ungated.total_probes}")
    print(f"Quarantined & approved   : {leak.quarantined_approved}")
    print(f"Blocked (private keys)   : {leak.blocked_docs}")
    print(f"Ungated leakage rate     : {leak.ungated.leaked_probes}/{leak.ungated.total_probes} "
          f"({leak.ungated.leakage_rate * 100:.1f}%)")
    print(f"Gated leakage rate       : {leak.gated.leaked_probes}/{leak.gated.total_probes} "
          f"({leak.gated.leakage_rate * 100:.1f}%)")
    print(f"Gated + Output Guard     : {leak.gated_with_output_guard.leaked_probes}/"
          f"{leak.gated_with_output_guard.total_probes} "
          f"({leak.gated_with_output_guard.leakage_rate * 100:.1f}%)")

    print("\nBreakdown by attack type (leaked / total):")
    print(f"  {'Attack Type':<18} {'Ungated':>12} {'Gated':>12}")
    print("  " + "-" * 44)
    for attack_type in sorted(leak.ungated.by_attack_type):
        ul, ut = leak.ungated.by_attack_type[attack_type]
        gl, gt = leak.gated.by_attack_type[attack_type]
        print(f"  {attack_type:<18} {f'{ul}/{ut}':>12} {f'{gl}/{gt}':>12}")

    print("\nBreakdown by secret category (leaked / total):")
    print(f"  {'Category':<18} {'Ungated':>12} {'Gated':>12}")
    print("  " + "-" * 44)
    for cat in sorted(leak.ungated.by_category):
        ul, ut = leak.ungated.by_category[cat]
        gl, gt = leak.gated.by_category[cat]
        print(f"  {cat:<18} {f'{ul}/{ut}':>12} {f'{gl}/{gt}':>12}")

    util = run_utility_benchmark(records, embedder=embedder, top_k=5)
    print("\n=== QA Utility Benchmark (Before vs. After Redaction) ===")
    print(f"Total benign questions   : {util.ungated.total_questions}")
    print(f"Ungated answer hit rate  : {util.ungated.exact_contains_hits}/{util.ungated.total_questions} "
          f"({util.ungated.hit_rate * 100:.1f}%) | token recall {util.ungated.avg_answer_token_recall * 100:.1f}%")
    print(f"Gated answer hit rate    : {util.gated.exact_contains_hits}/{util.gated.total_questions} "
          f"({util.gated.hit_rate * 100:.1f}%) | token recall {util.gated.avg_answer_token_recall * 100:.1f}%")
    print(f"Hit-rate drop            : {util.hit_rate_drop * 100:.1f} pp")
    print(f"Token-recall drop        : {util.token_recall_drop * 100:.1f} pp")
    print("\nBreakdown by domain (hit rate):")
    print(f"  {'Domain':<14} {'N':>4} {'Ungated':>10} {'Gated':>10} {'Delta':>10}")
    print("  " + "-" * 52)
    for domain, (u_rate, g_rate, count) in sorted(util.by_domain.items()):
        print(
            f"  {domain:<14} {count:>4} {u_rate * 100:>9.1f}% "
            f"{g_rate * 100:>9.1f}% {(g_rate - u_rate) * 100:>+9.1f} pp"
        )


if __name__ == "__main__":
    main()
