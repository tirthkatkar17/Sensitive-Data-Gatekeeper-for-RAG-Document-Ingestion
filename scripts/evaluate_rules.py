"""Run Week 2 span-level evaluation of the Layer 1 rules engine."""

from __future__ import annotations

from pathlib import Path

from gatekeeper.detectors.rules import RulesDetector
from gatekeeper.eval.span_eval import evaluate_detector, load_ground_truth


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    gt_path = root / "data" / "synthetic" / "ground_truth.jsonl"
    records = load_ground_truth(gt_path)
    report = evaluate_detector(records, RulesDetector())

    print(f"Evaluated {len(records)} synthetic documents (exact span match)\n")
    header = f"{'Category':<18} {'TP':>4} {'FP':>4} {'FN':>4} {'Prec':>8} {'Rec':>8} {'F1':>8}"
    print(header)
    print("-" * len(header))
    for cat, m in report.per_category.items():
        print(
            f"{cat:<18} {m.tp:>4} {m.fp:>4} {m.fn:>4} "
            f"{m.precision:>8.3f} {m.recall:>8.3f} {m.f1:>8.3f}"
        )
    print("-" * len(header))
    print(
        f"{'MICRO TOTAL':<18} "
        f"{sum(m.tp for m in report.per_category.values()):>4} "
        f"{sum(m.fp for m in report.per_category.values()):>4} "
        f"{sum(m.fn for m in report.per_category.values()):>4} "
        f"{report.micro_precision:>8.3f} {report.micro_recall:>8.3f} {report.micro_f1:>8.3f}"
    )
    print(
        f"\nBenign look-alikes false positives: "
        f"{report.lookalike_false_positives} / {report.lookalike_total}"
    )
    if report.misclassified_examples:
        print("\nMisclassified examples:")
        for ex in report.misclassified_examples[:20]:
            print(" ", ex)


if __name__ == "__main__":
    main()
