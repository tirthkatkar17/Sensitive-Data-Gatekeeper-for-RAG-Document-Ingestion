"""Span-level Precision, Recall, F1, and benign look-alike evaluation harness."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from gatekeeper.detectors.rules import RulesDetector
from gatekeeper.models import DetectionSpan, SyntheticDocumentRecord


@dataclass
class CategoryMetrics:
    category: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 1.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0


@dataclass
class EvaluationReport:
    per_category: dict[str, CategoryMetrics]
    micro_precision: float
    micro_recall: float
    micro_f1: float
    lookalike_total: int
    lookalike_false_positives: int
    misclassified_examples: list[str]


def load_ground_truth(jsonl_path: str | Path) -> list[SyntheticDocumentRecord]:
    records: list[SyntheticDocumentRecord] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(SyntheticDocumentRecord.model_validate_json(line))
    return records


def evaluate_detector(
    records: list[SyntheticDocumentRecord],
    detector: RulesDetector | None = None,
) -> EvaluationReport:
    """Evaluate exact (start, end, category) span matching across the dataset."""
    det = detector or RulesDetector()
    metrics: dict[str, CategoryMetrics] = defaultdict(lambda: CategoryMetrics(category=""))
    lookalike_total = 0
    lookalike_fp = 0
    examples: list[str] = []

    for rec in records:
        preds: list[DetectionSpan] = det.detect(rec.text)
        gt_set = {(s.start, s.end, s.category) for s in rec.spans}
        pred_set = {(p.start, p.end, p.category) for p in preds}

        all_cats = {s.category for s in rec.spans} | {p.category for p in preds}
        for cat in all_cats:
            if not metrics[cat].category:
                metrics[cat].category = cat
            gt_cat = {item for item in gt_set if item[2] == cat}
            pred_cat = {item for item in pred_set if item[2] == cat}
            tp = len(gt_cat & pred_cat)
            fp = len(pred_cat - gt_cat)
            fn = len(gt_cat - pred_cat)
            metrics[cat].tp += tp
            metrics[cat].fp += fp
            metrics[cat].fn += fn

            for item in sorted(pred_cat - gt_cat):
                examples.append(f"[FP] {rec.filename} {cat}: {rec.text[item[0]:item[1]]!r}")
            for item in sorted(gt_cat - pred_cat):
                examples.append(f"[FN] {rec.filename} {cat}: {rec.text[item[0]:item[1]]!r}")

        for lk in rec.benign_lookalikes:
            lookalike_total += 1
            if any(p.start < lk.end and lk.start < p.end for p in preds):
                lookalike_fp += 1
                examples.append(
                    f"[LOOKALIKE_FP] {rec.filename} ({lk.lookalike_for}): {lk.text!r}"
                )

    total_tp = sum(m.tp for m in metrics.values())
    total_fp = sum(m.fp for m in metrics.values())
    total_fn = sum(m.fn for m in metrics.values())
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 1.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 1.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0

    return EvaluationReport(
        per_category=dict(sorted(metrics.items())),
        micro_precision=micro_p,
        micro_recall=micro_r,
        micro_f1=micro_f1,
        lookalike_total=lookalike_total,
        lookalike_false_positives=lookalike_fp,
        misclassified_examples=examples,
    )
