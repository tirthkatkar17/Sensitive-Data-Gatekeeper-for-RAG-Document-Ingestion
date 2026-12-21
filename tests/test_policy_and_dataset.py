"""Tests for policy YAML configuration, synthetic dataset integrity, and span-eval benchmark."""

from pathlib import Path

from gatekeeper.config import load_policy
from gatekeeper.detectors.rules import RulesDetector
from gatekeeper.eval.span_eval import evaluate_detector, load_ground_truth
from gatekeeper.eval.synthetic_gen import generate_synthetic_dataset
from gatekeeper.models import PolicyAction


def test_policy_yaml_loads_and_routes_confidence_bands():
    policy = load_policy()
    assert policy.action_for("CREDIT_CARD", 0.95) == PolicyAction.REDACT
    assert policy.action_for("CREDIT_CARD", 0.70) == PolicyAction.QUARANTINE
    assert policy.action_for("CREDIT_CARD", 0.30) == PolicyAction.ALLOW
    assert policy.action_for("PRIVATE_KEY", 0.99) == PolicyAction.BLOCK
    assert policy.placeholder_for("AADHAAR") == "[REDACTED:AADHAAR]"


def test_synthetic_corpus_and_rules_eval_benchmark(tmp_path: Path):
    records = generate_synthetic_dataset(tmp_path, seed=42)
    assert len(records) == 55

    # Verify every ground truth span matches exact substring in text
    for rec in records:
        for sp in rec.spans:
            assert rec.text[sp.start : sp.end] == sp.text

    loaded = load_ground_truth(tmp_path / "ground_truth.jsonl")
    assert len(loaded) == 55

    report = evaluate_detector(loaded, RulesDetector())
    assert report.lookalike_false_positives == 0
    assert report.micro_precision >= 0.99
    assert report.micro_recall >= 0.99
    assert report.micro_f1 >= 0.99
