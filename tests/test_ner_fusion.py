from gatekeeper.detectors.fusion import FusionDetector
from gatekeeper.detectors.ner import NerDetector
from gatekeeper.detectors.rules import RulesDetector


def test_contextual_ner_detects_person_org_and_location():
    text = (
        "Employee Name: Alice Smith\n"
        "Vendor: Northwind Robotics\n"
        "Office Location: Seattle\n"
    )

    spans = NerDetector(backend="contextual").detect(text)

    assert {(span.category, span.text) for span in spans} >= {
        ("PERSON", "Alice Smith"),
        ("ORG", "Northwind Robotics"),
        ("LOC", "Seattle"),
    }


def test_fusion_boosts_repeated_person_when_sensitive_data_is_present():
    text = (
        "Employee Name: Alice Smith\n"
        "Alice Smith's billing card is 4111111111111111."
    )
    detector = FusionDetector(
        rules_detector=RulesDetector(),
        ner_detector=NerDetector(backend="contextual"),
    )

    spans = detector.detect(text)

    persons = [span for span in spans if span.category == "PERSON"]
    assert len(persons) == 2
    assert all(span.confidence >= 0.85 for span in persons)
    assert any(span.category == "CREDIT_CARD" for span in spans)
