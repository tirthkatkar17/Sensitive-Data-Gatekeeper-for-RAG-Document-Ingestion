"""Confidence fusion across Layer 1 (rules) and Layer 2 (NER) detectors."""

from __future__ import annotations

from collections import Counter

from gatekeeper.detectors.rules import RulesDetector, resolve_overlaps
from gatekeeper.detectors.ner import NerDetector
from gatekeeper.models import DetectionSpan

_HIGH_RISK_PII_CATEGORIES = {"AADHAAR", "PAN_CARD", "CREDIT_CARD", "PHONE_NUMBER", "EMAIL"}


def noisy_or_confidence(c1: float, c2: float) -> float:
    """Combine independent detector confidence scores via noisy-OR, capped at 0.99."""
    return min(0.99, round(1.0 - (1.0 - c1) * (1.0 - c2), 4))


class FusionDetector:
    """Fuses Layer 1 rules and Layer 2 NER detections with calibrated confidence scoring."""

    def __init__(
        self,
        rules_detector: RulesDetector | None = None,
        ner_detector: NerDetector | None = None,
        boost_person_with_pii_context: bool = True,
    ) -> None:
        self.rules = rules_detector or RulesDetector()
        self.ner = ner_detector or NerDetector(backend="auto")
        self.boost_person_with_pii_context = boost_person_with_pii_context

    def detect(self, text: str) -> list[DetectionSpan]:
        rule_spans = self.rules.detect(text)
        ner_spans = self.ner.detect(text)

        fused: list[DetectionSpan] = []
        used_ner: set[int] = set()

        # 1. Fuse overlapping detections where Layer 1 and Layer 2 agree or intersect
        for r in rule_spans:
            merged = r
            for idx, n in enumerate(ner_spans):
                if idx in used_ner:
                    continue
                if r.overlaps(n):
                    used_ner.add(idx)
                    if r.category == n.category:
                        merged = r.model_copy(
                            update={
                                "confidence": noisy_or_confidence(r.confidence, n.confidence),
                                "detector": f"{r.detector}+{n.detector}",
                                "reason": f"{r.reason}; corroborated by {n.detector}",
                            }
                        )
                    # If rules flagged a structural secret/ID and NER overlapped it,
                    # Layer 1 structural match remains authoritative (don't emit conflicting NER span).
            fused.append(merged)

        # 2. Add non-overlapping NER spans, applying contextual corroboration if high-risk PII exists
        has_high_risk_pii = any(s.category in _HIGH_RISK_PII_CATEGORIES for s in rule_spans)
        person_counts = Counter(
            ner_spans[i].text.lower()
            for i in range(len(ner_spans))
            if i not in used_ner and ner_spans[i].category == "PERSON"
        )

        for idx, n in enumerate(ner_spans):
            if idx in used_ner:
                continue
            conf = n.confidence
            reason = n.reason
            if self.boost_person_with_pii_context and n.category == "PERSON":
                # If a person name appears alongside Aadhaar/PAN/card AND repeats (coreference),
                # elevate confidence from medium (quarantine) into high (auto-redact).
                if has_high_risk_pii and person_counts[n.text.lower()] >= 2:
                    conf = max(conf, 0.87)
                    reason = f"{reason}; corroborated by co-occurring PII & coreference"
            fused.append(n.model_copy(update={"confidence": conf, "reason": reason}))

        return resolve_overlaps(fused)
