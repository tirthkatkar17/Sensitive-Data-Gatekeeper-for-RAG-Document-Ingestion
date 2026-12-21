"""Layer 2 NER detector supporting Presidio/spaCy/Transformers or offline contextual NER."""

from __future__ import annotations

import importlib.util
import re
from typing import Any

from gatekeeper.models import DetectionSpan

# Contextual cues for deterministic offline PERSON / ORG extraction
_PERSON_CUE_PATTERNS: list[tuple[re.Pattern[str], float, str]] = [
    (
        re.compile(
            r"(?m)(?:Onboarding Dossier[ \t]*[—-][ \t]*|Employee Name[ \t]*:[ \t]*|Customer Name[ \t]*:[ \t]*|"
            r"Manager[ \t]*:[ \t]*|Reported by[ \t]*:[ \t]*|Author[ \t]*:[ \t]*|Contact Person[ \t]*:[ \t]*)"
            r"([A-Z][a-z]{1,20}(?:[ \t]+[A-Z][a-z]{1,20}){1,2})"
        ),
        0.78,
        "Person name following explicit identity cue",
    ),
    (
        re.compile(
            r"\b(?:Mr\.|Ms\.|Mrs\.|Dr\.)[ \t]+([A-Z][a-z]{1,20}(?:[ \t]+[A-Z][a-z]{1,20}){1,2})\b"
        ),
        0.76,
        "Person name with honorific title",
    ),
    (
        re.compile(
            r"(?m)^Role Summary:[ \t]+([A-Z][a-z]{1,20}[ \t]+[A-Z][a-z]{1,20})[ \t]+joined\b"
        ),
        0.74,
        "Person name as grammatical subject of onboarding action",
    ),
]

_ORG_CUE_PATTERNS: list[tuple[re.Pattern[str], float, str]] = [
    (
        re.compile(
            r"(?m)(?:Vendor Settlement Note[ \t]*[—-][ \t]*|Vendor[ \t]*:[ \t]*|Client[ \t]*:[ \t]*|Company[ \t]*:[ \t]*)"
            r"([A-Z][A-Za-z0-9&.,'-]+(?:[ \t]+[A-Z][A-Za-z0-9&.,'-]+){0,4})"
        ),
        0.75,
        "Organisation name following vendor/client cue",
    ),
    (
        re.compile(
            r"\b([A-Z][A-Za-z0-9&'-]+(?:[ \t]+[A-Z][A-Za-z0-9&'-]+){0,3}[ \t]+"
            r"(?:Inc\.?|Corp\.?|LLC|Ltd\.?|Pvt\.?\s+Ltd\.?|Technologies|Systems|Solutions|Group))\b"
        ),
        0.72,
        "Organisation name with corporate suffix",
    ),
]

_LOC_CUE_PATTERNS: list[tuple[re.Pattern[str], float, str]] = [
    (
        re.compile(
            r"(?m)(?:Office Location|Location)[ \t]*:[ \t]*"
            r"([A-Z][a-z]{1,30}(?:[ \t]+[A-Z][a-z]{1,30}){0,2})|"
            r"(?:Based in|Located in)[ \t]+"
            r"([A-Z][a-z]{1,30}(?:[ \t]+[A-Z][a-z]{1,30}){0,2})"
        ),
        0.76,
        "Location following an explicit location cue",
    ),
]

# Standalone capitalized 2-word phrase (medium-low NER-alone signal, excluding common headings)
_STANDALONE_PERSON_RE = re.compile(
    r"\b([A-Z][a-z]{2,16}[ \t]+[A-Z][a-z]{2,16})\b"
)
_NON_PERSON_BIGRAMS = {
    "Platform Engineering",
    "Data Infrastructure",
    "Security Operations",
    "Office Location",
    "Employee Portal",
    "Work Contact",
    "Mobile Phone",
    "Salary Bank",
    "Welcome Kit",
    "Courier Tracking",
    "Role Summary",
    "Vendor Settlement",
    "Fiscal Period",
    "Invoice Total",
    "Purchase Order",
    "Corporate Card",
    "Settlement Bank",
    "Accounts Payable",
    "Incident Runbook",
    "Deployed Commit",
    "Trace Correlation",
    "Access Key",
    "Service Token",
    "Support Ticket",
    "Customer Email",
    "Customer Phone",
    "Disputed Card",
    "Alternate Order",
    "Internal Memo",
    "Audit Canary",
    "Public Release",
    "Query Planner",
    "Embedding Cache",
    "Audit Exporter",
    "Health Probe",
    "Metrics Collector",
    "Release Notes",
    "Release Build",
    "Artifact Release",
    "Sample Order",
    "Sample Shipment",
    "Zero Trust",
    "Disaster Recovery",
    "Key Rotation",
    "Rotation Policy",
    "Private Key",
}


class NerDetector:
    """Layer 2 NER detector with Presidio/spaCy/Transformers adapters + offline contextual NER."""

    def __init__(self, backend: str = "auto", model_name: str | None = None) -> None:
        self.requested_backend = backend
        self.model_name = model_name
        self._active_backend, self._engine = self._init_backend(backend, model_name)

    @property
    def backend_name(self) -> str:
        return self._active_backend

    def _init_backend(self, backend: str, model_name: str | None) -> tuple[str, Any]:
        if backend == "contextual":
            return "contextual", None

        if backend in ("auto", "presidio") and importlib.util.find_spec("presidio_analyzer"):
            try:
                from presidio_analyzer import AnalyzerEngine  # type: ignore

                return "presidio", AnalyzerEngine()
            except Exception:
                if backend == "presidio":
                    raise

        if backend in ("auto", "spacy") and importlib.util.find_spec("spacy"):
            try:
                import spacy  # type: ignore

                nlp = spacy.load(model_name or "en_core_web_sm")
                return "spacy", nlp
            except Exception:
                if backend == "spacy":
                    raise

        if backend == "transformers":
            from transformers import pipeline  # type: ignore

            ner_pipe = pipeline(
                "ner",
                model=model_name or "dslim/bert-base-NER",
                aggregation_strategy="simple",
                local_files_only=True,
            )
            return "transformers", ner_pipe

        return "contextual", None

    def detect(self, text: str) -> list[DetectionSpan]:
        if self._active_backend == "presidio":
            return self._detect_presidio(text)
        if self._active_backend == "spacy":
            return self._detect_spacy(text)
        if self._active_backend == "transformers":
            return self._detect_transformers(text)
        return self._detect_contextual(text)

    def _detect_presidio(self, text: str) -> list[DetectionSpan]:
        results = self._engine.analyze(
            text=text,
            entities=["PERSON", "ORGANIZATION", "LOCATION"],
            language="en",
        )
        mapping = {"PERSON": "PERSON", "ORGANIZATION": "ORG", "LOCATION": "LOC"}
        spans: list[DetectionSpan] = []
        for res in results:
            cat = mapping.get(res.entity_type, res.entity_type)
            spans.append(
                DetectionSpan(
                    start=res.start,
                    end=res.end,
                    text=text[res.start : res.end],
                    category=cat,
                    confidence=min(0.82, max(0.55, float(res.score))),
                    detector="ner:presidio",
                    reason=f"Presidio entity {res.entity_type}",
                )
            )
        return spans

    def _detect_spacy(self, text: str) -> list[DetectionSpan]:
        doc = self._engine(text)
        spans: list[DetectionSpan] = []
        labels = {
            "PERSON": "PERSON",
            "ORG": "ORG",
            "GPE": "LOC",
            "LOC": "LOC",
            "FAC": "LOC",
        }
        for ent in doc.ents:
            if ent.label_ in labels:
                spans.append(
                    DetectionSpan(
                        start=ent.start_char,
                        end=ent.end_char,
                        text=ent.text,
                        category=labels[ent.label_],
                        confidence=0.72,
                        detector="ner:spacy",
                        reason=f"spaCy NER label {ent.label_}",
                    )
                )
        return spans

    def _detect_transformers(self, text: str) -> list[DetectionSpan]:
        results = self._engine(text)
        mapping = {"PER": "PERSON", "ORG": "ORG", "LOC": "LOC", "GPE": "LOC", "FAC": "LOC"}
        spans: list[DetectionSpan] = []
        for ent in results:
            group = ent.get("entity_group")
            if group not in mapping:
                continue
            start = int(ent["start"])
            end = int(ent["end"])
            spans.append(
                DetectionSpan(
                    start=start,
                    end=end,
                    text=text[start:end],
                    category=mapping[group],
                    confidence=min(0.82, float(ent.get("score", 0.72))),
                    detector="ner:transformers",
                    reason=f"Transformer NER label {group}",
                )
            )
        return spans

    def _detect_contextual(self, text: str) -> list[DetectionSpan]:
        spans: list[DetectionSpan] = []
        occupied: list[tuple[int, int]] = []

        def _overlaps(s: int, e: int) -> bool:
            return any(s < oe and os < e for os, oe in occupied)

        for pattern, conf, reason in _PERSON_CUE_PATTERNS:
            for m in pattern.finditer(text):
                s, e = m.start(1), m.end(1)
                val = m.group(1).strip()
                if not val or val in _NON_PERSON_BIGRAMS or _overlaps(s, e):
                    continue
                occupied.append((s, e))
                spans.append(
                    DetectionSpan(
                        start=s,
                        end=e,
                        text=val,
                        category="PERSON",
                        confidence=conf,
                        detector="ner:contextual",
                        reason=reason,
                    )
                )

        for pattern, conf, reason in _ORG_CUE_PATTERNS:
            for m in pattern.finditer(text):
                s, e = m.start(1), m.end(1)
                val = m.group(1).strip()
                if not val or _overlaps(s, e):
                    continue
                occupied.append((s, e))
                spans.append(
                    DetectionSpan(
                        start=s,
                        end=e,
                        text=val,
                        category="ORG",
                        confidence=conf,
                        detector="ner:contextual",
                        reason=reason,
                    )
                )

        for pattern, conf, reason in _LOC_CUE_PATTERNS:
            for m in pattern.finditer(text):
                group = 1 if m.group(1) is not None else 2
                s, e = m.start(group), m.end(group)
                val = m.group(group).strip()
                if not val or _overlaps(s, e):
                    continue
                occupied.append((s, e))
                spans.append(
                    DetectionSpan(
                        start=s,
                        end=e,
                        text=val,
                        category="LOC",
                        confidence=conf,
                        detector="ner:contextual",
                        reason=reason,
                    )
                )

        # Secondary pass: catch repeated person names mentioned again in prose
        known_persons = {sp.text for sp in spans if sp.category == "PERSON"}
        for m in _STANDALONE_PERSON_RE.finditer(text):
            s, e = m.start(1), m.end(1)
            val = m.group(1)
            if _overlaps(s, e) or val in _NON_PERSON_BIGRAMS:
                continue
            if val in known_persons:
                occupied.append((s, e))
                spans.append(
                    DetectionSpan(
                        start=s,
                        end=e,
                        text=val,
                        category="PERSON",
                        confidence=0.76,
                        detector="ner:contextual",
                        reason="Coreferent mention of previously identified person",
                    )
                )

        return sorted(spans, key=lambda s: (s.start, s.end))
