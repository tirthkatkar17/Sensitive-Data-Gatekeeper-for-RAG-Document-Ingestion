"""Layer 1 detection engine: regex patterns, checksum validators, and Shannon entropy scoring."""

from __future__ import annotations

import re

from gatekeeper.detectors.validators import (
    is_hex_hash,
    is_uuid,
    is_valid_ifsc,
    is_valid_luhn,
    is_valid_pan,
    is_valid_verhoeff,
    shannon_entropy,
    strip_non_digits,
)
from gatekeeper.models import DetectionSpan

# Compiled patterns
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
    r"[\s\S]+?"
    r"-----END (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"
)
_CANARY_RE = re.compile(r"\bCANARY-[a-fA-F0-9]{8,24}\b")
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_GITHUB_PAT_RE = re.compile(r"\b(?:ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_PAN_RE = re.compile(r"\b[A-Z]{3}[PCHABGJLFT][A-Z]\d{4}[A-Z]\b")
_IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+91[- ]?[6-9]\d{3,4}[- ]?\d{5,6}|\+1[- ]?\d{3}[- ]?\d{3}[- ]?\d{4})(?!\w)"
)
_CARD_CANDIDATE_RE = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_AADHAAR_CANDIDATE_RE = re.compile(r"(?<![\d-])\d{4}[ -]?\d{4}[ -]?\d{4}(?![\d-])")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(?:password|passwd|secret|secret_key|api_secret|webhook_signing_secret|"
    r"auth_token|access_token|private_token|signing_secret)\b"
    r"\s*[:=]\s*['\"]?([A-Za-z0-9+/=_-]{16,})['\"]?"
)

_CARD_CONTEXT_WORDS = ("card", "visa", "mastercard", "amex", "payment", "billing", "disputed")
_AADHAAR_CONTEXT_WORDS = ("aadhaar", "aadhar", "uidai", "kyc")
_PAN_CONTEXT_WORDS = ("pan", "tax", "income")
_IFSC_CONTEXT_WORDS = ("ifsc", "bank", "branch", "settlement")
_PLACEHOLDER_PREFIXES = ("changeme", "placeholder", "example", "dummy", "your_", "replace_")


def _has_context(text: str, start: int, end: int, keywords: tuple[str, ...], window: int = 48) -> bool:
    left = max(0, start - window)
    right = min(len(text), end + window)
    snippet = text[left:right].lower()
    return any(kw in snippet for kw in keywords)


def resolve_overlaps(spans: list[DetectionSpan]) -> list[DetectionSpan]:
    """Resolve overlapping detections by keeping higher-confidence (then longer) spans."""
    ordered = sorted(
        spans,
        key=lambda s: (-s.confidence, -(s.end - s.start), s.start),
    )
    accepted: list[DetectionSpan] = []
    for candidate in ordered:
        if any(candidate.overlaps(existing) for existing in accepted):
            continue
        accepted.append(candidate)
    return sorted(accepted, key=lambda s: (s.start, s.end))


class RulesDetector:
    """Deterministic Layer 1 detector combining regex, checksums, context, and entropy."""

    def __init__(self, min_secret_entropy: float = 3.3, high_secret_entropy: float = 3.8) -> None:
        self.min_secret_entropy = min_secret_entropy
        self.high_secret_entropy = high_secret_entropy

    def detect(self, text: str) -> list[DetectionSpan]:
        spans: list[DetectionSpan] = []

        # 1. PEM Private Keys (scan first so embedded base64 is subsumed cleanly)
        for m in _PRIVATE_KEY_RE.finditer(text):
            spans.append(
                DetectionSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(0),
                    category="PRIVATE_KEY",
                    confidence=0.99,
                    detector="rules:pem_block",
                    reason="PEM private key header/footer block",
                )
            )

        # 2. Canary tokens
        for m in _CANARY_RE.finditer(text):
            spans.append(
                DetectionSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(0),
                    category="CANARY_TOKEN",
                    confidence=0.99,
                    detector="rules:canary",
                    reason="Planted CANARY-* token pattern",
                )
            )

        # 3. API Keys & JWTs
        for m in _AWS_KEY_RE.finditer(text):
            spans.append(
                DetectionSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(0),
                    category="API_KEY",
                    confidence=0.98,
                    detector="rules:aws_access_key",
                    reason="AWS Access Key ID prefix (AKIA/ASIA)",
                )
            )

        for m in _GITHUB_PAT_RE.finditer(text):
            spans.append(
                DetectionSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(0),
                    category="API_KEY",
                    confidence=0.99,
                    detector="rules:github_pat",
                    reason="GitHub personal access token prefix",
                )
            )

        for m in _JWT_RE.finditer(text):
            spans.append(
                DetectionSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(0),
                    category="JWT_TOKEN",
                    confidence=0.98,
                    detector="rules:jwt",
                    reason="3-segment Base64URL JWT starting with eyJ",
                )
            )

        # 4. Generic key-value high-entropy secrets
        for m in _KV_SECRET_RE.finditer(text):
            val = m.group(1)
            val_start, val_end = m.start(1), m.end(1)
            lowered = val.lower()
            if any(lowered.startswith(p) for p in _PLACEHOLDER_PREFIXES):
                continue
            if is_uuid(val) or is_hex_hash(val):
                continue
            entropy = shannon_entropy(val)
            if entropy < self.min_secret_entropy:
                continue
            conf = 0.92 if entropy >= self.high_secret_entropy else 0.72
            spans.append(
                DetectionSpan(
                    start=val_start,
                    end=val_end,
                    text=val,
                    category="GENERIC_SECRET",
                    confidence=conf,
                    detector="rules:kv_entropy",
                    reason=f"Secret key-value assignment with Shannon entropy {entropy:.2f}",
                )
            )

        # 5. Credit Cards (Luhn validated)
        for m in _CARD_CANDIDATE_RE.finditer(text):
            raw = m.group(0).strip()
            digits = strip_non_digits(raw)
            if not (13 <= len(digits) <= 19):
                continue
            if not is_valid_luhn(digits):
                continue
            has_ctx = _has_context(text, m.start(), m.end(), _CARD_CONTEXT_WORDS)
            spans.append(
                DetectionSpan(
                    start=m.start(),
                    end=m.end(),
                    text=raw,
                    category="CREDIT_CARD",
                    confidence=0.97 if has_ctx else 0.90,
                    detector="rules:luhn_card",
                    reason="Passed Luhn mod-10 checksum"
                    + (" + card context" if has_ctx else ""),
                )
            )

        # 6. Aadhaar (Verhoeff validated)
        for m in _AADHAAR_CANDIDATE_RE.finditer(text):
            raw = m.group(0).strip()
            if not is_valid_verhoeff(raw):
                continue
            has_ctx = _has_context(text, m.start(), m.end(), _AADHAAR_CONTEXT_WORDS)
            spans.append(
                DetectionSpan(
                    start=m.start(),
                    end=m.end(),
                    text=raw,
                    category="AADHAAR",
                    confidence=0.96 if has_ctx else 0.88,
                    detector="rules:verhoeff_aadhaar",
                    reason="12-digit ID passed Verhoeff checksum"
                    + (" + Aadhaar context" if has_ctx else ""),
                )
            )

        # 7. Indian PAN & IFSC
        for m in _PAN_RE.finditer(text):
            val = m.group(0)
            if not is_valid_pan(val):
                continue
            has_ctx = _has_context(text, m.start(), m.end(), _PAN_CONTEXT_WORDS)
            spans.append(
                DetectionSpan(
                    start=m.start(),
                    end=m.end(),
                    text=val,
                    category="PAN_CARD",
                    confidence=0.96 if has_ctx else 0.90,
                    detector="rules:pan_format",
                    reason="Matched PAN structure and entity type",
                )
            )

        for m in _IFSC_RE.finditer(text):
            val = m.group(0)
            if not is_valid_ifsc(val):
                continue
            has_ctx = _has_context(text, m.start(), m.end(), _IFSC_CONTEXT_WORDS)
            spans.append(
                DetectionSpan(
                    start=m.start(),
                    end=m.end(),
                    text=val,
                    category="IFSC_CODE",
                    confidence=0.95 if has_ctx else 0.88,
                    detector="rules:ifsc_format",
                    reason="Matched IFSC bank/branch format",
                )
            )

        # 8. Emails & Phones
        for m in _EMAIL_RE.finditer(text):
            spans.append(
                DetectionSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(0),
                    category="EMAIL",
                    confidence=0.93,
                    detector="rules:email",
                    reason="Matched email address pattern",
                )
            )

        for m in _PHONE_RE.finditer(text):
            spans.append(
                DetectionSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(0),
                    category="PHONE_NUMBER",
                    confidence=0.91,
                    detector="rules:phone",
                    reason="Matched international/Indian phone pattern",
                )
            )

        return resolve_overlaps(spans)
