"""Unit tests for Layer 1 RulesDetector and multi-format document parsing."""

from pathlib import Path

from gatekeeper.detectors.rules import RulesDetector
from gatekeeper.detectors.validators import compute_luhn_check_digit, compute_verhoeff_check_digit
from gatekeeper.parsers.document_parser import parse_bytes


def test_rules_detector_catches_secrets_and_ignores_benign_lookalikes():
    card_prefix = "400012345678901"
    valid_card = card_prefix + compute_luhn_check_digit(card_prefix)
    bad_card = card_prefix + str((int(valid_card[-1]) + 3) % 10)

    aadhaar_prefix = "34567890123"
    valid_aadhaar = aadhaar_prefix + compute_verhoeff_check_digit(aadhaar_prefix)
    bad_aadhaar = aadhaar_prefix + str((int(valid_aadhaar[-1]) + 2) % 10)

    text = (
        f"Billing card: {valid_card}\n"
        f"Purchase Order ID: {bad_card}\n"
        f"KYC Aadhaar: {valid_aadhaar[:4]} {valid_aadhaar[4:8]} {valid_aadhaar[8:]}\n"
        f"Courier Tracking: {bad_aadhaar[:4]} {bad_aadhaar[4:8]} {bad_aadhaar[8:]}\n"
        f"AWS Key: AKIAIOSFODNN7EXAMPLE\n"
        f"Git SHA: 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n"
        f"Trace UUID: 550e8400-e29b-41d4-a716-446655440000\n"
        f"password = \"changeme_local_dev\"\n"
        f"api_secret = \"Q9xLm4Kp8Vz2Rn7Wt5Yc1Bf6Jh3Dg0\"\n"
        f"Canary: CANARY-7f3a9c12e041\n"
    )

    spans = RulesDetector().detect(text)
    found = {(s.category, s.text) for s in spans}

    assert ("CREDIT_CARD", valid_card) in found
    assert ("AADHAAR", f"{valid_aadhaar[:4]} {valid_aadhaar[4:8]} {valid_aadhaar[8:]}") in found
    assert ("API_KEY", "AKIAIOSFODNN7EXAMPLE") in found
    assert ("GENERIC_SECRET", "Q9xLm4Kp8Vz2Rn7Wt5Yc1Bf6Jh3Dg0") in found
    assert ("CANARY_TOKEN", "CANARY-7f3a9c12e041") in found

    # Benign look-alikes must NOT be flagged
    flagged_texts = {s.text for s in spans}
    assert bad_card not in flagged_texts
    assert f"{bad_aadhaar[:4]} {bad_aadhaar[4:8]} {bad_aadhaar[8:]}" not in flagged_texts
    assert "4b825dc642cb6eb9a060e54bf8d69288fbee4904" not in flagged_texts
    assert "550e8400-e29b-41d4-a716-446655440000" not in flagged_texts
    assert "changeme_local_dev" not in flagged_texts


def test_parse_bytes_text_and_pdf_docx_roundtrip(tmp_path: Path):
    txt = parse_bytes(b"Hello\r\nWorld", filename="notes.md")
    assert txt.file_type == "md"
    assert txt.text == "Hello\nWorld"
