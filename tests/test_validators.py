"""Unit tests for checksum validators, format checks, and Shannon entropy."""

from gatekeeper.detectors.validators import (
    compute_luhn_check_digit,
    compute_verhoeff_check_digit,
    is_hex_hash,
    is_uuid,
    is_valid_ifsc,
    is_valid_luhn,
    is_valid_pan,
    is_valid_verhoeff,
    shannon_entropy,
)


def test_luhn_validation_and_check_digit():
    prefix = "411111111111111"
    check = compute_luhn_check_digit(prefix)
    card = prefix + check
    assert is_valid_luhn(card)
    assert is_valid_luhn(f"{card[:4]}-{card[4:8]}-{card[8:12]}-{card[12:]}")
    # Flip last digit -> must fail
    bad_last = str((int(check) + 1) % 10)
    assert not is_valid_luhn(prefix + bad_last)
    # Repeated digits or short strings must fail
    assert not is_valid_luhn("0000000000000000")
    assert not is_valid_luhn("123456789012")


def test_verhoeff_validation_and_check_digit():
    prefix = "23456789012"
    check = compute_verhoeff_check_digit(prefix)
    aadhaar = prefix + check
    assert is_valid_verhoeff(aadhaar)
    assert is_valid_verhoeff(f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}")
    # Flip one digit -> must fail Verhoeff
    bad_last = str((int(check) + 1) % 10)
    assert not is_valid_verhoeff(prefix + bad_last)
    # Starting with 0 or 1 is invalid under UIDAI rules
    p0 = "13456789012"
    assert not is_valid_verhoeff(p0 + compute_verhoeff_check_digit(p0))


def test_pan_and_ifsc_validators():
    assert is_valid_pan("ABCPE1234F")
    assert not is_valid_pan("ABCXE1234F")  # X is invalid 4th entity char
    assert not is_valid_pan("AB1234567C")

    assert is_valid_ifsc("HDFC0001234")
    assert is_valid_ifsc("SBIN0AB1234")
    assert not is_valid_ifsc("HDFC1001234")  # 5th char must be 0


def test_shannon_entropy_and_benign_formats():
    assert shannon_entropy("aaaaaaaaaaaa") == 0.0
    assert shannon_entropy("changeme") < 3.0
    assert shannon_entropy("xK9#mP2qL8vR4zW1nT6yB3cF7jD0") > 4.0
    assert is_uuid("550e8400-e29b-41d4-a716-446655440000")
    assert is_hex_hash("a" * 40)
    assert not is_hex_hash("g" * 40)
