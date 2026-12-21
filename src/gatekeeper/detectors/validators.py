"""Checksum validators, structural format checkers, and entropy scoring."""

from __future__ import annotations

import math
import re
from collections import Counter

# Verhoeff dihedral group D5 multiplication table
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

# Verhoeff permutation table
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_PAN_ENTITY_TYPES = set("PCHABGJLFT")
_PAN_RE = re.compile(r"^[A-Z]{3}[PCHABGJLFT][A-Z][0-9]{4}[A-Z]$")
_IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_HEX_HASH_RE = re.compile(r"^[0-9a-fA-F]{32,128}$")


def strip_non_digits(value: str) -> str:
    """Remove spaces, dashes, and other non-digit characters."""
    return re.sub(r"\D", "", value)


def is_valid_luhn(value: str) -> bool:
    """Return True if the numeric string passes the mod-10 Luhn checksum."""
    digits = strip_non_digits(value)
    if len(digits) < 13 or len(digits) > 19:
        return False
    if len(set(digits)) == 1:
        return False

    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def compute_luhn_check_digit(prefix_digits: str) -> str:
    """Compute the Luhn check digit for a partial numeric card prefix."""
    digits = strip_non_digits(prefix_digits)
    if not digits:
        raise ValueError("prefix_digits must contain at least one digit")
    total = 0
    for idx, ch in enumerate(digits[::-1]):
        d = int(ch)
        # Since check digit will be at position 0 (even), prefix positions shift by +1
        if idx % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - (total % 10)) % 10)


def is_valid_verhoeff(value: str) -> bool:
    """Return True if a 12-digit Aadhaar-format number passes the Verhoeff checksum."""
    digits = strip_non_digits(value)
    if len(digits) != 12:
        return False
    # UIDAI Aadhaar numbers never start with 0 or 1
    if digits[0] in {"0", "1"}:
        return False
    if len(set(digits)) == 1:
        return False

    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def compute_verhoeff_check_digit(prefix_digits: str) -> str:
    """Compute the Verhoeff check digit for a partial digit string."""
    digits = strip_non_digits(prefix_digits)
    if not digits:
        raise ValueError("prefix_digits must contain at least one digit")
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def is_valid_pan(value: str) -> bool:
    """Validate Indian PAN format (5 letters incl. valid 4th entity char, 4 digits, 1 letter)."""
    cleaned = value.strip().upper()
    return bool(_PAN_RE.match(cleaned)) and cleaned[3] in _PAN_ENTITY_TYPES


def is_valid_ifsc(value: str) -> bool:
    """Validate Indian IFSC format (4 bank letters, '0', 6 alphanumeric branch chars)."""
    return bool(_IFSC_RE.match(value.strip().upper()))


def shannon_entropy(text: str) -> float:
    """Calculate per-character Shannon entropy (bits/char) of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def is_uuid(value: str) -> bool:
    """Return True if value matches standard UUID formatting."""
    return bool(_UUID_RE.match(value.strip()))


def is_hex_hash(value: str) -> bool:
    """Return True if value is a pure hexadecimal digest (e.g., MD5/SHA1/SHA256)."""
    return bool(_HEX_HASH_RE.match(value.strip()))
