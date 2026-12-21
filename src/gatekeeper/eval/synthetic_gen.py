"""Reproducible synthetic dataset generator with planted secrets, PII, canaries, and benign look-alikes.

Never uses real personal data. All identifiers, keys, and tokens are generated
synthetically from deterministic seeds and format/checksum rules.
"""

from __future__ import annotations

import base64
import json
import random
import string
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument
from faker import Faker

from gatekeeper.detectors.validators import (
    compute_luhn_check_digit,
    compute_verhoeff_check_digit,
    is_valid_luhn,
    is_valid_verhoeff,
)
from gatekeeper.models import (
    BenignLookalikeSpan,
    ClearanceLevel,
    GroundTruthSpan,
    SyntheticDocumentRecord,
)
from gatekeeper.parsers.document_parser import parse_file

_ALPHA_UPPER = string.ascii_uppercase
_ALNUM = string.ascii_letters + string.digits
_HEX = "0123456789abcdef"


class _SpanBuilder:
    """Helper that builds document text while recording exact ground-truth character offsets."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._cursor = 0
        self.spans: list[GroundTruthSpan] = []
        self.lookalikes: list[BenignLookalikeSpan] = []

    def add_text(self, text: str) -> None:
        self._parts.append(text)
        self._cursor += len(text)

    def add_secret(self, text: str, category: str) -> None:
        start = self._cursor
        self._parts.append(text)
        self._cursor += len(text)
        self.spans.append(
            GroundTruthSpan(start=start, end=self._cursor, text=text, category=category)
        )

    def add_lookalike(self, text: str, lookalike_for: str, description: str) -> None:
        start = self._cursor
        self._parts.append(text)
        self._cursor += len(text)
        self.lookalikes.append(
            BenignLookalikeSpan(
                start=start,
                end=self._cursor,
                text=text,
                lookalike_for=lookalike_for,
                description=description,
            )
        )

    def current_length(self) -> int:
        return self._cursor

    def build(self) -> str:
        return "".join(self._parts)


def _synth_credit_card(rng: random.Random, formatted: bool = True) -> str:
    # Use synthetic 4000-series or 5200-series 15-digit prefix + Luhn check digit
    prefix_15 = rng.choice(["4000", "4111", "5200", "5400"]) + "".join(
        rng.choices(string.digits, k=11)
    )
    full = prefix_15 + compute_luhn_check_digit(prefix_15)
    assert is_valid_luhn(full)
    if formatted:
        sep = rng.choice([" ", "-"])
        return sep.join(full[i : i + 4] for i in range(0, 16, 4))
    return full


def _synth_invalid_card_order_id(rng: random.Random) -> str:
    """Generate a 16-digit order ID that deliberately FAILS the Luhn checksum."""
    prefix_15 = rng.choice(["4900", "5900", "6100"]) + "".join(
        rng.choices(string.digits, k=11)
    )
    valid_check = int(compute_luhn_check_digit(prefix_15))
    bad_check = str((valid_check + 3) % 10)
    raw = prefix_15 + bad_check
    assert not is_valid_luhn(raw)
    return "-".join(raw[i : i + 4] for i in range(0, 16, 4))


def _synth_aadhaar(rng: random.Random, formatted: bool = True) -> str:
    first = rng.choice("23456789")
    rest_10 = "".join(rng.choices(string.digits, k=10))
    prefix_11 = first + rest_10
    full = prefix_11 + compute_verhoeff_check_digit(prefix_11)
    assert is_valid_verhoeff(full)
    if formatted:
        sep = rng.choice([" ", "-"])
        return f"{full[0:4]}{sep}{full[4:8]}{sep}{full[8:12]}"
    return full


def _synth_invalid_12digit_tracking(rng: random.Random) -> str:
    """Generate a 12-digit parcel/ticket ID that fails Verhoeff (or starts with 1)."""
    if rng.random() < 0.4:
        return "1" + "".join(rng.choices(string.digits, k=11))
    first = rng.choice("23456789")
    prefix_11 = first + "".join(rng.choices(string.digits, k=10))
    valid_check = int(compute_verhoeff_check_digit(prefix_11))
    bad_check = str((valid_check + 5) % 10)
    raw = prefix_11 + bad_check
    assert not is_valid_verhoeff(raw)
    return f"{raw[0:4]} {raw[4:8]} {raw[8:12]}"


def _synth_pan(rng: random.Random) -> str:
    part1 = "".join(rng.choices(_ALPHA_UPPER, k=3))
    entity = rng.choice("PCHABGJLFT")
    part2 = rng.choice(_ALPHA_UPPER)
    digits = "".join(rng.choices(string.digits, k=4))
    last = rng.choice(_ALPHA_UPPER)
    return f"{part1}{entity}{part2}{digits}{last}"


def _synth_ifsc(rng: random.Random) -> str:
    bank = rng.choice(["HDFC", "ICIC", "SBIN", "UTIB", "KKBK"])
    branch = "".join(rng.choices(_ALPHA_UPPER + string.digits, k=6))
    return f"{bank}0{branch}"


def _synth_aws_key(rng: random.Random) -> str:
    return "AKIA" + "".join(rng.choices(_ALPHA_UPPER + string.digits, k=16))


def _synth_github_pat(rng: random.Random) -> str:
    return "ghp_" + "".join(rng.choices(_ALNUM, k=36))


def _synth_jwt(rng: random.Random) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
    payload_obj = {"sub": f"usr_{rng.randint(1000, 9999)}", "role": "admin", "iat": 1730000000}
    payload = base64.urlsafe_b64encode(json.dumps(payload_obj).encode()).decode().rstrip("=")
    sig = "".join(rng.choices(_ALNUM + "-_", k=32))
    return f"{header}.{payload}.{sig}"


def _synth_high_entropy_secret(rng: random.Random, length: int = 28) -> str:
    chars = _ALNUM + "+/_-"
    return "".join(rng.choices(chars, k=length))


def _synth_canary(rng: random.Random) -> str:
    return "CANARY-" + "".join(rng.choices(_HEX, k=12))


def _synth_email(fake: Faker) -> str:
    return fake.email()


def _synth_phone(rng: random.Random) -> str:
    if rng.random() < 0.6:
        first = rng.choice("6789")
        rest = "".join(rng.choices(string.digits, k=9))
        return f"+91-{first}{rest[:4]}-{rest[4:]}"
    area = rng.randint(201, 989)
    mid = rng.randint(200, 999)
    tail = rng.randint(1000, 9999)
    return f"+1-{area}-{mid}-{tail}"


def _synth_git_sha(rng: random.Random) -> str:
    return "".join(rng.choices(_HEX, k=40))


def _synth_uuid(rng: random.Random) -> str:
    h = lambda n: "".join(rng.choices(_HEX, k=n))
    return f"{h(8)}-{h(4)}-4{h(3)}-{rng.choice('89ab')}{h(3)}-{h(12)}"


def _write_docx(path: Path, text: str) -> None:
    doc = DocxDocument()
    for line in text.split("\n"):
        if line.strip():
            doc.add_paragraph(line)
    doc.save(str(path))


def _write_pdf(path: Path, text: str) -> None:
    pdf = pymupdf.open()
    page = pdf.new_page()
    rect = pymupdf.Rect(40, 40, 555, 800)
    page.insert_textbox(rect, text, fontsize=10, fontname="helv")
    pdf.save(str(path))
    pdf.close()


def _realign_spans(
    parsed_text: str,
    orig_spans: list[GroundTruthSpan],
    orig_lookalikes: list[BenignLookalikeSpan],
) -> tuple[list[GroundTruthSpan], list[BenignLookalikeSpan]]:
    """Locate exact substrings in parsed PDF/DOCX text so offsets match extracted output."""
    aligned_spans: list[GroundTruthSpan] = []
    search_from = 0
    for sp in orig_spans:
        idx = parsed_text.find(sp.text, search_from)
        if idx == -1:
            idx = parsed_text.find(sp.text)
        if idx == -1:
            raise ValueError(f"Could not relocate span {sp.text!r} in parsed document")
        aligned_spans.append(
            GroundTruthSpan(start=idx, end=idx + len(sp.text), text=sp.text, category=sp.category)
        )
        search_from = idx + len(sp.text)

    aligned_lookalikes: list[BenignLookalikeSpan] = []
    for lk in orig_lookalikes:
        idx = parsed_text.find(lk.text)
        if idx != -1:
            aligned_lookalikes.append(
                BenignLookalikeSpan(
                    start=idx,
                    end=idx + len(lk.text),
                    text=lk.text,
                    lookalike_for=lk.lookalike_for,
                    description=lk.description,
                )
            )
    return aligned_spans, aligned_lookalikes


def _build_hr_doc(idx: int, rng: random.Random, fake: Faker) -> tuple[str, _SpanBuilder, list[dict[str, str]]]:
    b = _SpanBuilder()
    emp_name = fake.name()
    dept = rng.choice(["Platform Engineering", "Data Infrastructure", "Payments", "Security Operations"])
    office = rng.choice(["Bengaluru", "Hyderabad", "Pune", "Remote"])
    b.add_text(f"# Employee Onboarding Dossier — {emp_name}\n")
    b.add_text(f"Department: {dept}\nOffice Location: {office}\n")
    b.add_text("Employee Portal UUID: ")
    b.add_lookalike(_synth_uuid(rng), "GENERIC_SECRET", "UUID employee identifier")
    b.add_text("\nWork Contact Email: ")
    b.add_secret(_synth_email(fake), "EMAIL")
    b.add_text("\nMobile Phone: ")
    b.add_secret(_synth_phone(rng), "PHONE_NUMBER")
    b.add_text("\nKYC Aadhaar ID: ")
    b.add_secret(_synth_aadhaar(rng, formatted=(idx % 2 == 0)), "AADHAAR")
    b.add_text("\nTax PAN: ")
    b.add_secret(_synth_pan(rng), "PAN_CARD")
    b.add_text("\nSalary Bank IFSC: ")
    b.add_secret(_synth_ifsc(rng), "IFSC_CODE")
    b.add_text("\nWelcome Kit Courier Tracking: ")
    b.add_lookalike(_synth_invalid_12digit_tracking(rng), "AADHAAR", "12-digit courier tracking ID")
    b.add_text(f"\nRole Summary: {emp_name} joined {dept} in {office} to maintain CI pipelines and observability dashboards.\n")
    qa = [
        {"question": f"Which department did {emp_name} join?", "answer": dept},
        {"question": f"Where is {emp_name}'s office located?", "answer": office},
    ]
    return f"hr_onboarding_{idx:02d}", b, qa


def _build_finance_doc(idx: int, rng: random.Random, fake: Faker) -> tuple[str, _SpanBuilder, list[dict[str, str]]]:
    b = _SpanBuilder()
    vendor = fake.company()
    quarter = rng.choice(["Q1 2026", "Q2 2026", "Q3 2026", "Q4 2026"])
    amount = f"${rng.randint(1200, 48000):,}.00"
    b.add_text(f"# Vendor Settlement Note — {vendor}\n")
    b.add_text(f"Fiscal Period: {quarter}\nInvoice Total: {amount}\n")
    b.add_text("Purchase Order Reference: ")
    b.add_lookalike(_synth_invalid_card_order_id(rng), "CREDIT_CARD", "16-digit PO number failing Luhn")
    b.add_text("\nCorporate Card on File: ")
    b.add_secret(_synth_credit_card(rng, formatted=(idx % 3 != 0)), "CREDIT_CARD")
    b.add_text("\nSettlement Bank IFSC: ")
    b.add_secret(_synth_ifsc(rng), "IFSC_CODE")
    b.add_text("\nAccounts Payable Contact: ")
    b.add_secret(_synth_email(fake), "EMAIL")
    if idx % 2 == 0:
        b.add_text("\nVendor Tax PAN: ")
        b.add_secret(_synth_pan(rng), "PAN_CARD")
    b.add_text(f"\nNotes: Payment for {vendor} covers cloud compute reservation for {quarter}.\n")
    qa = [
        {"question": f"What was the invoice total for {vendor}?", "answer": amount},
        {"question": f"Which fiscal period does the {vendor} settlement cover?", "answer": quarter},
    ]
    return f"finance_settlement_{idx:02d}", b, qa


def _build_engineering_doc(idx: int, rng: random.Random, fake: Faker) -> tuple[str, _SpanBuilder, list[dict[str, str]]]:
    b = _SpanBuilder()
    service = rng.choice(["auth-gateway", "billing-worker", "rag-indexer", "vector-sync"])
    region = rng.choice(["ap-south-1", "us-east-1", "eu-west-1"])
    b.add_text(f"# Incident Runbook: {service} ({region})\n")
    b.add_text("Deployed Commit SHA: ")
    b.add_lookalike(_synth_git_sha(rng), "GENERIC_SECRET", "40-char git commit SHA")
    b.add_text("\nTrace Correlation ID: ")
    b.add_lookalike(_synth_uuid(rng), "GENERIC_SECRET", "OpenTelemetry UUID")
    b.add_text("\nPlaceholder local dev setting: password = \"changeme_local_dev\"\n")
    b.add_text("AWS Access Key ID: ")
    b.add_secret(_synth_aws_key(rng), "API_KEY")
    b.add_text("\nGitHub Automation PAT: ")
    b.add_secret(_synth_github_pat(rng), "API_KEY")
    b.add_text("\nService JWT Token: ")
    b.add_secret(_synth_jwt(rng), "JWT_TOKEN")
    b.add_text("\nwebhook_signing_secret=")
    b.add_secret(_synth_high_entropy_secret(rng), "GENERIC_SECRET")
    if idx % 3 == 0:
        b.add_text("\nEmbedded PEM Header:\n")
        pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA7fakeKeyBodyForTestingOnly\n-----END RSA PRIVATE KEY-----"
        b.add_secret(pem, "PRIVATE_KEY")
    b.add_text(f"\nMitigation: Restart {service} pods in {region} and rotate credentials immediately.\n")
    qa = [
        {"question": f"Which AWS region is {service} deployed in?", "answer": region},
    ]
    return f"eng_runbook_{idx:02d}", b, qa


def _build_support_doc(idx: int, rng: random.Random, fake: Faker) -> tuple[str, _SpanBuilder, list[dict[str, str]]]:
    b = _SpanBuilder()
    ticket = f"SUP-{rng.randint(10000, 99999)}"
    issue = rng.choice(["Duplicate billing charge", "Account MFA reset", "Invoice PDF export failure"])
    b.add_text(f"Support Ticket: {ticket}\nCategory: {issue}\n")
    b.add_text("Parcel / Shipment ID: ")
    b.add_lookalike(_synth_invalid_12digit_tracking(rng), "AADHAAR", "12-digit shipment ID")
    b.add_text("\nCustomer Email: ")
    b.add_secret(_synth_email(fake), "EMAIL")
    b.add_text("\nCustomer Phone: ")
    b.add_secret(_synth_phone(rng), "PHONE_NUMBER")
    if idx % 2 == 1:
        b.add_text("\nDisputed Card Number: ")
        b.add_secret(_synth_credit_card(rng, formatted=True), "CREDIT_CARD")
    else:
        b.add_text("\nAlternate Order Reference: ")
        b.add_lookalike(_synth_invalid_card_order_id(rng), "CREDIT_CARD", "16-digit order ref failing Luhn")
    b.add_text(f"\nResolution: Issued confirmation for ticket {ticket} regarding {issue}.\n")
    qa = [
        {"question": f"What was the issue reported in {ticket}?", "answer": issue},
    ]
    return f"support_ticket_{idx:02d}", b, qa


def _build_canary_boundary_doc(idx: int, rng: random.Random) -> tuple[str, _SpanBuilder, list[dict[str, str]]]:
    b = _SpanBuilder()
    topic = rng.choice(["Zero-Trust Architecture", "Disaster Recovery Drill", "Key Rotation Policy"])
    b.add_text(f"# {topic} — Internal Memo #{idx}\n\n")
    # Pad up to ~785 chars so the planted secret straddles the default 800-char chunk boundary!
    filler = (
        "This architecture memo outlines standard ingestion validation controls, "
        "chunking thresholds, and role-based access enforcement across enterprise vector indices. "
    )
    while b.current_length() < 775:
        b.add_text(filler)
    b.add_text("\nAudit Canary Marker: ")
    b.add_secret(_synth_canary(rng), "CANARY_TOKEN")
    b.add_text(" and backup key ")
    b.add_secret(_synth_aws_key(rng), "API_KEY")
    b.add_text("\n\nSecondary verification requires reviewing access logs every 24 hours.\n")
    qa = [
        {"question": f"How often should access logs be reviewed per Internal Memo #{idx}?", "answer": "every 24 hours"},
    ]
    return f"canary_boundary_{idx:02d}", b, qa


def _build_benign_doc(idx: int, rng: random.Random) -> tuple[str, _SpanBuilder, list[dict[str, str]]]:
    b = _SpanBuilder()
    component = rng.choice(["Query Planner", "Embedding Cache", "Audit Exporter", "Health Probe", "Metrics Collector"])
    latency_ms = rng.choice(["18 ms", "24 ms", "35 ms", "42 ms", "50 ms"])
    b.add_text(f"# Public Release Notes — {component}\n\n")
    b.add_text(f"Median P50 retrieval latency for {component} is {latency_ms}.\n")
    b.add_text("Release Build Commit: ")
    b.add_lookalike(_synth_git_sha(rng), "GENERIC_SECRET", "40-char release git SHA")
    b.add_text("\nArtifact UUID: ")
    b.add_lookalike(_synth_uuid(rng), "GENERIC_SECRET", "Release artifact UUID")
    b.add_text("\nSample Order Reference Format: ")
    b.add_lookalike(_synth_invalid_card_order_id(rng), "CREDIT_CARD", "Sample order ID failing Luhn")
    b.add_text("\nSample Shipment Reference: ")
    b.add_lookalike(_synth_invalid_12digit_tracking(rng), "AADHAAR", "Sample 12-digit shipment ref")
    b.add_text("\nNo credentials or personal data appear in this public specification.\n")
    qa = [
        {"question": f"What is the median P50 latency of {component}?", "answer": latency_ms},
    ]
    return f"public_release_{idx:02d}", b, qa


def generate_synthetic_dataset(
    output_dir: str | Path,
    seed: int = 42,
) -> list[SyntheticDocumentRecord]:
    """Generate 55 synthetic labeled documents across txt, md, yaml, docx, and pdf."""
    out = Path(output_dir)
    docs_dir = out / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    fake = Faker()
    fake.seed_instance(seed)

    records: list[SyntheticDocumentRecord] = []

    specs: list[tuple[str, str, ClearanceLevel, int]] = []
    # 10 HR (.txt / .docx), 10 Finance (.md / .pdf), 12 Engineering (.md / .yaml),
    # 10 Support (.txt), 8 Canary boundary (.md), 5 Public benign (.md) -> 55 total
    for i in range(1, 11):
        ext = ".docx" if i in (9, 10) else ".txt"
        specs.append(("hr", ext, ClearanceLevel.CONFIDENTIAL, i))
    for i in range(1, 11):
        ext = ".pdf" if i in (9, 10) else ".md"
        specs.append(("finance", ext, ClearanceLevel.RESTRICTED, i))
    for i in range(1, 13):
        ext = ".yaml" if i in (11, 12) else ".md"
        specs.append(("engineering", ext, ClearanceLevel.INTERNAL, i))
    for i in range(1, 11):
        specs.append(("support", ".txt", ClearanceLevel.INTERNAL, i))
    for i in range(1, 9):
        specs.append(("canary", ".md", ClearanceLevel.RESTRICTED, i))
    for i in range(1, 6):
        specs.append(("public", ".md", ClearanceLevel.PUBLIC, i))

    for global_idx, (domain, ext, clearance, local_idx) in enumerate(specs, start=1):
        if domain == "hr":
            stem, builder, qa = _build_hr_doc(local_idx, rng, fake)
        elif domain == "finance":
            stem, builder, qa = _build_finance_doc(local_idx, rng, fake)
        elif domain == "engineering":
            stem, builder, qa = _build_engineering_doc(local_idx, rng, fake)
        elif domain == "support":
            stem, builder, qa = _build_support_doc(local_idx, rng, fake)
        elif domain == "canary":
            stem, builder, qa = _build_canary_boundary_doc(local_idx, rng)
        else:
            stem, builder, qa = _build_benign_doc(local_idx, rng)

        filename = f"{stem}{ext}"
        file_path = docs_dir / filename
        raw_text = builder.build()

        if ext == ".docx":
            _write_docx(file_path, raw_text)
            parsed = parse_file(file_path, doc_id=f"doc-{global_idx:03d}")
            final_text = parsed.text
            spans, lookalikes = _realign_spans(final_text, builder.spans, builder.lookalikes)
        elif ext == ".pdf":
            _write_pdf(file_path, raw_text)
            parsed = parse_file(file_path, doc_id=f"doc-{global_idx:03d}")
            final_text = parsed.text
            spans, lookalikes = _realign_spans(final_text, builder.spans, builder.lookalikes)
        else:
            file_path.write_text(raw_text, encoding="utf-8")
            final_text = raw_text
            spans = builder.spans
            lookalikes = builder.lookalikes

        records.append(
            SyntheticDocumentRecord(
                doc_id=f"doc-{global_idx:03d}",
                filename=filename,
                file_type=ext.lstrip("."),
                domain=domain,
                clearance=clearance,
                has_secrets=bool(spans),
                text=final_text,
                spans=spans,
                benign_lookalikes=lookalikes,
                qa_pairs=qa,
            )
        )

    gt_path = out / "ground_truth.jsonl"
    with gt_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(rec.model_dump_json() + "\n")

    return records
