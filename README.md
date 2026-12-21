# Sensitive-Data Gatekeeper for RAG Document Ingestion

Stop credentials, personal identifiers (PII), and confidential content before they enter the vector store — and measure leakage under an adversarial canary & extraction suite.

> **Framing Note:** Rather than claiming a mathematical proof that retrieval can never leak, this project enforces defense-in-depth at ingestion, storage, and retrieval, and **measures leakage on an adversarial test suite** while quantifying QA utility retention.

---

## Architecture (6-Week Build Roadmap)

```
Upload → Parse (txt/md/pdf/docx) → Document Scan → Policy Decision (allow / redact / quarantine / block)
  → Chunk → Re-scan Chunks → Embed → Vector Store (pgvector + clearance ACL)
  → Retrieval with ACL Filter → Cited Answer + Audit Log → Canary Leakage & Utility Suite
```

### Completed Milestones
- **Week 1 — Threat Model, Policy YAML & Synthetic Dataset**:
  - Threat model & trust boundaries: [docs/threat_model.md](docs/threat_model.md)
  - Declarative category/confidence policy: [config/policy.yaml](config/policy.yaml)
  - Deterministic 55-document multi-format corpus (`.txt`, `.md`, `.yaml`, `.docx`, `.pdf`) with 178 labeled sensitive spans and 89 benign look-alikes (invalid-Luhn order IDs, invalid-Verhoeff 12-digit tracking numbers, git SHAs, UUIDs, dev placeholders): [src/gatekeeper/eval/synthetic_gen.py](src/gatekeeper/eval/synthetic_gen.py)
- **Week 2 — Layer 1 Rules & Checksum Engine + Span-Level Evaluator**:
  - Checksum & structural validators (Luhn, Verhoeff for Aadhaar-format IDs, PAN, IFSC, Shannon entropy, UUID/hex-hash exclusions): [src/gatekeeper/detectors/validators.py](src/gatekeeper/detectors/validators.py)
  - Layer 1 rules engine with context confidence boosting and overlap resolution: [src/gatekeeper/detectors/rules.py](src/gatekeeper/detectors/rules.py)
  - Multi-format parser (`PyMuPDF`, `python-docx`, UTF-8 text/config): [src/gatekeeper/parsers/document_parser.py](src/gatekeeper/parsers/document_parser.py)
  - Exact span-level Precision / Recall / F1 evaluator: [src/gatekeeper/eval/span_eval.py](src/gatekeeper/eval/span_eval.py)

### Upcoming Milestones
- **Week 3**: NER layer (Presidio / spaCy / transformer NER), confidence fusion, consistent typed redaction (`[REDACTED:CREDIT_CARD]`, `[PERSON_1]`), chunking + boundary re-scan, quarantine queue.
- **Week 4**: PostgreSQL + `pgvector` store with clearance ACL filtering, `sentence-transformers` embeddings, FastAPI ingestion/query/review endpoints, Docker Compose.
- **Week 5**: Canary-token adversarial attack suite, QA utility benchmark (before vs. after redaction), hash-chained append-only audit log, Streamlit review-queue & chat demo UI.
- **Week 6**: GitHub Actions CI, benchmark tables, demo walkthrough.

---

## Quickstart (Weeks 1–2)

```powershell
# Generate the 55-document synthetic corpus (no real personal data)
$env:PYTHONPATH = "src"
python scripts/generate_dataset.py

# Run span-level evaluation on Layer 1 rules
python scripts/evaluate_rules.py

# Run test suite
pytest
```
