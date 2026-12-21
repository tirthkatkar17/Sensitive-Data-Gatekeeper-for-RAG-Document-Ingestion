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
- **Week 3 — Initial NER and ingestion pipeline**:
  - Layer 2 NER for `PERSON`, `ORG`, and `LOC`, with optional Presidio, spaCy, and Transformers adapters plus deterministic contextual fallback: [src/gatekeeper/detectors/ner.py](src/gatekeeper/detectors/ner.py)
  - Confidence fusion with the rules detector: [src/gatekeeper/detectors/fusion.py](src/gatekeeper/detectors/fusion.py)
  - Document scan, typed/coreference-preserving redaction, chunking, chunk re-scan, and an in-memory quarantine review queue: [src/gatekeeper/ingestion.py](src/gatekeeper/ingestion.py)
- **Week 4 — Initial API and vector-store integration**:
  - PostgreSQL/pgvector persistence and SQL-level clearance filtering: [src/gatekeeper/storage.py](src/gatekeeper/storage.py)
  - Lazy sentence-transformer embeddings: [src/gatekeeper/embeddings.py](src/gatekeeper/embeddings.py)
  - FastAPI upload, query, and restricted quarantine review endpoints: [src/gatekeeper/api.py](src/gatekeeper/api.py)
  - Local PostgreSQL + API services: [docker-compose.yml](docker-compose.yml)

### Upcoming Milestones
- **Week 5**: Canary-token adversarial attack suite, QA utility benchmark (before vs. after redaction), hash-chained append-only audit log, Streamlit review-queue & chat demo UI.
- **Week 6**: GitHub Actions CI, benchmark tables, demo walkthrough.

---

## Quickstart

```powershell
python -m pip install -e ".[dev]"

# Generate the 55-document synthetic corpus (no real personal data)
python scripts/generate_dataset.py

# Run span-level evaluation on Layer 1 rules
python scripts/evaluate_rules.py

# Run test suite
python -m pytest
```

### Week 3 ingestion API

```python
from gatekeeper.ingestion import IngestionPipeline
from gatekeeper.models import QuarantineStatus
from gatekeeper.parsers.document_parser import parse_file

pipeline = IngestionPipeline()
result = pipeline.ingest(parse_file("data/synthetic/docs/hr_onboarding_01.txt"))

if result.disposition == "ready":
    chunks = result.chunks
elif result.quarantine_item_id:
    item = next(
        review
        for review in pipeline.pending_reviews()
        if review.item_id == result.quarantine_item_id
    )
    reviewed = pipeline.review(
        item.item_id,
        QuarantineStatus.APPROVED_REDACT,
        reviewer="reviewer-1",
    )
    chunks = reviewed.chunks
else:
    chunks = []
```

Only store chunks from a `ready` result. The Week 3 quarantine queue is in-memory; its pending items include the source text and must be restricted to authorized reviewers. The Week 4 API below persists approved chunks and adds embedding-based retrieval.

### Start the Week 4 API and vector store

The API persists only `ready` redacted chunks. Search clearance is derived from the caller's API key and applied in the PostgreSQL vector query, not after retrieval. Configure keys as a JSON object mapping token strings to their maximum clearance; never commit real tokens or production database passwords.

```powershell
# Configure a local reviewer and a lower-clearance caller (use unique secrets)
$env:POSTGRES_PASSWORD = "replace-with-a-local-password"
$env:GATEKEEPER_API_KEYS = '{"local-admin":"restricted","local-reader":"public"}'

docker compose up --build
```

PostgreSQL is published on host port `5433` by default to avoid conflicts with a local PostgreSQL service; override it with `POSTGRES_HOST_PORT` if needed.

The first request that embeds text downloads the configured model and can take time:
`sentence-transformers/all-MiniLM-L6-v2` (384 dimensions). The model is cached in a Docker volume. The API is at `http://localhost:8000`; interactive OpenAPI docs are at `http://localhost:8000/docs`.

#### Run locally with FastAPI/Uvicorn (no Docker)

For development or when Docker is unavailable, choose the explicitly non-persistent in-memory store and deterministic feature-hashing embeddings. This starts the upload, query, and review routes without PostgreSQL or model downloads:

```powershell
python -m pip install -e ".[dev]"
$env:GATEKEEPER_STORAGE = "memory"
$env:EMBEDDING_BACKEND = "hashing"
$env:GATEKEEPER_API_KEYS = '{"local-admin":"restricted","local-reader":"public"}'
python -m uvicorn gatekeeper.api:app --host 127.0.0.1 --port 8000
```

In this mode, both documents and embeddings are held only in process memory and disappear when Uvicorn exits. Feature hashing is for local smoke tests only; use the PostgreSQL + sentence-transformers setup for persistent vector search and deployments.

```powershell
# Upload a document as public (only redacted chunks are stored)
curl.exe -X POST "http://localhost:8000/documents" `
  -H "X-API-Key: local-reader" `
  -F "clearance=public" `
  -F "file=@data/synthetic/docs/public_release_01.md"

# Retrieve only content at or below the API key's clearance
curl.exe -X POST "http://localhost:8000/query" `
  -H "Content-Type: application/json" `
  -H "X-API-Key: local-reader" `
  -d '{"query":"What is the release about?","top_k":5}'

# List/review quarantined documents (restricted key only)
curl.exe "http://localhost:8000/quarantine" -H "X-API-Key: local-admin"
```

With `GATEKEEPER_API_KEYS` unset, requests have public query clearance, but uploads and quarantine review are unavailable. The Week 3 review queue remains in-memory, so pending reviews are lost when the API restarts; documents and ready chunks are persisted in PostgreSQL. The Compose database password default is for local development only—set `POSTGRES_PASSWORD` to a unique secret before use.

Run the test suite with:

```powershell
python -m pip install -e ".[dev]"
python -m pytest
```
