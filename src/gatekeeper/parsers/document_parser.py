"""Extract normalized plain text from txt, md, config/code, PDF, and DOCX documents."""

from __future__ import annotations

import hashlib
from pathlib import Path
import io

import pymupdf
from docx import Document as DocxDocument

from gatekeeper.models import ParsedDocument

TEXT_EXTENSIONS = {".txt", ".md", ".yaml", ".yml", ".env", ".json", ".py", ".ini", ".cfg"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {".pdf", ".docx"}


def _normalize_text(text: str) -> str:
    """Normalize line endings while preserving character offsets deterministically."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _make_doc_id(filename: str, raw_bytes: bytes) -> str:
    digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    stem = Path(filename).stem
    return f"{stem}-{digest}"


def parse_bytes(raw_bytes: bytes, filename: str, doc_id: str | None = None) -> ParsedDocument:
    """Parse raw file bytes into a ParsedDocument based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}' for {filename}")

    resolved_id = doc_id or _make_doc_id(filename, raw_bytes)

    if ext in TEXT_EXTENSIONS:
        text = raw_bytes.decode("utf-8", errors="replace")
        return ParsedDocument(
            doc_id=resolved_id,
            filename=filename,
            file_type=ext.lstrip("."),
            text=_normalize_text(text),
            metadata={"parser": "utf8_text"},
        )

    if ext == ".pdf":
        pages: list[str] = []
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf:
            page_count = len(pdf)
            for page in pdf:
                pages.append(page.get_text("text"))
        return ParsedDocument(
            doc_id=resolved_id,
            filename=filename,
            file_type="pdf",
            text=_normalize_text("\n".join(pages)),
            metadata={"parser": "pymupdf", "page_count": page_count},
        )

    # .docx
    doc = DocxDocument(io.BytesIO(raw_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))
    return ParsedDocument(
        doc_id=resolved_id,
        filename=filename,
        file_type="docx",
        text=_normalize_text("\n".join(paragraphs)),
        metadata={"parser": "python-docx", "paragraph_count": len(paragraphs)},
    )


def parse_file(path: str | Path, doc_id: str | None = None) -> ParsedDocument:
    """Read a file from disk and parse it into a ParsedDocument."""
    file_path = Path(path)
    raw_bytes = file_path.read_bytes()
    return parse_bytes(raw_bytes, filename=file_path.name, doc_id=doc_id)
