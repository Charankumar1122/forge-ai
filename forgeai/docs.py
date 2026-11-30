"""Document loading + chunking (PDF / TXT / MD / CSV / DOCX / JSON)."""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

SUPPORTED = {".pdf", ".txt", ".md", ".csv", ".docx", ".json"}


@dataclass
class Document:
    name: str
    path: str
    kind: str                      # pdf | text | csv | docx | json
    text: str
    pages: int = 1
    columns: list[str] = field(default_factory=list)   # csv only
    rows: list[dict] = field(default_factory=list)     # csv only

    def profile(self, n: int = 400) -> dict:
        return {"name": self.name, "kind": self.kind, "chars": len(self.text), "pages": self.pages,
                "columns": self.columns, "n_rows": len(self.rows), "preview": self.text[:n].replace("\n", " ")}


@dataclass
class Chunk:
    id: str                        # e.g. "leave_policy.pdf#3"
    doc: str
    text: str
    idx: int
    section: str = ""


def _read_pdf(path: Path) -> tuple[str, int]:
    try:
        from pypdf import PdfReader
        r = PdfReader(str(path))
        pages = [(p.extract_text() or "") for p in r.pages]
        text = "\n\n".join(pages)
        if len(text.strip()) > 20:
            return text, len(pages)
    except Exception:
        pass
    import pdfplumber
    with pdfplumber.open(str(path)) as pdf:
        pages = [(p.extract_text() or "") for p in pdf.pages]
    return "\n\n".join(pages), len(pages)


def _clean(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_document(path: Path) -> Optional[Document]:
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        return None
    if ext == ".pdf":
        text, pages = _read_pdf(path)
        return Document(path.name, str(path), "pdf", _clean(text), pages)
    if ext in (".txt", ".md"):
        return Document(path.name, str(path), "text", _clean(path.read_text(encoding="utf-8", errors="ignore")))
    if ext == ".json":
        return Document(path.name, str(path), "json", json.dumps(json.loads(path.read_text()), indent=1))
    if ext == ".csv":
        raw = path.read_text(encoding="utf-8", errors="ignore")
        rows = list(csv.DictReader(io.StringIO(raw)))
        cols = list(rows[0].keys()) if rows else []
        lines = [" | ".join(f"{c}: {r.get(c, '')}" for c in cols) for r in rows]
        return Document(path.name, str(path), "csv", "\n".join(lines), 1, cols, rows)
    if ext == ".docx":
        try:
            import docx  # python-docx
            d = docx.Document(str(path))
            return Document(path.name, str(path), "docx", _clean("\n".join(p.text for p in d.paragraphs)))
        except ImportError:
            return None
    return None


def load_folder(folder: str | Path) -> list[Document]:
    docs = []
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file():
            d = load_document(p)
            if d and d.text.strip():
                docs.append(d)
    return docs


def _is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line.split()) > 9 or len(line) > 80:
        return False
    if line.startswith("#"):
        return True
    if line.endswith((".", ",", ";", ":")):
        return False
    return line.isupper() or line.istitle() or re.match(r"^\d+(\.\d+)*[.)]?\s+[A-Z]", line) is not None


def chunk_document(doc: Document, chunk_size: int = 600, overlap: int = 80) -> list[Chunk]:
    """Paragraph-aware packing; CSV by rows; the nearest heading is carried into each chunk."""
    chunks: list[Chunk] = []
    if doc.kind == "csv":
        buf: list[str] = []
        size = 0
        for line in doc.text.split("\n"):
            if buf and size + len(line) > chunk_size:
                chunks.append(Chunk(f"{doc.name}#{len(chunks)}", doc.name, "\n".join(buf), len(chunks)))
                buf, size = [], 0
            buf.append(line)
            size += len(line) + 1
        if buf:
            chunks.append(Chunk(f"{doc.name}#{len(chunks)}", doc.name, "\n".join(buf), len(chunks)))
        return chunks

    section = ""
    pieces: list[tuple[str, str]] = []
    for para in re.split(r"\n\s*\n", doc.text):
        para = para.strip()
        if not para:
            continue
        lines = para.split("\n")
        if len(lines) == 1 and _is_heading(lines[0]):
            section = lines[0].lstrip("# ").strip()
            continue
        if len(lines) > 1 and _is_heading(lines[0]):
            section = lines[0].lstrip("# ").strip()
            lines = lines[1:]
        pieces.append((section, " ".join(l.strip() for l in lines)))

    flat: list[tuple[str, str]] = []
    for sec, para in pieces:
        if len(para) <= chunk_size:
            flat.append((sec, para))
            continue
        cur = ""
        for s in re.split(r"(?<=[.!?])\s+", para):
            if cur and len(cur) + len(s) + 1 > chunk_size:
                flat.append((sec, cur))
                cur = s
            else:
                cur = f"{cur} {s}".strip()
        if cur:
            flat.append((sec, cur))

    cur_text, cur_sec = "", ""
    for sec, para in flat:
        if cur_text and (len(cur_text) + len(para) + 1 > chunk_size or sec != cur_sec):
            chunks.append(_mk(doc, len(chunks), cur_sec, cur_text))
            tail = cur_text[-overlap:] if overlap and sec == cur_sec else ""
            tail = tail[tail.find(" ") + 1:] if tail else ""
            cur_text = f"{tail} {para}".strip()
        else:
            cur_text = f"{cur_text} {para}".strip()
        cur_sec = sec
    if cur_text:
        chunks.append(_mk(doc, len(chunks), cur_sec, cur_text))
    return chunks


def _mk(doc: Document, idx: int, section: str, text: str) -> Chunk:
    return Chunk(f"{doc.name}#{idx}", doc.name, f"({section}) {text}" if section else text, idx, section)


def chunk_all(docs: list[Document], chunk_size: int = 600, overlap: int = 80) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, chunk_size, overlap))
    return out
