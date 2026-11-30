"""Turn resume files into text plus layout diagnostics, without any LLM.

Word: python-docx's paragraph list skips tables and text boxes (one resume keeps the candidate's
name in a text box), and stripping XML tags naively leaks drawing offsets into the text as
phone-like numbers. So the .docx XML is walked directly, in reading order, taking only real text
runs, table cells and text boxes (skipping the duplicate VML fallback copy of each box).

PDF: pypdf gives the text layer. The LLM receives the PDF itself, so a broken text layer
(unmapped ligatures, interleaved columns) only affects keyword search, and it is reported.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from pathlib import Path

from defusedxml import ElementTree as SafeET
from pypdf import PdfReader

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
DC = "{http://purl.org/dc/elements/1.1/}"
CP = "{http://schemas.openxmlformats.org/package/2006/metadata/core-properties}"
DCTERMS = "{http://purl.org/dc/terms/}"

SUPPORTED_SUFFIXES = {".docx", ".pdf"}
MAX_FILE_BYTES = 20 * 1024 * 1024          # refuse anything bigger than a plausible resume
MAX_UNZIPPED_BYTES = 100 * 1024 * 1024     # zip-bomb guard for .docx
FILENAME_DATE = re.compile(r"(?<!\d)(20\d{2})(0[1-9]|1[0-2])(?!\d)")
LIGATURE_PLACEHOLDER = "�"


@dataclass
class Document:
    """Source text, content identity and diagnostics passed to parsing and review.

    ``text`` preserves extraction output; ``search_text`` applies the search-only
    glyph repair. ``error`` records a format/parser failure for batch reporting.
    """

    file: str
    sha256: str
    format: str
    bytes: int
    text: str = ""
    search_text: str = ""
    as_of: str | None = None
    as_of_source: str | None = None
    metadata: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict:
        """Return the serializable document shape used by the pipeline snapshot."""
        return asdict(self)


def sha256_file(path: Path) -> str:
    """Identify identical file contents independently of the uploaded filename."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalise_for_search(text: str) -> str:
    """NFKC folds real ligature characters (ﬁ -> fi). Glyphs with no Unicode mapping arrive as U+FFFD;
    in these resumes they are almost always the 'ti' ligature (Quan�ta�ve), so that is the best guess."""
    text = unicodedata.normalize("NFKC", text)
    return text.replace(LIGATURE_PLACEHOLDER, "ti")


# ---------------------------------------------------------------- Word (.docx)

def _run_text(element, parts: list[str], boxes: list) -> None:
    """Collect text under `element` in order, diverting text boxes to `boxes`."""
    for child in element:
        tag = child.tag
        if tag == f"{MC}Fallback":            # VML duplicate of the drawing in mc:Choice
            continue
        if tag == f"{W}txbxContent":
            boxes.append(child)
            continue
        if tag in (f"{W}delText", f"{W}instrText"):   # deleted tracked changes, field codes
            continue
        if tag == f"{W}t":
            parts.append(child.text or "")
        elif tag == f"{W}tab":
            parts.append("\t")
        elif tag in (f"{W}br", f"{W}cr"):
            parts.append("\n")
        else:
            _run_text(child, parts, boxes)


def _blocks(container, origin: str, out: list[dict]) -> None:
    """Append paragraphs and table rows from a body, cell or text box, in reading order."""
    for child in container:
        if child.tag == f"{W}p":
            parts: list[str] = []
            boxes: list = []
            _run_text(child, parts, boxes)
            text = "".join(parts).strip()
            if text:
                out.append({"origin": origin, "text": text})
            for box in boxes:
                _blocks(box, "textbox", out)
        elif child.tag == f"{W}tbl":
            for row in child.findall(f"{W}tr"):      # direct rows; nested tables recurse via cells
                cells = []
                for cell in row.findall(f"{W}tc"):
                    inner: list[dict] = []
                    _blocks(cell, origin, inner)
                    cell_text = " ".join(b["text"] for b in inner).strip()
                    if cell_text:
                        cells.append(cell_text)
                if cells:
                    out.append({"origin": "table" if origin == "body" else origin, "text": " | ".join(cells)})
        elif child.tag == f"{W}sdt":          # content controls wrap ordinary blocks
            content = child.find(f"{W}sdtContent")
            if content is not None:
                _blocks(content, origin, out)


def _core_properties(zf: zipfile.ZipFile) -> dict:
    """Read provenance metadata; it is not evidence of the candidate's identity."""
    if "docProps/core.xml" not in zf.namelist():
        return {}
    root = SafeET.fromstring(zf.read("docProps/core.xml"))
    wanted = {
        "title": f"{DC}title", "author": f"{DC}creator", "last_modified_by": f"{CP}lastModifiedBy",
        "created": f"{DCTERMS}created", "modified": f"{DCTERMS}modified",
    }
    props = {}
    for key, tag in wanted.items():
        node = root.find(tag)
        text = (node.text or "").strip() if node is not None else ""
        if text:
            props[key] = text
    return props


def _docx(path: Path, doc: Document) -> None:
    """Populate a document from text runs plus separate layout diagnostics."""
    with zipfile.ZipFile(path) as zf:
        if sum(info.file_size for info in zf.infolist()) > MAX_UNZIPPED_BYTES:
            raise ValueError("unzipped size exceeds limit")
        xml = zf.read("word/document.xml")
        root = SafeET.fromstring(xml)
        body = root.find(f"{W}body")
        blocks: list[dict] = []
        _blocks(body, "body", blocks)

        header_footer = []
        for name in sorted(zf.namelist()):
            if re.fullmatch(r"word/(header|footer)\d*\.xml", name):
                hf_blocks: list[dict] = []
                _blocks(SafeET.fromstring(zf.read(name)), "header_footer", hf_blocks)
                header_footer.extend(b["text"] for b in hf_blocks)

        media = [n for n in zf.namelist() if n.startswith("word/media/")]
        doc.metadata = _core_properties(zf)

    raw = xml.decode("utf-8", errors="replace")
    runs_with_text = re.findall(r"<w:r[ >](?:(?!</w:r>).)*?</w:r>", raw, flags=re.S)

    def count_runs(pattern: str) -> int:
        return sum(1 for r in runs_with_text
                   if re.search(pattern, r) and re.search(r"<w:t(?: [^>]*)?>[^<]*\S[^<]*</w:t>", r))

    # Drawing anchors carry numeric offsets as element text; a tag-stripping extractor glues them
    # into the resume text. Record what that would look like so the quality step can show it.
    offsets = re.findall(r"<wp:posOffset>(-?\d+)</wp:posOffset>", raw)
    artefacts = []
    for i in range(0, len(offsets) - 1, 2):
        artefacts.append(offsets[i] + offsets[i + 1])

    doc.text = "\n".join(b["text"] for b in blocks)
    doc.diagnostics = {
        "blocks": len(blocks),
        "tables": raw.count("<w:tbl>"),
        "table_rows_with_text": sum(1 for b in blocks if b["origin"] == "table"),
        "textboxes": sum(1 for b in blocks if b["origin"] == "textbox"),
        "textbox_text": [b["text"] for b in blocks if b["origin"] == "textbox"],
        "header_footer_text": header_footer,
        "images": len(media),
        "hidden_text_runs": count_runs(r"<w:vanish/>"),
        "white_text_runs": count_runs(r'w:color w:val="FFFFFF"'),
        "tiny_font_runs": count_runs(r'<w:sz w:val="[1-7]"/>'),
        "naive_extraction_artefacts": artefacts,
    }
    if doc.metadata.get("modified"):
        doc.as_of, doc.as_of_source = doc.metadata["modified"][:10], "Word metadata (last modified)"
    elif doc.metadata.get("created"):
        doc.as_of, doc.as_of_source = doc.metadata["created"][:10], "Word metadata (created)"


# ---------------------------------------------------------------- PDF

def _pdf(path: Path, doc: Document) -> None:
    """Read the PDF text layer and metadata, retaining signs that vision is needed."""
    reader = PdfReader(path)
    if reader.is_encrypted:
        raise ValueError("encrypted PDF")
    pages = [page.extract_text() or "" for page in reader.pages]
    doc.text = "\n".join(pages).strip()

    meta = reader.metadata or {}
    doc.metadata = {
        key: str(meta.get(f"/{key.title()}")).strip()
        for key in ("title", "author", "creator", "producer")
        if meta.get(f"/{key.title()}")
    }
    for attr, key in (("modification_date", "modified"), ("creation_date", "created")):
        try:
            value = getattr(reader.metadata, attr, None) if reader.metadata else None
        except Exception:      # malformed date strings are common in PDFs
            value = None
        if isinstance(value, datetime):
            doc.metadata[key] = value.isoformat()

    images = 0
    for page in reader.pages:
        try:
            images += len(page.images)
        except Exception:
            pass
    doc.diagnostics = {
        "pages": len(reader.pages),
        "chars": len(doc.text),
        "images": images,
        "unmapped_glyphs": doc.text.count(LIGATURE_PLACEHOLDER),
        "words_with_unmapped_glyphs": sorted(set(re.findall(r"\S*�\S*", doc.text))),
        "likely_scanned": len(doc.text) < 200 and images > 0,
    }
    if doc.metadata.get("modified"):
        doc.as_of, doc.as_of_source = doc.metadata["modified"][:10], "PDF metadata (modified)"
    elif doc.metadata.get("created"):
        doc.as_of, doc.as_of_source = doc.metadata["created"][:10], "PDF metadata (created)"


# ---------------------------------------------------------------- entry point

def extract(path: Path, today: date | None = None) -> Document:
    """Extract one readable file and choose its reference date for later calculations.

    Filename dates outrank metadata; the supplied processing date is the fallback.
    Parsing failures become ``Document.error``; filesystem read failures still raise.
    """
    data = path.read_bytes()
    doc = Document(file=path.name, sha256=hashlib.sha256(data).hexdigest(),
                   format=path.suffix.lower().lstrip("."), bytes=len(data))
    try:
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("file too large")
        if doc.format == "docx":
            _docx(path, doc)
        elif doc.format == "pdf":
            _pdf(path, doc)
        else:
            raise ValueError(f"unsupported format .{doc.format}")
    except Exception as exc:              # one bad file must not stop a batch
        doc.error = f"{type(exc).__name__}: {exc}"

    # A version date in the file name ("... 202405.pdf") beats document metadata.
    match = FILENAME_DATE.search(path.stem)
    if match:
        doc.as_of, doc.as_of_source = f"{match.group(1)}-{match.group(2)}-01", "date in file name"
    if not doc.as_of:
        doc.as_of, doc.as_of_source = (today or date.today()).isoformat(), "processing date (no document date)"
    doc.search_text = normalise_for_search(doc.text)
    return doc


def discover(input_dir: Path) -> list[Path]:
    """Resume files in input_dir; anything else (the brief, temp files) is ignored."""
    return sorted(p for p in input_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith("~$"))
