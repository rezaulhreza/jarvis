"""Turn files into plain text for the knowledge base.

Standard library only, except pypdf for PDF files, which is imported on demand.
DOCX and HTML headings become Markdown headings so the chunker can keep them.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

DEFAULT_MAX_BYTES = 20 * 1024 * 1024
_MAX_XML_BYTES = 100 * 1024 * 1024  # a small DOCX can unzip to a huge XML file


class KnowledgeError(Exception):
    """A knowledge base operation failed. The message is safe to show to the user."""


class UnsupportedDocument(KnowledgeError):
    """The file type cannot be read as text. ``by_type`` is true when the type itself is the reason."""

    def __init__(self, message: str, by_type: bool = False):
        super().__init__(message)
        self.by_type = by_type


@dataclass
class ExtractedDoc:
    text: str
    title: str
    kind: str  # "text" | "markdown" | "code" | "pdf" | "docx" | "html" | "data"
    pages: int | None = None


_KINDS: dict[str, set[str]] = {
    "markdown": {".md", ".markdown", ".mdx"},
    "html": {".html", ".htm", ".xhtml"},
    "pdf": {".pdf"},
    "docx": {".docx"},
    "data": {".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".yaml", ".yml", ".toml", ".xml", ".ini", ".cfg"},
    "text": {".txt", ".text", ".rst", ".log", ".org", ".adoc", ".tex"},
    "code": {
        ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".go", ".rs", ".java", ".kt", ".swift",
        ".c", ".h", ".cpp", ".hpp", ".cc", ".cs", ".rb", ".php", ".sh", ".bash", ".zsh", ".fish", ".sql",
        ".lua", ".r", ".scala", ".dart", ".ex", ".exs", ".vue", ".svelte", ".css", ".scss", ".tf", ".proto",
        ".graphql",
    },
}
_UNSUPPORTED: dict[str, set[str]] = {
    "Images cannot be indexed as text.": {
        ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".ico", ".heic", ".avif", ".svg",
    },
    "Audio files cannot be indexed as text.": {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".opus"},
    "Video files cannot be indexed as text.": {".mp4", ".mov", ".mkv", ".avi", ".webm"},
    "Archives cannot be indexed. Extract the archive, then add the folder.": {
        ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".dmg", ".iso", ".jar", ".whl",
    },
    "This document format is not supported. Convert it to PDF, DOCX or text.": {
        ".doc", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".pages", ".numbers", ".key", ".epub",
    },
}
_SUFFIX_KIND = {suffix: kind for kind, suffixes in _KINDS.items() for suffix in suffixes}
_SUFFIX_REASON = {suffix: reason for reason, suffixes in _UNSUPPORTED.items() for suffix in suffixes}


def detect_kind(filename: str) -> str | None:
    """The kind for a file name, or None when only the content can tell.

    Raises UnsupportedDocument for a known unreadable type, so a caller can
    reject the file before it reads the bytes.
    """
    suffix = Path(filename).suffix.lower()
    if suffix in _SUFFIX_REASON:
        raise UnsupportedDocument(f"{filename}: {_SUFFIX_REASON[suffix]}", by_type=True)
    return _SUFFIX_KIND.get(suffix)


def extract_text(path: Path, max_bytes: int = DEFAULT_MAX_BYTES) -> ExtractedDoc:
    """Read a file from disk and return its text."""
    path = Path(path)
    detect_kind(path.name)
    try:
        size = path.stat().st_size
        if size > max_bytes:
            raise KnowledgeError(_too_large(path.name, size, max_bytes))
        data = path.read_bytes()
    except OSError as exc:
        raise KnowledgeError(f"Cannot read {path.name}: {exc.strerror or exc}") from exc
    return extract_bytes(data, path.name, max_bytes)


def extract_bytes(data: bytes, filename: str, max_bytes: int = DEFAULT_MAX_BYTES) -> ExtractedDoc:
    """Return the text of an in-memory file, such as an uploaded attachment."""
    if len(data) > max_bytes:
        raise KnowledgeError(_too_large(filename, len(data), max_bytes))
    kind = detect_kind(filename)
    stem = Path(filename).stem or filename
    if kind == "pdf":
        return _pdf(data, filename, stem)
    if kind == "docx":
        return _docx(data, filename, stem)
    text = _decode(data, filename)
    if kind == "html":
        parser = _HTMLText()
        parser.feed(text)
        parser.close()
        return ExtractedDoc(parser.text(), parser.title.strip() or stem, "html")
    title = _first_heading(text) if kind == "markdown" else None
    return ExtractedDoc(text, title or stem, kind or "text")


def _too_large(filename: str, size: int, max_bytes: int) -> str:
    return f"{filename} is {size / 1e6:.1f} MB. The limit is {max_bytes / 1e6:.0f} MB."


def _decode(data: bytes, filename: str) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data.decode("utf-16", errors="replace")
    elif b"\x00" in data[:8192]:
        raise UnsupportedDocument(f"{filename} is a binary file and cannot be indexed as text.", by_type=True)
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _first_heading(text: str) -> str | None:
    match = re.search(r"^#{1,6}\s+(.+?)\s*#*\s*$", text, re.MULTILINE)
    return match.group(1) if match else None


def _pdf(data: bytes, filename: str, stem: str) -> ExtractedDoc:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise UnsupportedDocument("Reading PDF files needs pypdf. Install it with: pip install pypdf") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnsupportedDocument(f"{filename} is password-protected.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        title = reader.metadata.title if reader.metadata else None
    except UnsupportedDocument:
        raise
    except Exception as exc:  # pypdf raises many unrelated types on a damaged file
        raise KnowledgeError(f"Cannot read {filename}: {exc}") from exc
    text = "\n\n".join(page for page in pages if page)
    if not text:
        raise UnsupportedDocument(f"{filename} has no text layer. It may be a scan.")
    return ExtractedDoc(text, (title or "").strip() or stem, "pdf", pages=len(pages))


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_DC_TITLE = "{http://purl.org/dc/elements/1.1/}title"


def _docx(data: bytes, filename: str, stem: str) -> ExtractedDoc:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > _MAX_XML_BYTES:
                raise KnowledgeError(f"{filename} is too large to read.")
            root = ElementTree.fromstring(archive.read(info))
            title = _docx_core_title(archive)
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise KnowledgeError(f"{filename} is not a valid DOCX file.") from exc
    paragraphs = []
    for para in root.iter(f"{_W}p"):
        text = "".join(_docx_run(node) for node in para.iter()).strip()
        if not text:
            continue
        style = para.find(f"{_W}pPr/{_W}pStyle")
        level = _docx_heading_level(style.get(f"{_W}val", "") if style is not None else "")
        paragraphs.append(f"{'#' * level} {text}" if level else text)
    body = "\n\n".join(paragraphs)
    return ExtractedDoc(body, title or _first_heading(body) or stem, "docx")


def _docx_run(node: ElementTree.Element) -> str:
    if node.tag == f"{_W}t":
        return node.text or ""
    if node.tag == f"{_W}tab":
        return "\t"
    if node.tag in (f"{_W}br", f"{_W}cr"):
        return "\n"
    return ""


def _docx_heading_level(style: str) -> int:
    if style.lower() == "title":
        return 1
    match = re.fullmatch(r"heading\s*([1-6])", style.lower())
    return int(match.group(1)) if match else 0


def _docx_core_title(archive: zipfile.ZipFile) -> str | None:
    try:
        node = ElementTree.fromstring(archive.read("docProps/core.xml")).find(_DC_TITLE)
    except (KeyError, ElementTree.ParseError):
        return None
    return (node.text or "").strip() or None if node is not None else None


_HTML_SKIP = frozenset({"script", "style", "noscript", "template", "svg"})
_HTML_BLOCK = frozenset({
    "p", "div", "section", "article", "header", "footer", "main", "aside", "nav", "ul", "ol", "table",
    "tr", "blockquote", "br", "hr", "figure", "figcaption", "dl", "dt", "dd", "form",
})


class _HTMLText(HTMLParser):
    """Visible text of an HTML page, with headings, list items and code kept as Markdown."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._parts: list[str] = []
        self._skip = 0
        self._pre = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._in_title = True
        elif tag in _HTML_SKIP:
            self._skip += 1
        elif self._skip:
            return
        elif re.fullmatch(r"h[1-6]", tag):
            self._parts.append(f"\n\n{'#' * int(tag[1])} ")
        elif tag == "li":
            self._parts.append("\n- ")
        elif tag == "pre":
            self._pre += 1
            self._parts.append("\n\n```\n")
        elif tag in ("td", "th"):
            self._parts.append(" ")
        elif tag in _HTML_BLOCK:
            self._parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag in _HTML_SKIP:
            self._skip = max(0, self._skip - 1)
        elif self._skip:
            return
        elif tag == "pre" and self._pre:
            self._pre -= 1
            self._parts.append("\n```\n\n")
        elif tag in _HTML_BLOCK or re.fullmatch(r"h[1-6]", tag):
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._skip:
            return
        elif self._pre:
            self._parts.append(data)
        else:
            text = re.sub(r"\s+", " ", data)
            if self._parts and self._parts[-1].endswith("\n"):
                text = text.lstrip()
            self._parts.append(text)

    def text(self) -> str:
        joined = re.sub(r"[ \t]+\n", "\n", "".join(self._parts))
        return re.sub(r"\n{3,}", "\n\n", joined).strip()
