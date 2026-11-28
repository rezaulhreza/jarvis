"""What the file previews need from the server: content types for raw files, and spreadsheets and Word
files turned into data the web UI shows (a table per sheet, or Markdown). Standard library only."""

from __future__ import annotations

import csv
import datetime
import io
import mimetypes
import re
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

MAX_ROWS = 500  # rows of a sheet the table view shows
MAX_COLS = 60
MAX_SHEETS = 20
_MAX_XML = 64 * 1024 * 1024  # uncompressed size of one sheet part

# Types the browser shows itself. Everything else that is text is served as plain text.
_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp",
    ".avif": "image/avif", ".bmp": "image/bmp", ".ico": "image/x-icon", ".svg": "image/svg+xml",
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime", ".ogv": "video/ogg",
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4", ".aac": "audio/aac", ".ogg": "audio/ogg",
    ".oga": "audio/ogg", ".opus": "audio/ogg", ".flac": "audio/flac",
    ".pdf": "application/pdf", ".html": "text/html", ".htm": "text/html", ".css": "text/css",
    ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".csv": "text/csv",
    ".woff": "font/woff", ".woff2": "font/woff2", ".ttf": "font/ttf", ".otf": "font/otf",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
# A page or a picture that can hold script runs in a sandbox of its own: no access to Jarvis or its data.
ACTIVE = {"text/html", "image/svg+xml"}  # other XML types are served as plain text
SANDBOX = "sandbox allow-scripts"


def content_type(path: Path, head: bytes) -> str:
    """The type to serve a file with. Unknown text is plain text; unknown binary data is a download."""
    known = _TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or ""
    if known.startswith(("image/", "video/", "audio/", "font/")) or known in _TYPES.values():
        return known + ("; charset=utf-8" if known.startswith("text/") or known == "application/json" else "")
    return "text/plain; charset=utf-8" if is_text(head) else "application/octet-stream"


def is_text(head: bytes) -> bool:
    if b"\0" in head:
        return False
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as exc:
        return exc.start >= len(head) - 4  # only a character cut at the end of the sample
    return True


def headers(media_type: str) -> dict[str, str]:
    found = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    if media_type.split(";")[0] in ACTIVE:
        found["Content-Security-Policy"] = SANDBOX
    if media_type == "application/octet-stream":
        found["Content-Disposition"] = "attachment"
    return found


# --- structured previews ---------------------------------------------------------

class PreviewError(Exception):
    pass


def structured(path: Path) -> dict[str, Any]:
    """A spreadsheet as tables, or a Word file as Markdown, for the preview."""
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        return xlsx(path)
    if suffix == ".csv" or suffix == ".tsv":
        return delimited(path, "\t" if suffix == ".tsv" else ",")
    if suffix == ".docx":
        from ..knowledge import KnowledgeError, extract_bytes
        try:
            return {"kind": "document", "markdown": extract_bytes(path.read_bytes(), path.name).text}
        except KnowledgeError as exc:
            raise PreviewError(str(exc)) from exc
    if suffix == ".xls":
        raise PreviewError("This is the old Excel format (.xls), which Jarvis cannot read. Save it as .xlsx to see it here.")
    raise PreviewError("Jarvis has no preview for this type of file.")


def delimited(path: Path, separator: str = ",") -> dict[str, Any]:
    rows: list[list[str]] = []
    more = False
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.reader(handle, delimiter=separator):
            if len(rows) >= MAX_ROWS:
                more = True
                break
            rows.append(row[:MAX_COLS])
    return {"kind": "table", "sheets": [{"name": path.name, "rows": rows, "more": more}]}


_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def xlsx(path: Path) -> dict[str, Any]:
    """The first rows of each sheet. Cells show their stored value: a date shows as its serial number."""
    try:
        with zipfile.ZipFile(path) as archive:
            strings = _shared_strings(archive)
            dates = _date_styles(archive)
            targets = {rel.get("Id"): rel.get("Target", "") for rel in
                       _xml(archive, "xl/_rels/workbook.xml.rels").iter(f"{_REL}Relationship")}
            sheets = []
            for sheet in _xml(archive, "xl/workbook.xml").iter(f"{_S}sheet"):
                if len(sheets) >= MAX_SHEETS:
                    break
                target = targets.get(sheet.get(f"{_R}id"), "")
                part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
                rows, more = _sheet_rows(archive, part, strings, dates)
                sheets.append({"name": sheet.get("name") or f"Sheet {len(sheets) + 1}", "rows": rows, "more": more})
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError, OSError) as exc:
        raise PreviewError(f"{path.name} is not a valid Excel file.") from exc
    return {"kind": "table", "sheets": sheets}


def _xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    info = archive.getinfo(name)
    if info.file_size > _MAX_XML:
        raise PreviewError("This file is too large to preview.")
    return ElementTree.fromstring(archive.read(info))


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = _xml(archive, "xl/sharedStrings.xml")
    except KeyError:
        return []
    return ["".join(node.text or "" for node in item.iter(f"{_S}t")) for item in root.iter(f"{_S}si")]


def _column(reference: str) -> int:
    letters = re.match(r"[A-Z]+", reference or "")
    number = 0
    for letter in letters.group(0) if letters else "":
        number = number * 26 + ord(letter) - 64
    return number - 1


_DATE_FORMATS = {14, 15, 16, 17, 22, 45, 46, 47}  # the built-in number formats that show a date or a time


def _date_styles(archive: zipfile.ZipFile) -> set[int]:
    """The cell styles (``s`` attributes) that show a date: a built-in date format, or a custom one with y, m or d."""
    try:
        root = _xml(archive, "xl/styles.xml")
    except KeyError:
        return set()
    custom = {int(item.get("numFmtId", "0")) for item in root.iter(f"{_S}numFmt")
              if re.search(r"[ymd]", re.sub(r'"[^"]*"|\[[^\]]*\]', "", (item.get("formatCode") or "").lower()))}
    styles = root.find(f"{_S}cellXfs")
    return {index for index, xf in enumerate(styles if styles is not None else [])
            if int(xf.get("numFmtId", "0")) in _DATE_FORMATS | custom}


def _date(serial: str) -> str:
    """A spreadsheet date serial number as ISO text: days since 30 December 1899, with the time as a fraction."""
    try:
        moment = datetime.datetime(1899, 12, 30) + datetime.timedelta(days=float(serial))
    except (ValueError, OverflowError):
        return serial
    return moment.date().isoformat() if moment.time() == datetime.time() else moment.isoformat(sep=" ", timespec="minutes")


def _sheet_rows(archive: zipfile.ZipFile, part: str, strings: list[str],
                dates: set[int] = frozenset()) -> tuple[list[list[str]], bool]:
    info = archive.getinfo(part)
    rows: list[list[str]] = []
    with archive.open(info) as handle:
        for _, node in ElementTree.iterparse(io.BufferedReader(handle), events=("end",)):  # type: ignore[arg-type]
            if node.tag != f"{_S}row":
                continue
            if len(rows) >= MAX_ROWS:
                return rows, True
            row: list[str] = []
            for cell in node.iter(f"{_S}c"):
                index = _column(cell.get("r", "")) if cell.get("r") else len(row)
                if index < len(row) or index >= MAX_COLS:
                    continue  # a cell out of order, or past the columns shown
                row.extend([""] * (index - len(row)))
                row.append(_cell(cell, strings, dates))
            rows.append(row)
            node.clear()
    return rows, False


def _cell(cell: ElementTree.Element, strings: list[str], dates: set[int] = frozenset()) -> str:
    kind = cell.get("t", "")
    if kind == "inlineStr":
        return "".join(node.text or "" for node in cell.iter(f"{_S}t"))
    value = cell.find(f"{_S}v")
    text = value.text or "" if value is not None else ""
    if not text:  # a formula the saving app did not calculate: show the formula
        formula = cell.find(f"{_S}f")
        return f"={formula.text}" if formula is not None and formula.text else ""
    if kind == "s":
        try:
            return strings[int(text)]
        except (ValueError, IndexError):
            return ""
    if kind == "b":
        return "TRUE" if text == "1" else "FALSE"
    if not kind and cell.get("s", "").isdigit() and int(cell.get("s", "")) in dates:
        return _date(text)
    return text
