"""The tools that read and change files: read_file, write_file, edit_file and list_dir.

The searching tools, glob and grep, are in search_tools.py.

A model works on files it cannot see. These tools are built so that it works
on what is really on disk, and so that each change touches only the text the
model meant to change:

- It must read a file before it changes it, and read it again when it changed
  on disk since (``check_fresh``).
- An edit replaces exact text that occurs once (``replace``). When the text is
  not there, the error shows the nearest text that is (``explain_no_match``).
- A file is written back with its own encoding and line endings (``Text``).
- Every error says what to do next, so the model can correct itself in one step.
"""

from __future__ import annotations

import asyncio
import base64
import difflib
import hashlib
import io
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .tools import Tool, ToolContext, ToolResult, clip, inside_cwd, resolve, schema

MAX_READ_LINES = 2000
MAX_LINE = 2000  # characters of one line; a minified file can be one enormous line
# The agent cuts every tool result in the middle when it is too long. read_file stops
# earlier, at a whole line, and says where to go on, which a cut in the middle cannot.
READ_BUDGET = 36_000
MAX_WHOLE_READ = 10 * 1024 * 1024  # a larger file is read in parts only
MAX_IMAGE = 3_750_000  # bytes; providers refuse larger pictures
EXCERPT = 3  # lines shown before and after an edit
IMAGES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}
DOCUMENTS = (".pdf", ".docx")
_BOMS = ((b"\xef\xbb\xbf", "utf-8"), (b"\xff\xfe", "utf-16-le"), (b"\xfe\xff", "utf-16-be"))


# --- small helpers -------------------------------------------------------------

def shown(path: Path, context: ToolContext) -> str:
    """A path as the model sees it: relative inside the working folder (shorter), absolute outside it."""
    try:
        return path.relative_to(Path(context.cwd or os.getcwd()).resolve()).as_posix() or "."
    except ValueError:
        return str(path)


def size_text(count: float) -> str:
    for unit in ("bytes", "KB", "MB"):
        if count < 1024:
            return f"{count:.0f} {unit}" if unit == "bytes" else f"{count:.1f} {unit}"
        count /= 1024
    return f"{count:.1f} GB"


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def error(message: str) -> ToolResult:
    return ToolResult(message, True)


def split_lines(text: str) -> list[str]:
    """Lines as an editor numbers them: split at line breaks, with no empty line after the last break."""
    lines = text.split("\n") if text else []
    if lines and lines[-1] == "":
        lines.pop()
    return [line.removesuffix("\r") for line in lines]


def numbered(lines: list[str], first: int) -> str:
    """Lines with their numbers, as `cat -n` shows them. The tab tells the number apart from the text."""
    return "\n".join(f"{number:>6}\t{line}" for number, line in enumerate(lines, first))


def similar_names(path: Path) -> str:
    """A sentence that names files near a missing path, because a wrong guess is often one letter off."""
    folder = path.parent
    if not folder.is_dir():
        while not folder.is_dir() and folder != folder.parent:
            folder = folder.parent
        return f" The folder {path.parent} does not exist; the nearest folder that does is {folder}."
    try:
        names = {entry.name.lower(): entry.name for entry in folder.iterdir()}
    except OSError:
        return ""
    close = difflib.get_close_matches(path.name.lower(), list(names), n=3, cutoff=0.6)
    return f" Similar names in that folder: {', '.join(names[name] for name in close)}." if close else ""


def no_file(path: Path, context: ToolContext) -> ToolResult:
    return error(f"There is no file at {shown(path, context)}.{similar_names(path)}")


# --- text on disk --------------------------------------------------------------

@dataclass(slots=True)
class Text:
    """A file's text, with what is needed to write it back exactly as it was stored."""

    text: str
    encoding: str = "utf-8"
    bom: bytes = b""

    @property
    def crlf(self) -> bool:
        """True when every line ends with CRLF (Windows). A file with mixed endings is left as it is."""
        count = self.text.count("\r\n")
        return count > 0 and count == self.text.count("\n")

    def encode(self, text: str) -> bytes:
        return self.bom + text.encode(self.encoding)


def is_binary(data: bytes) -> bool:
    """A NUL byte near the start means a binary file. UTF-16 text has NUL bytes too, but starts with a mark."""
    return not data.startswith((b"\xff\xfe", b"\xfe\xff")) and b"\0" in data[:8192]


def decode(data: bytes) -> Text:
    """Decode a file without failing: UTF-8 first, then by its byte order mark, then Windows-1252, then Latin-1."""
    for bom, encoding in _BOMS:
        if data.startswith(bom):
            return Text(data[len(bom):].decode(encoding, "replace"), encoding, bom)
    for encoding in ("utf-8", "cp1252"):
        try:
            return Text(data.decode(encoding), encoding)
        except UnicodeDecodeError:
            continue
    return Text(data.decode("latin-1"), "latin-1")  # every byte is a Latin-1 character


# --- read before change --------------------------------------------------------
#
# A model that changes a file from memory, or from a read made before someone else
# changed it, writes over work it never saw: the user's own edit, a formatter's, a
# command's. So every read is recorded, and a change needs a record that still
# matches the file. The agent keeps one record per chat in ToolContext.reads. With
# no record (a script, a provider that calls a tool directly) the rule is off.

def remember(context: ToolContext, path: Path, data: bytes) -> None:
    """Record that the model has seen this file as it is now. A file Jarvis wrote counts as seen."""
    if context.reads is None:
        return
    try:
        stat = path.stat()
    except OSError:
        return
    context.reads[str(path)] = (stat.st_mtime_ns, stat.st_size, hashlib.sha256(data).hexdigest())


def check_fresh(context: ToolContext, path: Path, verb: str) -> str | None:
    """Why the model may not change this file yet, or None when it may."""
    if context.reads is None:
        return None
    name, seen = shown(path, context), context.reads.get(str(path))
    if seen is None:
        return f"{name} has not been read in this chat. Read it with read_file first, then {verb} it."
    try:
        stat = path.stat()
        if (stat.st_mtime_ns, stat.st_size) == seen[:2]:
            return None
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        return f"Cannot check {name}: {exc.strerror or exc}"
    if digest == seen[2]:  # the date changed but the content did not, for example after `touch`
        context.reads[str(path)] = (stat.st_mtime_ns, stat.st_size, digest)
        return None
    return (f"{name} has changed on disk since you read it (the user, a command or a formatter changed it). "
            f"Read it again with read_file, then {verb} it, so the change is based on what the file holds now.")


# --- read_file -----------------------------------------------------------------

def page(lines: list[str], first: int, limit: int) -> tuple[str, int]:
    """Numbered lines from line ``first``, within the line limit and READ_BUDGET. Returns the text and the last line."""
    rows: list[str] = []
    used, last = 0, first - 1
    for number, line in enumerate(lines[:limit], first):
        if len(line) > MAX_LINE:
            line = f"{line[:MAX_LINE]} [... {len(line) - MAX_LINE} more characters on this line]"
        row = f"{number:>6}\t{line}"
        if rows and used + len(row) > READ_BUDGET:
            break
        rows.append(row)
        used, last = used + len(row) + 1, number
    return "\n".join(rows), last


def read_image(path: Path, data: bytes, context: ToolContext) -> ToolResult:
    """An image goes to the model as a picture. A large one is scaled down when Pillow is installed."""
    media_type, picture = IMAGES[path.suffix.lower()], data
    if len(data) > MAX_IMAGE:
        try:
            from PIL import Image
            image = Image.open(io.BytesIO(data))
            image.thumbnail((1568, 1568))
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, "JPEG", quality=85)
            media_type, picture = "image/jpeg", buffer.getvalue()
        except Exception:  # Pillow is missing, or it cannot open this file
            return error(f"{shown(path, context)} is an image of {size_text(len(data))}, too large to send to the "
                         "model. Install Pillow (pip install pillow) so Jarvis can scale it down.")
    remember(context, path, data)
    return ToolResult(f"Image {shown(path, context)} ({size_text(len(data))}).", meta={"path": str(path)},
                      images=[{"media_type": media_type, "data": base64.b64encode(picture).decode()}])


def document_text(path: Path) -> str | ToolResult:
    """The text of a PDF or DOCX file, through the same extractor the knowledge base uses."""
    from ..knowledge.extract import KnowledgeError, extract_text
    try:
        return extract_text(path).text
    except KnowledgeError as exc:
        return error(str(exc))


def read_lines_of_large_file(path: Path, first: int, limit: int) -> list[str]:
    """Some lines of a very large file, without loading all of it."""
    lines: list[str] = []
    with path.open("rb") as handle:
        for number, raw in enumerate(handle, 1):
            if number >= first:
                lines.append(raw.decode("utf-8", "replace").rstrip("\r\n"))
            if len(lines) >= limit:
                break
    return lines


async def read_large_file(path: Path, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    name, size = shown(path, context), path.stat().st_size
    if not arguments.get("offset") and not arguments.get("limit"):
        return error(f"{name} is {size_text(size)}, too large to read whole. Find the lines you need with grep, "
                     "then read them with offset and limit.")
    first, limit = line_range(arguments)
    lines = await asyncio.to_thread(read_lines_of_large_file, path, first, limit)
    if not lines:
        return error(f"Line {first} is past the end of {name}.")
    body, last = page(lines, first, limit)
    return ToolResult(f"{body}\n\n[Lines {first}-{last} of a {size_text(size)} file. Read on with offset={last + 1}.]",
                      meta={"path": str(path)})


def line_range(arguments: dict[str, Any]) -> tuple[int, int]:
    first = max(int(arguments.get("offset") or 1), 1)
    return first, min(max(int(arguments.get("limit") or MAX_READ_LINES), 1), MAX_READ_LINES)


async def read_file(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    path = resolve(arguments["path"], context)
    name = shown(path, context)
    if path.is_dir():
        return error(f"{name} is a folder, not a file. Use list_dir or glob to see what it holds.")
    if not path.exists():
        return no_file(path, context)
    try:
        if path.stat().st_size > MAX_WHOLE_READ:
            return await read_large_file(path, arguments, context)
        data = path.read_bytes()
    except OSError as exc:
        return error(f"Cannot read {name}: {exc.strerror or exc}")

    suffix, notes = path.suffix.lower(), []
    if suffix in IMAGES:
        return read_image(path, data, context)
    if suffix in DOCUMENTS:
        text = await asyncio.to_thread(document_text, path)
        if isinstance(text, ToolResult):
            return text
        notes.append(f"[Text taken from the {suffix[1:].upper()} file. The file itself cannot be edited.]")
    elif is_binary(data):
        return error(f"{name} is a binary file ({size_text(len(data))}), so it cannot be shown as text.")
    else:
        decoded = decode(data)
        text = decoded.text
        if decoded.encoding != "utf-8":
            notes.append(f"[The file is {decoded.encoding}, not plain UTF-8. Edits keep its encoding.]")
    remember(context, path, data)

    lines = split_lines(text)
    if not lines:
        return ToolResult(f"{name} is empty.", meta={"path": str(path), "lines": 0})
    first, limit = line_range(arguments)
    if first > len(lines):
        return error(f"{name} has {len(lines)} lines, so offset {first} is past the end.")
    body, last = page(lines[first - 1:], first, limit)
    if last < len(lines):
        notes.insert(0, f"[Lines {first}-{last} of {len(lines)}. Read on with offset={last + 1}.]")
    return ToolResult("\n\n".join([body, *notes]), meta={"path": str(path), "lines": len(lines)})


# --- changing a file -----------------------------------------------------------

def diff(before: str, after: str, name: str) -> str:
    """A unified diff for the user's screen. The model gets the short excerpt instead."""
    lines = difflib.unified_diff(before.splitlines(), after.splitlines(), f"a/{name}", f"b/{name}", lineterm="", n=3)
    return clip("\n".join(lines), 12_000)


def load_for_change(path: Path, context: ToolContext, verb: str) -> Text | ToolResult:
    """The file's text, when the model may change it now. Otherwise the error that says why not.

    A binary file may be overwritten whole, but not edited as text."""
    if problem := check_fresh(context, path, verb):
        return error(problem)
    try:
        data = path.read_bytes()
    except OSError as exc:
        return error(f"Cannot read {shown(path, context)}: {exc.strerror or exc}")
    if is_binary(data):
        return Text("") if verb == "overwrite" else error(f"{shown(path, context)} is a binary file, so edit_file "
                                                          "cannot change it.")
    return decode(data)


def save(path: Path, stored: Text, text: str, context: ToolContext) -> ToolResult | None:
    """Write text with the file's own encoding. Returns an error, or None when it is written."""
    name = shown(path, context)
    try:
        data = stored.encode(text)
    except UnicodeEncodeError as exc:
        return error(f"Cannot write {name}: the text has {text[exc.start:exc.end]!r}, which {stored.encoding} cannot "
                     "hold. Use other characters, or write the whole file again as UTF-8.")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    except OSError as exc:
        return error(f"Cannot write {name}: {exc.strerror or exc}")
    remember(context, path, data)
    return None


async def write_file(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    path = resolve(arguments["path"], context)
    name, content = shown(path, context), arguments["content"]
    if path.is_dir():
        return error(f"{name} is a folder. Give the path of a file inside it.")
    existed = path.exists()
    stored = load_for_change(path, context, "overwrite") if existed else Text("")
    if isinstance(stored, ToolResult):
        return stored
    if stored.crlf and "\r\n" not in content:
        content = content.replace("\n", "\r\n")  # a model writes \n; the file keeps its own line endings
    if existed and content == stored.text:
        return ToolResult(f"{name} already holds exactly this content. Nothing changed.", meta={"path": str(path)})
    if problem := save(path, stored, content, context):
        return problem
    lines = plural(len(split_lines(content)), "line")
    message = f"Replaced the content of {name} ({lines})." if existed else f"Created {name} ({lines})."
    return ToolResult(message, meta={"path": str(path), "diff": diff(stored.text, content, path.name)})


# --- edit_file -----------------------------------------------------------------
#
# The model names the exact text to replace. Jarvis never guesses at "nearly the
# same text": a guess can change the wrong place, and nobody notices. A refusal that
# shows the nearest real text costs the model one more step and changes nothing.

@dataclass(slots=True)
class Replaced:
    text: str  # the whole file after the change
    count: int  # how many places changed
    at: int  # where the first change starts, as an index into the text


def line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def find_all(text: str, old: str) -> list[int]:
    found, start = [], 0
    while (index := text.find(old, start)) != -1:
        found.append(index)
        start = index + len(old)
    return found


def replace(text: str, old: str, new: str, every: bool, name: str) -> Replaced | str:
    """Replace old with new in text. Returns the result, or the reason it cannot be done."""
    if old == "":
        if text.strip():
            return (f"old_string is empty, but {name} is not. Give the exact text to replace, or use write_file "
                    "to replace the whole file.")
        return Replaced(new, 1, 0)
    found = find_all(text, old)
    if not found:
        return explain_no_match(text, old, name)
    if len(found) > 1 and not every:
        # Two matches mean the model has not said which one it means. Changing the first could be the wrong one.
        lines = ", ".join(str(line_of(text, index)) for index in found[:10]) + (", ..." if len(found) > 10 else "")
        return (f"old_string matches {len(found)} places in {name} (lines {lines}). Add the lines around the one "
                "you mean so it matches once, or set replace_all to change every match.")
    after = text.replace(old, new) if every else text.replace(old, new, 1)
    if text.endswith("\n") and after and not after.endswith("\n"):
        after += "\n"  # old_string took the last line break with it; the file keeps one
    return Replaced(after, len(found) if every else 1, found[0])


def explain_no_match(text: str, old: str, name: str) -> str:
    """Why old_string is not in the file, with the nearest text the file has, for the model to copy."""
    head = f"old_string was not found in {name}."
    wanted = old.strip("\n").split("\n")
    if all(re.match(r" *\d+\t", line) for line in wanted if line.strip()):
        return f"{head} Its lines start with the line numbers that read_file shows. Leave out each number and the tab after it."
    lines = [line.removesuffix("\r") for line in text.split("\n")]
    if not any(line.strip() for line in wanted):
        return f"{head} Read the file again and copy the text exactly, with its spaces and line breaks."
    start = find_ignoring_spaces(lines, wanted)
    if start is not None:
        window = lines[start:start + len(wanted)]
        tabs = " The file indents with tabs." if any(line.startswith("\t") for line in window) else ""
        return (f"{head} Lines {start + 1}-{start + len(wanted)} match when spaces at the start and end of each line "
                f"are ignored.{tabs} The file has:\n{numbered(window, start + 1)}\n"
                "Copy that text exactly, with its indentation, into old_string.")
    closest = closest_line(lines, next(line for line in wanted if line.strip()))
    if closest is not None:
        return (f"{head} The closest line to its first line is line {closest + 1}:\n"
                f"{numbered([lines[closest]], closest + 1)}\nRead the file again around that line and copy the text exactly.")
    return f"{head} Read the file again and copy the text exactly, with its spaces and line breaks."


def find_ignoring_spaces(lines: list[str], wanted: list[str]) -> int | None:
    """Where the wanted lines are, when spaces at the start and end of each line do not count. The usual near miss."""
    key = [line.strip() for line in wanted]
    for start in range(len(lines) - len(key) + 1):
        if [line.strip() for line in lines[start:start + len(key)]] == key:
            return start
    return None


def closest_line(lines: list[str], line: str) -> int | None:
    stripped = [each.strip() for each in lines]
    close = difflib.get_close_matches(line.strip(), stripped, n=1, cutoff=0.75)
    return stripped.index(close[0]) if close else None


def excerpt(text: str, at: int, inserted: str) -> str:
    """The changed lines with a few lines around them. The model sees the result without reading the file again,
    so it can catch a wrong edit at once."""
    lines = split_lines(text)
    if not lines:
        return "(The file is now empty.)"
    first = line_of(text, at) - 1
    last = first + inserted.removesuffix("\n").count("\n")
    start, end = max(first - EXCERPT, 0), min(last + EXCERPT + 1, len(lines), first + 40)
    return numbered(lines[start:end], start + 1)


async def edit_file(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    path = resolve(arguments["path"], context)
    name = shown(path, context)
    old, new = arguments["old_string"], arguments["new_string"]
    if old == new:
        return error("old_string and new_string are the same, so the edit would change nothing.")
    if path.is_dir():
        return error(f"{name} is a folder, not a file.")
    if not path.exists():
        if old == "":  # an empty old_string on a missing file creates it
            return await write_file({"path": arguments["path"], "content": new}, context)
        return no_file(path, context)
    if path.suffix.lower() in IMAGES or path.suffix.lower() in DOCUMENTS:
        return error(f"{name} is not a text file, so edit_file cannot change it.")
    stored = load_for_change(path, context, "edit")
    if isinstance(stored, ToolResult):
        return stored

    # A model writes "\n". In a Windows file, match and change the text with "\n" and put "\r\n" back after.
    text = stored.text.replace("\r\n", "\n") if stored.crlf else stored.text
    if stored.crlf:
        old, new = old.replace("\r\n", "\n"), new.replace("\r\n", "\n")
    result = replace(text, old, new, bool(arguments.get("replace_all")), name)
    if isinstance(result, str):
        return error(result)
    if problem := save(path, stored, result.text.replace("\n", "\r\n") if stored.crlf else result.text, context):
        return problem
    return ToolResult(f"Edited {name}: {plural(result.count, 'replacement')}. The file now reads:\n"
                      f"{excerpt(result.text, result.at, new)}",
                      meta={"path": str(path), "diff": diff(text, result.text, path.name), "replacements": result.count})


# --- list_dir ------------------------------------------------------------------

async def list_dir(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    path = resolve(arguments.get("path") or ".", context)
    name = shown(path, context)
    if path.is_file():
        return error(f"{name} is a file, not a folder. Use read_file to read it.")
    if not path.is_dir():
        return error(f"There is no folder at {name}.{similar_names(path)}")
    try:
        entries = sorted(path.iterdir(), key=lambda entry: (not entry.is_dir(), entry.name.lower()))
    except OSError as exc:
        return error(f"Cannot list {name}: {exc.strerror or exc}")
    lines = [f"{entry.name}/" if entry.is_dir() else entry.name for entry in entries[:500]]
    if len(entries) > 500:
        lines.append(f"[... and {len(entries) - 500} more. Use glob to find what you need.]")
    return ToolResult("\n".join(lines) or f"{name} is an empty folder.")


# --- the tools -----------------------------------------------------------------
#
# A description is read by the model on every request, so each one says what the
# tool does and the one rule that prevents the usual mistake, and nothing else.

def change_risk(arguments: dict[str, Any], context: ToolContext) -> str:
    """A change inside the working folder runs in auto mode. Outside it, the user says yes first."""
    return "edit" if inside_cwd(str(arguments.get("path", "")), context) else "exec"


def file_tools() -> list[Tool]:
    string = {"type": "string"}
    return [
        Tool("read_file", "Read a file as numbered lines (number, tab, text). Images come back as pictures, PDF and "
             "DOCX as text. Read a file before you change it. For a long file, read part of it with offset and limit.",
             schema({"path": {**string, "description": "Absolute, or relative to the working folder"},
                     "offset": {"type": "integer", "description": "First line, from 1"},
                     "limit": {"type": "integer", "description": f"Lines, at most {MAX_READ_LINES}"}}, ["path"]),
             "safe", read_file),
        Tool("write_file", "Create a file, or replace all of a file you have read. To change part of a file, use edit_file.",
             schema({"path": string, "content": string}, ["path", "content"]), "edit", write_file, risk_for=change_risk),
        Tool("edit_file", "Replace exact text in a file you have read. old_string must match once, with the file's "
             "spaces and without read_file's line numbers. Add nearby lines to make it unique, or set replace_all.",
             schema({"path": string, "old_string": string, "new_string": string, "replace_all": {"type": "boolean"}},
                    ["path", "old_string", "new_string"]),
             "edit", edit_file, risk_for=change_risk),
        Tool("list_dir", "List a folder. Folder names end with /.", schema({"path": string}), "safe", list_dir),
    ]
