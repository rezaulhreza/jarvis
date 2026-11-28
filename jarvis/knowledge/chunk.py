"""Split a document into chunks that follow its structure.

Markdown, DOCX and HTML split on headings and keep the heading path. Code
splits on blank lines. Other text splits on paragraphs, then sentences. A
fenced code block stays in one chunk when it fits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .extract import ExtractedDoc

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_STRUCTURED = {"markdown", "docx", "html"}


@dataclass
class Chunk:
    text: str
    heading: str  # heading path such as "Install > macOS"; empty when there is none
    index: int


def chunk_document(doc: ExtractedDoc, target_chars: int = 1200, overlap: int = 150) -> list[Chunk]:
    """Split a document into chunks of about `target_chars` characters."""
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    overlap = max(0, min(overlap, target_chars // 2))
    is_code = doc.kind == "code"
    sections = _sections(doc.text) if doc.kind in _STRUCTURED else [("", doc.text)]
    chunks: list[Chunk] = []
    for heading, body in sections:
        for text in _pack(_blocks(body, is_code), target_chars, overlap, is_code):
            chunks.append(Chunk(text=text, heading=heading, index=len(chunks)))
    return chunks


def _sections(text: str) -> list[tuple[str, str]]:
    """(heading path, body) pairs. A `#` line inside a code fence is not a heading."""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        sections.append((" > ".join(title for _, title in stack), "\n".join(body)))
        body.clear()

    for line in text.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if not match:
            body.append(line)
            continue
        flush()
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, match.group(2)))
    flush()
    return sections


def _blocks(body: str, is_code: bool) -> list[str]:
    """Paragraph-sized units. A fenced code block is one unit, blank lines included."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in body.split("\n"):
        if not is_code and _FENCE.match(line):
            in_fence = not in_fence
        if line.strip() or in_fence:
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def _pack(blocks: list[str], target: int, overlap: int, is_code: bool) -> list[str]:
    """Join blocks into chunks. Each new chunk starts with the end of the one before it."""
    chunks: list[str] = []
    current = ""
    for block in blocks:
        for piece in [block] if len(block) <= target else _split_block(block, target, is_code):
            if current and len(current) + 2 + len(piece) > target:
                chunks.append(current)
                tail = _tail(current, overlap, is_code)
                current = f"{tail}\n\n{piece}" if tail else piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def _tail(text: str, overlap: int, is_code: bool) -> str:
    """The end of a chunk to repeat in the next one. Never part of a code fence."""
    if not overlap or "```" in text or "~~~" in text:
        return ""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    # Start on a whole line for code and on a whole word for prose.
    boundary = tail.find("\n") if is_code else next((i for i, ch in enumerate(tail) if ch.isspace()), -1)
    if boundary == -1:
        return ""
    return tail[boundary + 1 :].strip("\n" if is_code else None)


def _split_block(block: str, target: int, is_code: bool) -> list[str]:
    """Split one block that is larger than a chunk."""
    lines = block.split("\n")
    if not is_code and _FENCE.match(lines[0]):
        closed = len(lines) > 1 and _FENCE.match(lines[-1])
        opening, inner = lines[0], lines[1:-1] if closed else lines[1:]
        closing = lines[-1] if closed else opening.strip()[:3]
        room = max(1, target - len(opening) - len(closing) - 2)
        return [f"{opening}\n{part}\n{closing}" for part in _group(inner, room, "\n")]
    if is_code:
        return _group(lines, target, "\n")
    return _group(_SENTENCE_END.split(block), target, " ")


def _group(parts: list[str], target: int, sep: str) -> list[str]:
    """Join parts up to the target size. A part over the target is cut by characters."""
    groups: list[str] = []
    current = ""
    for part in parts:
        while len(part) > target:
            if current:
                groups.append(current)
                current = ""
            groups.append(part[:target])
            part = part[target:]
        if current and len(current) + len(sep) + len(part) > target:
            groups.append(current)
            current = part
        else:
            current = f"{current}{sep}{part}" if current else part
    if current:
        groups.append(current)
    return groups
