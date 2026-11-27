"""Shared pieces for turning stored messages into a provider's wire format."""

from __future__ import annotations

import json
import re
from typing import Any

from .types import Block, Message

_NOTE_LIMIT = 2000


def split_steps(blocks: list[Block]) -> list[tuple[list[Block], list[Block]]]:
    """Split one assistant turn into (assistant blocks, client tool results) steps.

    APIs want an assistant message, then the results of its tool calls, then the
    next assistant message. A stopped turn can leave a call with no result; the
    APIs reject that, so a result is filled in here.
    """
    steps: list[tuple[list[Block], list[Block]]] = []
    assistant: list[Block] = []
    results: list[Block] = []

    def flush() -> None:
        nonlocal assistant, results
        if not assistant and not results:
            return
        answered = {r["tool_use_id"] for r in results}
        for item in assistant:
            if item["type"] == "tool_use" and item.get("origin", "client") == "client" and item["id"] not in answered:
                results.append({"type": "tool_result", "tool_use_id": item["id"], "origin": "client",
                                "output": "The tool call did not finish.", "is_error": True})
        steps.append((assistant, results))
        assistant, results = [], []

    for item in blocks:
        if item["type"] == "tool_result" and item.get("origin", "client") == "client":
            results.append(item)
            continue
        if results:
            flush()
        assistant.append(item)
    flush()
    return steps


def foreign_note(item: Block) -> str:
    """A tool call another provider ran, as plain text, so the next model has the facts."""
    if item["type"] == "tool_use":
        return f"[Ran {item['name']} with {_short(json.dumps(item.get('input', {}), ensure_ascii=False))}]"
    if item["type"] == "tool_result":
        label = "Error" if item.get("is_error") else "Result"
        return f"[{label}: {_short(str(item.get('output', '')))}]"
    return ""


def user_text(message: Message) -> str:
    """The text of a user message, with attached documents inlined."""
    parts: list[str] = []
    for item in message.get("content", []):
        if item["type"] == "text":
            parts.append(item["text"])
        elif item["type"] == "document":
            parts.append(f'<document name="{item.get("name", "file")}">\n{item["text"]}\n</document>')
    return "\n\n".join(p for p in parts if p)


def images(message: Message) -> list[Block]:
    return [item for item in message.get("content", []) if item["type"] == "image"]


KEEP_TOOL_IMAGES = 3  # tool results whose pictures are still sent; older ones become a line of text
IMAGE_LEFT_OUT = "[screenshot left out]"
IMAGE_CAPTION = "The screenshots that the tool results above returned, in the same order."


def limit_tool_images(messages: list[Message], keep: int = KEEP_TOOL_IMAGES) -> list[Message]:
    """Keep the pictures of the last ``keep`` tool results that have any. Older ones are cut.

    A screenshot costs as much as a long page of text, and only the latest ones matter.
    The messages are copied where they change, so the stored record stays complete.
    """
    found = [(m, b) for m, message in enumerate(messages) if message.get("role") == "assistant"
             for b, item in enumerate(message.get("content", []))
             if item.get("type") == "tool_result" and item.get("images")]
    old = found[:-keep] if keep > 0 else found
    if not old:
        return messages
    out = list(messages)
    for m, b in old:
        if out[m] is messages[m]:
            out[m] = {**messages[m], "content": list(messages[m]["content"])}
        item = out[m]["content"][b]
        text = str(item.get("output", ""))
        out[m]["content"][b] = {k: v for k, v in item.items() if k != "images"} | \
            {"output": f"{text}\n{IMAGE_LEFT_OUT}" if text else IMAGE_LEFT_OUT}
    return out


def transcript(messages: list[Message], limit: int = 40_000) -> str:
    """Earlier messages as plain text, for a provider session that has not seen them."""
    lines: list[str] = []
    for message in messages:
        if message["role"] == "user":
            lines.append(f"User: {user_text(message)}")
            continue
        text = "\n".join(
            item["text"] if item["type"] == "text" else foreign_note(item)
            for item in message.get("content", [])
            if item["type"] in ("text", "tool_use", "tool_result")
        )
        if text.strip():
            lines.append(f"Assistant: {text}")
    joined = "\n\n".join(lines)
    if len(joined) > limit:
        joined = "[Earlier part left out]\n\n" + joined[-limit:]
    return joined


def safe_tool_id(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", value)[:64] or "tool"


def parse_tool_arguments(raw: str) -> tuple[dict[str, Any], str | None]:
    """Parse streamed tool arguments. Returns (input, error)."""
    if not raw.strip():
        return {}, None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"The tool arguments were not valid JSON ({exc.msg})."
    if not isinstance(value, dict):
        return {}, "The tool arguments must be a JSON object."
    return value, None


def _short(text: str) -> str:
    return text if len(text) <= _NOTE_LIMIT else text[:_NOTE_LIMIT] + " …"


class ThinkSplitter:
    """Routes ``<think>…</think>`` inside streamed text to thinking.

    Many local models write their reasoning inline. A tag can be cut across two
    chunks, so a possible tag prefix at the end of a chunk is held back.
    """

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._inside = False
        self._held = ""

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        """Returns (kind, text) pieces where kind is "text" or "thinking"."""
        data = self._held + chunk
        self._held = ""
        out: list[tuple[str, str]] = []
        while data:
            tag = self.CLOSE if self._inside else self.OPEN
            index = data.find(tag)
            if index >= 0:
                if index:
                    out.append(("thinking" if self._inside else "text", data[:index]))
                data = data[index + len(tag):]
                self._inside = not self._inside
                continue
            keep = _partial_suffix(data, tag)
            emit = data[: len(data) - keep]
            if emit:
                out.append(("thinking" if self._inside else "text", emit))
            self._held = data[len(data) - keep:]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        held, self._held = self._held, ""
        return [("thinking" if self._inside else "text", held)] if held else []


def _partial_suffix(data: str, tag: str) -> int:
    """Length of the longest suffix of ``data`` that is a proper prefix of ``tag``."""
    for size in range(min(len(tag) - 1, len(data)), 0, -1):
        if data.endswith(tag[:size]):
            return size
    return 0
