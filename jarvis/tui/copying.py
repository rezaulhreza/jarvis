"""What /copy takes from a chat, and the system clipboard programs."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

USAGE = "Use /copy, /copy all, /copy code, /copy <number> or /copy list."
_SPEAKERS = {"user": "You", "assistant": "Jarvis"}
_FENCE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")


class Entry(NamedTuple):
    role: str  # user | assistant
    text: str


class Selection(NamedTuple):
    text: str
    label: str  # what was copied, for the confirmation


class CopyError(Exception):
    """There is nothing to copy for this request. The message says why."""


def conversation(messages: list[dict[str, Any]]) -> list[Entry]:
    """What was said, from stored messages. An entry's number is its place in this list, from 1.

    Reasoning and tool calls are left out, as are the messages Jarvis wrote itself.
    Assistant messages that follow each other are one reply.
    """
    entries: list[Entry] = []
    for message in messages:
        if message.get("meta", {}).get("origin"):
            continue
        parts = []
        for block in message["content"]:
            if block["type"] == "text" and block["text"].strip():
                parts.append(block["text"].strip("\n"))
            elif block["type"] in ("image", "document"):
                parts.append(f"[{block.get('name') or block['type']}]")
        if parts:
            add(entries, message["role"], "\n\n".join(parts))
    return entries


def add(entries: list[Entry], role: str, text: str) -> None:
    if role == "assistant" and entries and entries[-1].role == "assistant":
        entries[-1] = Entry(role, f"{entries[-1].text}\n\n{text}")
    else:
        entries.append(Entry(role, text))


def last_code_block(markdown: str) -> str | None:
    """The text inside the last fenced code block. A block that is not closed yet runs to the end."""
    found: str | None = None
    fence = ""
    indent = 0
    body: list[str] = []
    for line in markdown.splitlines():
        match = _FENCE.match(line)
        if not fence:
            if match and not (match[2][0] == "`" and "`" in match[3]):
                fence, indent, body = match[2], len(match[1]), []
        elif match and match[2].startswith(fence) and not match[3].strip():
            found, fence = "\n".join(body), ""
        else:
            # Take off the fence's own indent, as in a block inside a list.
            body.append(line[min(indent, len(line) - len(line.lstrip(" \t"))):])
    return "\n".join(body) if fence else found


def select(entries: list[Entry], argument: str) -> Selection:
    """The text that ``/copy <argument>`` takes."""
    wanted = argument.strip().lower()
    if not wanted:
        reply = next((entry.text for entry in reversed(entries) if entry.role == "assistant"), None)
        if reply is None:
            raise CopyError("There is no reply to copy yet.")
        return Selection(reply, "the last reply")
    if wanted == "all":
        if not entries:
            raise CopyError("There is nothing to copy yet.")
        text = "\n\n".join(f"## {_SPEAKERS[entry.role]}\n\n{entry.text}" for entry in entries)
        return Selection(f"{text}\n", "the conversation as Markdown")
    if wanted == "code":
        for entry in reversed(entries):
            code = last_code_block(entry.text)
            if code is not None:
                return Selection(code, "the last code block")
        raise CopyError("There is no code block in this chat.")
    if wanted.isdecimal():
        number = int(wanted)
        if not 1 <= number <= len(entries):
            raise CopyError(f"There is no message {number}. Pick 1 to {len(entries)}; /copy list shows them."
                            if entries else "There is nothing to copy yet.")
        return Selection(entries[number - 1].text, f"message {number}")
    raise CopyError(USAGE)


def listing(entries: list[Entry], width: int = 60) -> list[tuple[int, str, str]]:
    """``(number, speaker, start of the text)`` for each message that /copy <number> can take."""
    rows = []
    for number, entry in enumerate(entries, 1):
        line = " ".join(entry.text.split())
        rows.append((number, _SPEAKERS[entry.role], line if len(line) <= width else line[:width - 1] + "…"))
    return rows


def clipboard_command(platform: str = sys.platform, environ: Mapping[str, str] = os.environ,
                      which: Callable[[str], str | None] = shutil.which) -> list[str] | None:
    """The program on this machine that writes its input to the clipboard, if there is one."""
    if platform == "darwin":
        candidates = [["pbcopy"]]
    elif platform == "win32":
        candidates = [["clip"]]
    else:
        candidates = []
        if environ.get("WAYLAND_DISPLAY"):
            candidates.append(["wl-copy"])
        if environ.get("DISPLAY"):
            candidates.append(["xclip", "-selection", "clipboard"])
    return next((command for command in candidates if which(command[0])), None)


def system_copy(text: str, command: list[str] | None = None) -> bool:
    """Put text on the clipboard with a system program. False when there is none, or it failed."""
    command = command or clipboard_command()
    if command is None:
        return False
    data = text.encode("utf-16" if command[0] == "clip" else "utf-8")
    try:
        # xclip and wl-copy stay running to serve the clipboard, so they must not hold a pipe open.
        done = subprocess.run(command, input=data, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0
