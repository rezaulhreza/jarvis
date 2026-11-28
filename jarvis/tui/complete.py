"""Which commands fit what is typed in the message box."""

from __future__ import annotations

from collections.abc import Iterable


def match_commands(text: str, commands: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """The ``(name, description)`` rows that fit ``text``, while it is still a command name.

    The rows keep the order they come in, except that a name typed in full is first.
    A name that appears twice is listed once.
    """
    if not text.startswith("/") or any(character.isspace() for character in text):
        return []
    typed = text.lower()
    found: dict[str, str] = {}
    for name, about in commands:
        if name.lower().startswith(typed):
            found.setdefault(name, about)
    return sorted(found.items(), key=lambda row: row[0].lower() != typed)
