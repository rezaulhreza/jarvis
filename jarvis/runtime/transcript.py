"""What speech-to-text heard, cleaned up the way the user wants it written.

The ``voice`` section of the settings holds ``replace`` (heard phrase to written form),
``vocabulary`` (words and names the speech engine should know) and ``remove_fillers``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

# English hesitation sounds. A hyphen or apostrophe next to one makes another word ("uh-huh").
_FILLER = re.compile(r"(?<![\w'’-])(?:um+|uhm+|uh+|erm+|er)(?![\w'’-])", re.IGNORECASE)

_DOUBLED = re.compile(r"(?<![\w'’-])([^\W\d_]+(?:['’][^\W\d_]+)*)(?:[ \t]+\1(?![\w'’-]))+", re.IGNORECASE)
# Words that people say twice on purpose: grammar ("had had") and spoken numbers.
_MAY_REPEAT = {"had", "that", "oh", "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}

_MARKER = re.compile("\ue000(\\d+)\ue001")
_STARTS_WITH_MARK = re.compile(r"[,.;:!?](?=\s|$)")  # punctuation, not the dot of ".NET"


def settings_of(voice: Mapping[str, Any]) -> dict[str, Any]:
    """The three settings in one shape, whatever the file holds. Bad entries are left out."""
    replace: dict[str, str] = {}
    stored = voice.get("replace")
    if isinstance(stored, Mapping):
        for heard, written in stored.items():
            phrase = " ".join(str(heard).split())
            if phrase and isinstance(written, (str, int, float)):
                replace[phrase] = str(written)
    words = voice.get("vocabulary")
    cleaned = (str(word).strip() for word in words if isinstance(word, (str, int, float))) \
        if isinstance(words, list) else ()
    return {"replace": replace, "vocabulary": list(dict.fromkeys(word for word in cleaned if word)),
            "remove_fillers": voice.get("remove_fillers") is not False}


def vocabulary(voice: Mapping[str, Any]) -> list[str]:
    return settings_of(voice)["vocabulary"]


def clean(text: str, voice: Mapping[str, Any]) -> str:
    """``text`` without fillers and doubled words, with the user's replacements."""
    settings = settings_of(voice)
    text = text.replace("\ue000", "")  # the marker below must be ours
    if settings["remove_fillers"]:
        text = _without_fillers(text)
    # Replacements go in before doubled words come out, so "see plus plus" can still match. Their written
    # forms stay behind markers meanwhile, so nothing changes what the user asked for.
    text, written = _mark_replacements(text, settings["replace"])
    if settings["remove_fillers"]:
        text = _DOUBLED.sub(_once, text)
    return _MARKER.sub(lambda match: written[int(match[1])], text).strip()


def _without_fillers(text: str) -> str:
    """Take out each filler and the punctuation that only belonged to it."""
    position = 0
    while match := _FILLER.search(text, position):
        if len(match[0]) > 1 and match[0].isupper():  # "ER" and "UM" are abbreviations
            position = match.end()
            continue
        left = text[:match.start()].rstrip(" \t")
        right = re.sub(r"^(?:\.{2,}|…|,)", "", text[match.end():].lstrip(" \t")).lstrip(" \t")
        starts_sentence = not left or left[-1] in ".!?\n"
        mark = _STARTS_WITH_MARK.match(right)
        if mark and starts_sentence:  # the filler was a sentence of its own
            right = right[1:].lstrip(" \t")
        elif mark or not right:
            left = left.rstrip(",;:")
        first = right.split(" ", 1)[0]
        if starts_sentence and match[0][0].isupper() and first.islower():  # "iPhone" keeps its shape
            right = right[0].upper() + right[1:]
        glued = not left or not right or left[-1] == "\n" or right[0] == "\n" or _STARTS_WITH_MARK.match(right)
        position = len(left)
        text = left + ("" if glued else " ") + right
    return text


def _once(match: re.Match[str]) -> str:
    return match[0] if match[1].lower() in _MAY_REPEAT else match[1]


def _mark_replacements(text: str, replace: dict[str, str]) -> tuple[str, list[str]]:
    """Put a numbered marker where a phrase was heard. Returns the text and what each number stands for.

    Whole words only, any case, longest phrase first. One pass, so a result is never replaced again.
    """
    written: list[str] = []
    if not replace:
        return text, written
    phrases = sorted(replace, key=len, reverse=True)
    choices = "|".join("(" + r"\s+".join(map(re.escape, phrase.split())) + ")" for phrase in phrases)
    # A possessive still matches ("jon's"); a contraction or a hyphenated word does not ("can't", "e-mail").
    pattern = rf"(?<![\w'’-])(?:{choices})(?![\w-]|['’](?!s\b)\w)"

    def mark(match: re.Match[str]) -> str:
        written.append(replace[phrases[(match.lastindex or 1) - 1]])
        return f"\ue000{len(written) - 1}\ue001"

    marked = re.sub(pattern, mark, text, flags=re.IGNORECASE)
    if "" in written:  # an empty written form leaves a gap
        marked = re.sub(r"[ \t]*\ue000(\d+)\ue001(?=[ \t]|$)",
                        lambda match: match[0] if written[int(match[1])] else "", marked)
    return marked, written


__all__ = ["clean", "settings_of", "vocabulary"]
