"""Model ids as names a person reads: ``claude-sonnet-5-5`` is "Sonnet 5.5".

The name comes from the id alone, so a new model needs no change here.
"""

from __future__ import annotations

import re

_FAMILIES = ("fable", "opus", "sonnet", "haiku", "mythos")  # Claude ids put the family before or after the version
_UPPER = {"gpt": "GPT", "glm": "GLM", "oss": "OSS", "vl": "VL", "ai": "AI"}
_MAKER = re.compile(rf"^Claude (?=(?:{'|'.join(_FAMILIES)})\b)", re.IGNORECASE)  # "Sonnet 5.5" says enough
_DATE = re.compile(r"[-_@](\d{8}|\d{4}-\d{2}-\d{2})(?=$|[-_:\[])")
_SIZE = re.compile(r"(\d+(\.\d+)?[bkm]|v\d+(\.\d+)*)")  # 8b, 1.5b, 128k, v4.1
_CONTEXT = re.compile(r"\[(\w+)\]$")  # Claude Code writes the long-context form as opus[1m]


def display_name(model_id: str) -> str:
    text = str(model_id or "").strip().rstrip("/")
    text = text.rsplit("/", 1)[-1]  # a router's upstream, a Hugging Face owner or a folder
    text = re.sub(r"\.gguf$", "", text, flags=re.IGNORECASE)
    context = _CONTEXT.search(text)
    text = _CONTEXT.sub("", text)
    text = _DATE.sub("", text)
    text = re.sub(r":latest$", "", text)
    tokens = [token for token in re.split(r"[-_:\s]+", text) if token]
    if not tokens:
        return ""
    words = _claude(tokens) or [_word(token) for token in tokens]
    if len(words) > 1 and words[0] == "GPT" and (words[1][0].isdigit() or words[1] == "OSS"):
        words[:2] = [f"GPT-{words[1]}"]
    name = " ".join(words)
    return f"{name} ({context.group(1).upper()})" if context else name


def model_name(model_id: str, reported: str = "") -> str:
    """The provider's own name for a model, when it says more than the id. Else the name made from the id."""
    reported = str(reported or "").strip()
    if "/" in model_id and "/" in reported:  # "upstream/Name": the id shows the upstream already
        reported = reported.split("/", 1)[1].strip()
    reported = _MAKER.sub("", reported)
    if not reported or _plain(reported) in (_plain(model_id), _plain(model_id.rsplit("/", 1)[-1])):
        return display_name(model_id)
    return reported


def _plain(text: str) -> str:
    return re.sub(r"[-_:\s]+", "", text).lower()


def _claude(tokens: list[str]) -> list[str] | None:
    """``claude-sonnet-5-5`` and ``claude-3-5-sonnet``: the family, the version, then anything else."""
    if tokens[0].lower() == "claude":
        tokens = tokens[1:]
    family = next((token for token in tokens if token.lower() in _FAMILIES), None)
    if family is None:
        return None
    rest = [token for token in tokens if token != family]
    numbers = [token for token in rest if re.fullmatch(r"\d{1,2}(\.\d+)?", token)]
    others = [_word(token) for token in rest if token not in numbers]
    return [_word(family)] + ([".".join(numbers)] if numbers else []) + others


def _word(token: str) -> str:
    lowered = token.lower()
    if lowered in _UPPER:
        return _UPPER[lowered]
    if _SIZE.fullmatch(lowered):
        return token.upper()
    if re.fullmatch(r"o\d.*", lowered):  # OpenAI writes o3 in small letters
        return token
    return token[0].upper() + token[1:] if token.islower() else token
