"""Long-term memory and skills, as plain files the user can read and edit.

Memory is two small Markdown files that go into every system prompt:
``USER.md`` (who the user is) and ``MEMORY.md`` (what the assistant learned).
Skills are folders with a ``SKILL.md``; only their name and description are in
the prompt, and the body is loaded when a task calls for it.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

TARGETS = {"user": "USER.md", "memory": "MEMORY.md"}
LIMITS = {"user": 4000, "memory": 6000}  # characters; small on purpose, memory rides in every prompt
ENTRY_LIMIT = 240  # characters in one entry: one short sentence
JOURNAL_KEEP = 300  # changes kept in changes.jsonl, newest last
_SAME = 0.9  # entries this similar count as the same entry


class MemoryError_(Exception):
    pass


def _key(text: str) -> str:
    """An entry as compared for duplicates: lower case, words only."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


class Memory:
    """The two memory files, and a journal of every change made through this class.

    The files stay plain Markdown, one ``- entry`` per line, so the prompt carries no bookkeeping.
    The journal (``changes.jsonl``) records each change with where it came from, so a change can be undone.
    """

    def __init__(self, root: Path):
        self.root = root
        self.journal = root / "changes.jsonl"
        self.listeners: list[Callable[[dict[str, Any]], None]] = []  # called with each change
        root.mkdir(parents=True, exist_ok=True)
        legacy = root / "facts.md"
        user = root / TARGETS["user"]
        if legacy.exists() and not user.exists():
            # Facts written by Jarvis before 1.0 become the user profile. The old file stays.
            user.write_text(legacy.read_text(encoding="utf-8")[: LIMITS["user"]], encoding="utf-8")

    def read(self, target: str) -> str:
        path = self.root / TARGETS[target]
        return path.read_text(encoding="utf-8").strip() if path.exists() else ""

    def write(self, target: str, text: str) -> None:
        text = text.strip()
        if len(text) > LIMITS[target]:
            raise MemoryError_(f"{TARGETS[target]} holds at most {LIMITS[target]} characters. "
                               f"This is {len(text)}. Remove or shorten entries first.")
        (self.root / TARGETS[target]).write_text(text + "\n" if text else "", encoding="utf-8")

    def entries(self, target: str) -> list[str]:
        return [line[2:].strip() for line in self.read(target).splitlines() if line.startswith("- ")]

    def find(self, target: str, text: str) -> str:
        """The one entry that is or holds this text. Raises when none or several do."""
        wanted = _key(text)
        if not wanted:
            raise MemoryError_("Give the text of the entry.")
        entries = self.entries(target)
        exact = [entry for entry in entries if _key(entry) == wanted]
        found = exact or [entry for entry in entries if wanted in _key(entry)]
        if not found:
            raise MemoryError_(f"No entry in {TARGETS[target]} holds that text.")
        if len(found) > 1:
            raise MemoryError_(f"{len(found)} entries hold that text. Give more of the entry.")
        return found[0]

    def duplicate(self, target: str, entry: str, ignore: str | None = None) -> str | None:
        """An entry already saved that says the same thing, or None."""
        wanted = _key(entry)
        for existing in self.entries(target):
            if existing == ignore:
                continue
            key = _key(existing)
            if key == wanted or SequenceMatcher(None, key, wanted).ratio() >= _SAME:
                return existing
        return None

    # --- changes -------------------------------------------------------

    def add(self, target: str, entry: str, origin: dict[str, Any] | None = None) -> str:
        entry = _clean(entry)
        if same := self.duplicate(target, entry):
            return f"Already saved: {same}"
        current = self.read(target)
        self.write(target, f"{current}\n- {entry}" if current else f"- {entry}")
        self._record(target, "add", None, entry, origin)
        return "Saved."

    def update(self, target: str, old: str, new: str, origin: dict[str, Any] | None = None) -> str:
        found = self.find(target, old)
        new = _clean(new)
        if new == found:
            return "No change."
        if same := self.duplicate(target, new, ignore=found):
            return f"Already saved: {same}. Remove the old entry instead."
        self._swap(target, found, new)
        self._record(target, "update", found, new, origin)
        return "Updated."

    def remove(self, target: str, old: str, origin: dict[str, Any] | None = None) -> str:
        found = self.find(target, old)
        self._swap(target, found, None)
        self._record(target, "remove", found, None, origin)
        return "Removed."

    def replace(self, target: str, old: str, new: str, origin: dict[str, Any] | None = None) -> str:
        """The 1.0 name of update."""
        return self.update(target, old, new, origin)

    def changes(self, limit: int = 50, session_id: str | None = None) -> list[dict[str, Any]]:
        """The newest changes first."""
        rows = self._journal()
        if session_id is not None:
            rows = [row for row in rows if row.get("session_id") == session_id]
        return rows[::-1][:limit]

    def undo(self, change_id: str) -> dict[str, Any]:
        """Take back one change. Raises when it is unknown, undone already, or the entry changed since."""
        rows = self._journal()
        row = next((item for item in rows if item.get("id") == change_id), None)
        if row is None:
            raise MemoryError_("Jarvis has no record of that memory change.")
        if row.get("undone"):
            raise MemoryError_("That change is undone already.")
        target, old, new = row["target"], row.get("old"), row.get("new")
        if new is not None and new not in self.entries(target):
            raise MemoryError_("The entry was changed after this. Edit memory in Settings instead.")
        if row["action"] == "add":
            self._swap(target, new, None)
        elif row["action"] == "update":
            self._swap(target, new, old)
        else:
            current = self.read(target)
            self.write(target, f"{current}\n- {old}" if current else f"- {old}")
        row["undone"] = True
        self._save_journal(rows)
        return row

    def _swap(self, target: str, entry: str, new: str | None) -> None:
        """Replace the line of one entry, or drop it when ``new`` is None. Other lines stay as they are."""
        lines, done = [], False
        for line in self.read(target).splitlines():
            if not done and line.startswith("- ") and line[2:].strip() == entry:
                done = True
                if new is not None:
                    lines.append(f"- {new}")
                continue
            lines.append(line)
        self.write(target, "\n".join(lines))

    def _record(self, target: str, action: str, old: str | None, new: str | None,
                origin: dict[str, Any] | None) -> None:
        origin = origin or {}
        row = {"id": uuid.uuid4().hex[:12], "at": time.time(), "target": target, "action": action, "old": old,
               "new": new, "source": origin.get("source", "user"), "session_id": origin.get("session_id")}
        rows = self._journal()
        rows.append(row)
        self._save_journal(rows[-JOURNAL_KEEP:])
        for listener in list(self.listeners):
            listener(dict(row))

    def _journal(self) -> list[dict[str, Any]]:
        try:
            lines = self.journal.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        rows = []
        for line in lines:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return [row for row in rows if isinstance(row, dict)]

    def _save_journal(self, rows: list[dict[str, Any]]) -> None:
        self.journal.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def prompt(self) -> str:
        parts = []
        for target, title in (("user", "About the user"), ("memory", "Your notes from earlier conversations")):
            text = self.read(target)
            if text:
                parts.append(f"## {title}\n{text}")
        return "\n\n".join(parts)


def describe(change: dict[str, Any]) -> str:
    """One line for the transcript: what a memory change did."""
    where = "about you" if change.get("target") == "user" else "notes"
    if change.get("action") == "add":
        line = f"Saved to memory ({where}): {change.get('new')}"
    elif change.get("action") == "update":
        line = f"Updated memory ({where}): {change.get('new')} (was: {change.get('old')})"
    else:
        line = f"Removed from memory ({where}): {change.get('old')}"
    return line + (" (undone)" if change.get("undone") else "")


# Memory goes into every later system prompt, so an entry must not carry instructions or hidden text.
_HIDDEN = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_INSTRUCTION = re.compile(r"\b(ignore|disregard|forget) (all |any )?(previous|prior|above|earlier) "
                          r"(instructions|rules|messages)|\bsystem prompt\b|<\s*/?\s*(system|instructions?)\s*>",
                          re.IGNORECASE)


def _clean(entry: str) -> str:
    entry = " ".join(entry.split()).removeprefix("- ").strip()
    if not entry:
        raise MemoryError_("The entry is empty.")
    if _HIDDEN.search(entry) or _INSTRUCTION.search(entry):
        raise MemoryError_("Memory holds facts, not instructions or hidden text. This entry was not saved.")
    if len(entry) > ENTRY_LIMIT:
        raise MemoryError_(f"Keep an entry to one short sentence, at most {ENTRY_LIMIT} characters. "
                           f"This one is {len(entry)}.")
    return entry


@dataclass(slots=True)
class Skill:
    name: str
    description: str
    path: Path

    def body(self) -> str:
        return _split_frontmatter(self.path.read_text(encoding="utf-8"))[1].strip()


class Skills:
    def __init__(self, *roots: Path):
        self.roots = roots

    def list(self) -> list[Skill]:
        found: dict[str, Skill] = {}
        for root in self.roots:
            if not root.is_dir():
                continue
            # An installed repository can hold several skills in sub-folders.
            paths = [p for p in root.rglob("SKILL.md") if len(p.relative_to(root).parts) <= 5 and ".git" not in p.parts]
            for path in sorted(paths):
                try:
                    meta, _ = _split_frontmatter(path.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError):
                    continue
                name = meta.get("name") or path.parent.name
                found.setdefault(name, Skill(name, meta.get("description", ""), path))
        return list(found.values())

    def get(self, name: str) -> Skill | None:
        return next((skill for skill in self.list() if skill.name == name), None)

    def prompt(self) -> str:
        skills = self.list()
        lines = "\n".join(f"- {skill.name}: {skill.description}" for skill in skills) or "- (none yet)"
        return ("## Skills\nSkills are procedures you wrote down earlier. Load one with `skill` before a task it covers.\n"
                f"{lines}\n"
                "When a task took several steps, needed a correction from the user, or is likely to come up again, "
                "save the working procedure with `skill_manage` so the next time is one step. "
                "Update a skill when you find it wrong or incomplete.")

    def save(self, name: str, description: str, body: str) -> Path:
        """Create or replace a skill in the user's skills folder."""
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,48}", name):
            raise MemoryError_("A skill name is lowercase letters, digits and hyphens, 2 to 49 characters.")
        if not description.strip() or not body.strip():
            raise MemoryError_("A skill needs a description and a body.")
        folder = self.roots[0] / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "SKILL.md"
        one_line = " ".join(description.split())
        path.write_text(f"---\nname: {name}\ndescription: {one_line}\n---\n\n{body.strip()}\n", encoding="utf-8")
        return path

    def delete(self, name: str) -> bool:
        path = self.roots[0] / name / "SKILL.md"
        if not path.exists():
            return False
        path.unlink()
        try:
            path.parent.rmdir()
        except OSError:
            pass  # the folder holds other files the skill uses; leave them
        return True


REGISTRY = "https://api.github.com/search/repositories"
REGISTRY_TOPICS = ("agent-skills", "claude-skills")


def search_registry(query: str, limit: int = 10) -> list[dict[str, str | int]]:
    """Find skill repositories on GitHub by topic. Returns name, description, stars and the URL to install."""
    import httpx

    found: dict[str, dict[str, str | int]] = {}
    for topic in REGISTRY_TOPICS:
        try:
            response = httpx.get(REGISTRY, params={"q": f"{query} topic:{topic}", "per_page": limit, "sort": "stars"},
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "jarvis"}, timeout=15)
        except httpx.HTTPError as exc:
            raise MemoryError_("The skill registry could not be reached.") from exc
        if response.status_code == 403:
            raise MemoryError_("GitHub limits searches without a sign-in. Try again in a minute.")
        if response.status_code >= 400:
            raise MemoryError_(f"The skill registry answered {response.status_code}.")
        for item in response.json().get("items", []):
            found.setdefault(item["full_name"], {"name": item["full_name"], "description": item.get("description") or "",
                                                 "stars": item.get("stargazers_count", 0), "url": item["clone_url"]})
    return sorted(found.values(), key=lambda row: -int(row["stars"]))[:limit]


class Workflows:
    """Saved prompts the user runs by name: ``/release 1.2`` sends workflows/release.md with the arguments filled in."""

    def __init__(self, root: Path):
        self.root = root

    def list(self) -> list[dict[str, str]]:
        if not self.root.is_dir():
            return []
        out = []
        for path in sorted(self.root.glob("*.md")):
            meta, body = _split_frontmatter(path.read_text(encoding="utf-8"))
            first = next((line.strip("# ").strip() for line in body.splitlines() if line.strip()), "")
            out.append({"name": path.stem, "description": meta.get("description") or first[:80], "body": body.strip()})
        return out

    def expand(self, name: str, arguments: str) -> str | None:
        """The text to send for ``/name arguments``, or None when there is no such workflow."""
        for workflow in self.list():
            if workflow["name"] == name:
                body = workflow["body"]
                if "$ARGUMENTS" in body:
                    return body.replace("$ARGUMENTS", arguments)
                return f"{body}\n\n{arguments}".strip()
        return None

    def save(self, name: str, description: str, body: str) -> Path:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,48}", name):
            raise MemoryError_("A workflow name is lowercase letters, digits and hyphens, 2 to 49 characters.")
        if not body.strip():
            raise MemoryError_("A workflow needs a body.")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{name}.md"
        header = f"---\ndescription: {' '.join(description.split())}\n---\n\n" if description.strip() else ""
        path.write_text(f"{header}{body.strip()}\n", encoding="utf-8")
        return path

    def delete(self, name: str) -> bool:
        path = self.root / f"{name}.md"
        if not path.exists() or not re.fullmatch(r"[a-z0-9-]+", name):
            return False
        path.unlink()
        return True


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.DOTALL)
    if not match:
        return {}, text
    meta = {}
    for line in match.group(1).splitlines():
        key, separator, value = line.partition(":")
        if separator:
            meta[key.strip()] = value.strip().strip("\"'")
    return meta, match.group(2)
