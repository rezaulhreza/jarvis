"""Long-term memory and skills, as plain files the user can read and edit.

Memory is two small Markdown files that go into every system prompt:
``USER.md`` (who the user is) and ``MEMORY.md`` (what the assistant learned).
Skills are folders with a ``SKILL.md``; only their name and description are in
the prompt, and the body is loaded when a task calls for it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

TARGETS = {"user": "USER.md", "memory": "MEMORY.md"}
LIMITS = {"user": 4000, "memory": 6000}  # characters; small on purpose, memory rides in every prompt


class MemoryError_(Exception):
    pass


class Memory:
    def __init__(self, root: Path):
        self.root = root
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

    def add(self, target: str, entry: str) -> str:
        entry = " ".join(entry.split())
        if not entry:
            raise MemoryError_("The entry is empty.")
        if entry in self.entries(target):
            return "Already saved."
        current = self.read(target)
        self.write(target, f"{current}\n- {entry}" if current else f"- {entry}")
        return "Saved."

    def replace(self, target: str, old: str, new: str) -> str:
        current = self.read(target)
        if not old or current.count(old) != 1:
            raise MemoryError_("`old` must match exactly one place in the file.")
        self.write(target, current.replace(old, new))
        return "Updated."

    def remove(self, target: str, old: str) -> str:
        lines = self.read(target).splitlines()
        kept = [line for line in lines if old not in line]
        if not old or len(kept) == len(lines):
            raise MemoryError_("No entry holds that text.")
        self.write(target, "\n".join(kept))
        return f"Removed {len(lines) - len(kept)} line(s)."

    def prompt(self) -> str:
        parts = []
        for target, title in (("user", "About the user"), ("memory", "Your notes from earlier conversations")):
            text = self.read(target)
            if text:
                parts.append(f"## {title}\n{text}")
        return "\n\n".join(parts)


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
