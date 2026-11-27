"""The tools that find files: glob finds them by name, grep by what they contain.

Both use ripgrep when it is installed: it is fast, and it skips what .gitignore
names the way git does. Without ripgrep, a Python search does the same work more
slowly. The two give the same answer for the same files (the same order, format
and limits), so a model meets one behaviour whatever the machine has. The tests
run both and compare them.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .file_tools import error, plural, shown, similar_names, split_lines
from .tools import Tool, ToolContext, ToolResult, find_program, kill_tree, own_group, resolve, schema

# Folders that are large, generated or private to a tool. Searching them buries the answer.
SKIP_DIRS = (".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".next", ".cache")
MAX_SEARCH_FILE = 2 * 1024 * 1024  # grep skips larger files, which are rarely text a person wrote
DEFAULT_RESULTS = 100  # enough to act on, small enough to read; the model can ask for more
MAX_SHOWN_LINE = 300  # characters of one matching line


def by_path(relative: str) -> list[str]:
    """Sort key: folder by folder, as ripgrep sorts, so that a/x comes before a-b/x."""
    return relative.split("/")


# --- name patterns -------------------------------------------------------------

def glob_regex(pattern: str) -> re.Pattern[str]:
    """A glob as a regular expression: * and ? stay inside one folder, ** crosses folders, {a,b} is either."""
    out, index, braces = [], 0, 0
    while index < len(pattern):
        char = pattern[index]
        if pattern.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
            continue
        if pattern.startswith("**", index):
            out.append(".*")
            index += 2
            continue
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "[" and "]" in pattern[index + 1:]:
            end = pattern.index("]", index + 1)
            body = pattern[index + 1:end]
            out.append("[" + ("^" + body[1:] if body.startswith("!") else body).replace("\\", "\\\\") + "]")
            index = end
        elif char == "{":
            out.append("(?:")
            braces += 1
        elif char == "}" and braces:
            out.append(")")
            braces -= 1
        elif char == "," and braces:
            out.append("|")
        else:
            out.append(re.escape(char))
        index += 1
    return re.compile("".join(out) + ")" * braces + r"\Z")


def name_matcher(pattern: str) -> Callable[[str], bool]:
    """A test for a path relative to the search folder.

    As in .gitignore and ripgrep, a pattern without / matches the file name at any depth (*.md),
    and a pattern with / matches the whole relative path (notes/**/*.md).
    """
    pattern = pattern.strip().removeprefix("./")
    regex = glob_regex(pattern.lstrip("/"))
    if "/" in pattern.rstrip("/"):
        return lambda relative: bool(regex.match(relative))
    return lambda relative: bool(regex.match(relative.rsplit("/", 1)[-1]))


# --- which files: .gitignore without ripgrep -----------------------------------

@dataclass(slots=True)
class IgnoreRule:
    folder: Path  # the folder of the .gitignore file the rule is from
    regex: re.Pattern[str]
    whole_path: bool  # the pattern has a /, so it matches the path from that folder, not just a name
    folders_only: bool
    negated: bool  # a rule that starts with ! takes a file back in


def gitignore_rules(folder: Path) -> list[IgnoreRule]:
    """The rules of the .gitignore file in this folder: enough of the format for everyday files."""
    try:
        text = (folder / ".gitignore").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    rules = []
    for line in (raw.strip() for raw in text.splitlines()):
        if not line or line.startswith("#"):
            continue
        negated, line = line.startswith("!"), line.removeprefix("!")
        folders_only, line = line.endswith("/"), line.rstrip("/")
        if line:
            rules.append(IgnoreRule(folder, glob_regex(line.lstrip("/")), "/" in line, folders_only, negated))
    return rules


def is_ignored(rules: list[IgnoreRule], path: Path, is_folder: bool) -> bool:
    """True when the last rule that matches the path ignores it, as in git."""
    ignored = False
    for rule in rules:
        if rule.folders_only and not is_folder:
            continue
        try:
            relative = path.relative_to(rule.folder).as_posix()
        except ValueError:
            continue
        if rule.regex.match(relative if rule.whole_path else path.name):
            ignored = not rule.negated
    return ignored


def rules_above(root: Path) -> list[IgnoreRule]:
    """The .gitignore rules of the folders above root, up to the top of its git repository."""
    rules: list[IgnoreRule] = []
    for folder in root.parents:
        rules = gitignore_rules(folder) + rules
        if (folder / ".git").exists():
            return rules
    return []  # not in a repository: only the .gitignore files under root count


def walk(root: Path) -> list[str]:
    """Every file under root, as relative paths in ripgrep's order, without SKIP_DIRS and ignored files."""
    found: list[str] = []

    def visit(folder: Path, rules: list[IgnoreRule]) -> None:
        rules = rules + gitignore_rules(folder)
        try:
            entries = list(os.scandir(folder))
        except OSError:
            return
        for entry in entries:
            path = Path(entry.path)
            try:
                if entry.is_symlink():
                    continue  # ripgrep does not follow links either
                if entry.is_dir():
                    if entry.name not in SKIP_DIRS and not is_ignored(rules, path, True):
                        visit(path, rules)
                elif entry.is_file() and not is_ignored(rules, path, False):
                    found.append(path.relative_to(root).as_posix())
            except OSError:
                continue

    visit(root, rules_above(root))
    return sorted(found, key=by_path)


# --- ripgrep -------------------------------------------------------------------

def ripgrep() -> str | None:
    return find_program("rg")


def ripgrep_command(program: str) -> list[str]:
    """The options both searches share. Hidden files count; ignore files count even outside a git repository."""
    command = [program, "--hidden", "--no-require-git", "--no-messages", "--no-config", "--sort", "path"]
    for name in SKIP_DIRS:
        command += ["--glob", f"!{name}/"]
    return command


def ripgrep_files(program: str, root: Path) -> list[str] | None:
    """Every file under root, as ripgrep sees it. None when ripgrep could not run."""
    try:
        done = subprocess.run(ripgrep_command(program) + ["--files"], cwd=root, capture_output=True, timeout=60,
                              stdin=subprocess.DEVNULL, **own_group())
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode not in (0, 1, 2):  # 1: no files; 2: some folders could not be read
        return None
    lines = done.stdout.decode("utf-8", "replace").splitlines()
    return sorted((line.replace("\\", "/") for line in lines if line), key=by_path)


def all_files(root: Path) -> list[str]:
    program = ripgrep()
    files = ripgrep_files(program, root) if program else None
    return walk(root) if files is None else files


# --- glob ----------------------------------------------------------------------

async def glob(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    root = resolve(arguments.get("path") or ".", context)
    if not root.is_dir():
        return error(f"There is no folder at {shown(root, context)}.{similar_names(root)}")
    pattern, limit = arguments["pattern"], DEFAULT_RESULTS
    matches = name_matcher(pattern)

    def newest_first() -> list[str]:
        # The file changed last is most often the one that matters now.
        dated = []
        for relative in all_files(root):
            if matches(relative):
                try:
                    dated.append((-(root / relative).stat().st_mtime, relative))
                except OSError:
                    continue
        return [relative for _, relative in sorted(dated)]

    hits = await asyncio.to_thread(newest_first)
    if not hits:
        return ToolResult(f"No files match {pattern} in {shown(root, context)}.")
    lines = [shown(root / relative, context) for relative in hits[:limit]]
    if len(hits) > limit:
        lines.append(f"[Showing the {limit} newest of {len(hits)} matches. Narrow the pattern or the folder.]")
    return ToolResult("\n".join(lines), meta={"count": len(hits)})


# --- grep: both searches fill the same result ----------------------------------

Found = dict[str, dict[int, tuple[str, bool]]]  # file -> line number -> (text, whether the line matches)


def add_line(found: Found, relative: str, number: int, text: str, is_match: bool) -> None:
    rows = found.setdefault(relative, {})
    if is_match or number not in rows:  # a line can be context for one match and a match itself
        rows[number] = (text.rstrip("\r\n"), is_match)


@dataclass(slots=True)
class Search:
    root: Path
    pattern: str
    ignore_case: bool
    include: str | None  # a file name pattern, for example *.md
    context_lines: int
    stop_after: int | None  # stop at the end of the file where the match count passes this

    @property
    def folder(self) -> Path:
        return self.root.parent if self.root.is_file() else self.root


def python_search(search: Search, regex: re.Pattern[str]) -> Found:
    found: Found = {}
    matches = 0
    include = name_matcher(search.include) if search.include and search.root.is_dir() else None
    for relative in [search.root.name] if search.root.is_file() else walk(search.root):
        if include and not include(relative):
            continue
        try:
            path = search.folder / relative
            if path.stat().st_size > MAX_SEARCH_FILE:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        if b"\0" in data:
            continue  # binary, as ripgrep decides
        lines = split_lines(data.decode("utf-8", "replace"))
        for index, line in enumerate(lines):
            if regex.search(line):
                matches += 1
                start, end = max(index - search.context_lines, 0), min(index + search.context_lines + 1, len(lines))
                for near in range(start, end):
                    add_line(found, relative, near + 1, lines[near], near == index)
        if search.stop_after is not None and matches > search.stop_after:
            break
    return found


def ripgrep_search(search: Search, program: str) -> Found | str:
    """The same search through ripgrep's JSON output. Returns ripgrep's complaint when it rejects the pattern."""
    command = ripgrep_command(program) + ["--json", "--max-filesize", str(MAX_SEARCH_FILE), "--regexp", search.pattern]
    if search.ignore_case:
        command.append("--ignore-case")
    if search.context_lines:
        command += ["--context", str(search.context_lines)]
    if search.include and search.root.is_dir():
        command += ["--glob", search.include]
    if search.root.is_file():
        command += ["--", search.root.name]
    process = subprocess.Popen(command, cwd=search.folder, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, **own_group())
    timer = threading.Timer(60, kill_tree, (process,))
    timer.start()
    found: Found = {}
    matches = 0
    try:
        assert process.stdout
        for raw in process.stdout:
            event = json.loads(raw)
            if event["type"] == "end" and search.stop_after is not None and matches > search.stop_after:
                break
            if event["type"] not in ("match", "context"):
                continue
            data = event["data"]
            relative, text = (data.get("path") or {}).get("text"), (data.get("lines") or {}).get("text")
            if relative is None or text is None:
                continue  # a name or a line that is not UTF-8
            matches += event["type"] == "match"
            for offset, line in enumerate(split_lines(text) or [""]):
                add_line(found, relative.replace("\\", "/"), data["line_number"] + offset, line, event["type"] == "match")
    finally:
        timer.cancel()
        if process.poll() is None:
            kill_tree(process)
        process.wait()
        complaint = process.stderr.read().decode("utf-8", "replace").strip() if process.stderr else ""
    return complaint if process.returncode == 2 and not found and complaint else found


def run_search(search: Search) -> Found | str:
    """ripgrep when it is installed, else Python. Returns the result, or why the pattern is not valid."""
    program, complaint = ripgrep(), ""
    if program:
        answer = ripgrep_search(search, program)
        if not isinstance(answer, str):
            return answer
        complaint = answer  # Python's regular expressions may still take it (look-behind, for example)
    try:
        regex = re.compile(search.pattern, re.IGNORECASE if search.ignore_case else 0)
    except re.error as exc:
        return complaint or str(exc)
    return python_search(search, regex)


def keep_first(found: Found, limit: int, context_lines: int) -> bool:
    """Keep the first ``limit`` matching lines and the context after the last one. True when something was left out.

    Both searches stop late (at the end of a file), so this one function decides what the model sees.
    """
    kept, cut = 0, False
    for relative in list(found):
        rows = found[relative]
        matches = sorted(number for number, (_, is_match) in rows.items() if is_match)
        if kept + len(matches) <= limit:
            kept += len(matches)
            continue
        cut = True
        if kept >= limit:
            del found[relative]
            continue
        last = matches[limit - kept - 1]
        found[relative] = {number: (text, is_match and number <= last) for number, (text, is_match) in rows.items()
                           if number <= last + context_lines}
        kept = limit
    return cut


def as_lines(found: Found, name: Callable[[str], str], context_lines: int) -> str:
    """grep's own format: file:line: text for a match, file-line- text for context, -- between groups."""
    out: list[str] = []
    for relative, rows in found.items():
        previous = None
        for number in sorted(rows):
            if context_lines and out and (previous is None or number > previous + 1):
                out.append("--")
            text, is_match = rows[number]
            if len(text) > MAX_SHOWN_LINE:
                text = text[:MAX_SHOWN_LINE] + " [...]"
            mark = ":" if is_match else "-"
            out.append(f"{name(relative)}{mark}{number}{mark} {text}")
            previous = number
    return "\n".join(out)


def as_counts(found: Found, name: Callable[[str], str], limit: int) -> str:
    counts = [(relative, sum(is_match for _, is_match in rows.values())) for relative, rows in found.items()]
    lines = "\n".join(f"{name(relative)}: {count}" for relative, count in counts[:limit])
    total = sum(count for _, count in counts)
    return f"{lines}\n\n{plural(total, 'matching line')} in {plural(len(counts), 'file')}."


async def grep(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    root = resolve(arguments.get("path") or ".", context)
    if not root.exists():
        return error(f"There is no file or folder at {shown(root, context)}.{similar_names(root)}")
    mode = arguments.get("output") or "content"
    if mode not in ("content", "files", "count"):
        return error("output must be content, files or count.")
    limit = min(max(int(arguments.get("limit") or DEFAULT_RESULTS), 1), 1000)
    context_lines = min(max(int(arguments.get("context") or 0), 0), 10) if mode == "content" else 0
    search = Search(root, arguments["pattern"], bool(arguments.get("ignore_case")), arguments.get("glob") or None,
                    context_lines, limit if mode == "content" else None)

    found = await asyncio.to_thread(run_search, search)
    if isinstance(found, str):
        return error(f"The pattern is not a valid regular expression: {found}")
    if not found:
        return ToolResult(f"No matches for {search.pattern} in {shown(root, context)}.")

    def name(relative: str) -> str:
        return shown(search.folder / relative, context)

    if mode == "files":
        text, cut = "\n".join(name(relative) for relative in list(found)[:limit]), len(found) > limit
    elif mode == "count":
        text, cut = as_counts(found, name, limit), len(found) > limit
    else:
        cut = keep_first(found, limit, context_lines)
        text = as_lines(found, name, context_lines)
    if cut:
        text += f"\n\n[Stopped at {limit} results. Narrow the pattern, the path or the glob, or raise limit.]"
    return ToolResult(text, meta={"files": len(found)})


# --- the tools -----------------------------------------------------------------

def search_tools() -> list[Tool]:
    string = {"type": "string"}
    return [
        Tool("glob", "Find files by name, newest first. *.pdf matches at any depth; notes/**/*.md only under notes.",
             schema({"pattern": string, "path": string}, ["pattern"]), "safe", glob),
        Tool("grep", "Search file contents with a regular expression. Returns file:line: text.",
             schema({"pattern": string, "path": string,
                     "glob": {**string, "description": "Only files whose names match, for example *.md"},
                     "output": {**string, "enum": ["content", "files", "count"]},
                     "context": {"type": "integer", "description": "Lines before and after each match"},
                     "ignore_case": {"type": "boolean"}, "limit": {"type": "integer"}}, ["pattern"]),
             "safe", grep),
    ]
