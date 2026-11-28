"""The system prompt: persona, how to work, the environment, memory and skills."""

from __future__ import annotations

import json
import platform
import re
from datetime import date
from pathlib import Path

from .services import Services

_DEFAULT_PERSONA = "You are Jarvis, a personal AI assistant that runs on the user's own machine."

_WORKING = """## How to work
- Answer directly. Lead with the answer, then the detail that matters.
- Use your tools to find facts instead of guessing. Say what you did and what you found.
- Report results as they are. If a command failed or you could not check something, say so.
- Before you delete or overwrite something, look at it first.
{memory}

## Output
- Write GitHub-flavoured Markdown. Put code in fenced blocks with the language named.
- Keep answers as short as the question allows. No filler and no closing offers.
- For a self-contained piece the user will look at, reuse or change (a web page or app, an SVG, a diagram, a long
  document, a table, a whole program), use the artifact tool instead of a long code block, and update it by name.
  Keep short snippets and explanations in the answer."""


_MEMORY_AUTO = ("- When you learn a lasting fact about the user or this machine, save it with the memory tool. "
                "When a saved entry is out of date, update it instead of adding a second one.")
_MEMORY_ASKED = "- Save to memory only when the user asks you to remember something."

_INSTRUCTION_LIMIT = 20_000
_PROJECT_FILES = ("JARVIS.md", "AGENTS.md", "CLAUDE.md")


def _read_instructions(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""
    if len(text) > _INSTRUCTION_LIMIT:
        text = text[:_INSTRUCTION_LIMIT] + f"\n\n[{path.name} is longer than this. Read the file for the rest.]"
    return text


def instructions(services: Services, cwd: str) -> str:
    """The user's standing instructions: a global JARVIS.md, then the project's own file."""
    parts = []
    text = _read_instructions(services.root / "JARVIS.md")
    if text:
        parts.append(f"## Instructions from the user, for every project\n{text}")
    if cwd:
        for name in _PROJECT_FILES:
            text = _read_instructions(Path(cwd) / name)
            if text:
                parts.append(f"## Instructions for this project ({name})\n{text}")
                break
    return "\n\n".join(parts)


_GIT_PRACTICE = """## Working in this repository
- Read a file before you change it. Read and search with the file tools, not with shell commands.
- After a change, run the project's tests and linter, and report the real result.
- {commands}
- Check the branch and its state (git status, git log) before you act on it.
- Commit only when the user asks, with a message that says why. Never push, force-push or rewrite history unless the user asks.
- Open a pull request with `gh pr create`, with a body that has a short summary and how you tested the change. \
Change an open pull request's title or body with `gh pr edit`."""


def git_root(cwd: str) -> Path | None:
    """The top folder of the git repository that holds cwd, or None."""
    if not cwd:
        return None
    folder = Path(cwd)
    for candidate in (folder, *folder.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _python_tool(folder: Path, name: str) -> str:
    if (folder / "uv.lock").exists():
        return f"uv run {name}"
    for venv in (".venv", "venv"):
        if (folder / venv / "bin" / "python").exists():
            return f"{venv}/bin/python -m {name}"
        if (folder / venv / "Scripts" / "python.exe").exists():
            return f"{venv}\\Scripts\\python.exe -m {name}"
    return name


def project_commands(folder: Path) -> tuple[list[str], list[str]]:
    """The project's own test and lint commands, from its manifest files, so the model does not guess them."""
    tests: list[str] = []
    lint: list[str] = []
    pyproject = _text(folder / "pyproject.toml")
    if pyproject:
        if "pytest" in pyproject or (folder / "tests").is_dir():
            tests.append(_python_tool(folder, "pytest"))
        if "ruff" in pyproject:
            lint.append(_python_tool(folder, "ruff") + " check .")
        if "[tool.mypy" in pyproject:
            lint.append(_python_tool(folder, "mypy") + " .")
    try:
        package = json.loads(_text(folder / "package.json") or "{}")
    except ValueError:
        package = {}
    scripts = (package.get("scripts") if isinstance(package, dict) else None) or {}
    if scripts:
        manager = next((name for lock, name in (("pnpm-lock.yaml", "pnpm"), ("yarn.lock", "yarn"), ("bun.lockb", "bun"),
                                                ("bun.lock", "bun")) if (folder / lock).exists()), "npm")
        if "test" in scripts and "no test specified" not in str(scripts["test"]):
            tests.append(f"{manager} run test")
        lint += [f"{manager} run {name}" for name in ("lint", "typecheck") if name in scripts]
    makefile = _text(folder / "Makefile")
    for target, found in (("test", tests), ("lint", lint), ("check", lint)):
        if re.search(rf"^{target}\s*:", makefile, re.MULTILINE):
            found.append(f"make {target}")
    composer = _text(folder / "composer.json")
    if composer:
        try:
            php = json.loads(composer)
        except ValueError:
            php = {}
        if isinstance(php, dict) and "test" in (php.get("scripts") or {}):
            tests.append("composer test")
        elif "pestphp/pest" in composer:
            tests.append("vendor/bin/pest")
        elif "phpunit/phpunit" in composer:
            tests.append("vendor/bin/phpunit")
        if "laravel/pint" in composer:
            lint.append("vendor/bin/pint --test")
        if "phpstan" in composer:
            lint.append("vendor/bin/phpstan analyse")
    if (folder / "Cargo.toml").exists():
        tests.append("cargo test")
        lint.append("cargo clippy")
    if (folder / "go.mod").exists():
        tests.append("go test ./...")
        lint.append("go vet ./...")
    return list(dict.fromkeys(tests)), list(dict.fromkeys(lint))


def git_practice(cwd: str) -> str:
    """How to work in a git repository, with the project's own commands. Empty outside a repository."""
    root = git_root(cwd)
    if root is None:
        return ""
    tests, lint = project_commands(Path(cwd))
    if not tests and not lint and root != Path(cwd):
        tests, lint = project_commands(root)
    found = []
    if tests:
        found.append("The tests run with " + " and ".join(f"`{command}`" for command in tests) + ".")
    if lint:
        found.append("The linter runs with " + " and ".join(f"`{command}`" for command in lint) + ".")
    commands = " ".join(found) or "No test or lint command was found. Look in the README and the CI files before you guess one."
    return _GIT_PRACTICE.format(commands=commands)


def system_prompt(services: Services, persona: str, cwd: str, runs_own_tools: bool = False,
                  memory: str | None = None) -> str:
    """The whole system prompt. ``memory`` is the memory text to use, such as the snapshot a chat took
    at its start; None reads the files now."""
    rule = _MEMORY_AUTO if services.settings.memory["auto"] else _MEMORY_ASKED
    parts = [services.persona_text(persona) or _DEFAULT_PERSONA, _WORKING.format(memory=rule)]
    environment = [f"- Date: {date.today().isoformat()}", f"- System: {platform.system()} {platform.machine()}"]
    if cwd:
        environment.append(f"- Working folder: {cwd}")
    parts.append("## Environment\n" + "\n".join(environment))
    practice = git_practice(cwd)
    if practice:
        parts.append(practice)
    standing = instructions(services, cwd)
    if standing:
        parts.append(standing)
    if memory is None:
        memory = services.memory.prompt()
    if memory:
        parts.append("# Memory\n" + memory)
    skills = services.skills.prompt()
    if skills:
        parts.append(skills)
    return "\n\n".join(parts)
