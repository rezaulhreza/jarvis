"""The tools Jarvis runs itself.

Each tool has a JSON schema, a risk level and an async ``run``. Risk decides
whether a call needs approval: ``safe`` reads, ``edit`` changes files in the
working folder, ``exec`` runs commands. ``change_risk`` gives a file change its
risk: ``outside`` and ``guarded`` changes ask first.
"""

from __future__ import annotations

import asyncio
import html
import ipaddress
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .config import data_dir

MAX_OUTPUT = 40_000
_SEARCH_TRIES = 3
_SEARCH_RETRY_SECONDS = 8  # no new try after this, so a slow search still ends with its own error
_TAVILY_URL = "https://api.tavily.com/search"
_TAVILY_ERRORS = {401: "Tavily refused the API key.", 429: "Tavily is getting too many requests.",
                  432: "The Tavily key or plan reached its limit.", 433: "The Tavily pay-as-you-go limit is reached."}


@dataclass(slots=True)
class ToolContext:
    cwd: str = ""
    emit: Callable[[str], None] | None = None  # live output, for long commands
    reads: dict[str, Any] | None = None  # files read in this chat; see file_tools. None turns the read rule off
    call_id: str = ""  # the tool call this context belongs to, when the agent runs it


@dataclass(slots=True)
class ToolResult:
    output: str
    is_error: bool = False
    meta: dict[str, Any] = field(default_factory=dict)
    images: list[dict[str, Any]] = field(default_factory=list)  # {"media_type", "data"} with base64 data


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    risk: str
    run: Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult]]
    hosted: bool = False  # also offered to providers that run their own tools
    risk_for: Callable[[dict[str, Any], ToolContext], str] | None = None

    def risk_of(self, arguments: dict[str, Any], context: ToolContext) -> str:
        return self.risk_for(arguments, context) if self.risk_for else self.risk


def schema(properties: dict[str, dict[str, Any]], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or [], "additionalProperties": False}


_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def validate(tool: Tool, arguments: dict[str, Any]) -> str | None:
    """Check a call against the tool's schema. Returns the problem, or None."""
    properties = tool.parameters.get("properties", {})
    for name in tool.parameters.get("required", []):
        if name not in arguments:
            return f"Missing required argument: {name}"
    for name, value in arguments.items():
        if name not in properties:
            if tool.parameters.get("additionalProperties") is False:
                return f"Unknown argument: {name}"
            continue
        expected = _TYPES.get(properties[name].get("type", ""))
        if expected and (not isinstance(value, expected) or (isinstance(value, bool) and expected is not bool)):
            return f"Argument {name} must be of type {properties[name]['type']}"
    return None


def clip(text: str, limit: int = MAX_OUTPUT) -> str:
    """Cut long output in the middle and say so, so the model knows it is not complete."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n\n[... {len(text) - limit} characters left out ...]\n\n{text[-half:]}"


def resolve(path: str, context: ToolContext) -> Path:
    base = Path(context.cwd or os.getcwd())
    target = Path(path).expanduser()
    return (target if target.is_absolute() else base / target).resolve()


def inside_cwd(path: str, context: ToolContext) -> bool:
    try:
        target, cwd = resolve(path, context), Path(context.cwd or os.getcwd()).resolve()
        inside = _below(target, cwd)
        if inside is None:
            return False
        folder = [target, *target.parents][len(inside)]
        return folder == cwd or folder.samefile(cwd)  # the same folder, typed in another letter case
    except (ValueError, OSError, RuntimeError):  # RuntimeError: "~name" of a user who does not exist
        return False


# --- file changes ------------------------------------------------------------

# Files and folders that an agent or git takes orders from: what runs without a question, hooks, servers to start.
# Who changes one of them can run anything, so a change asks first, also inside the working folder.
_GUARDED = frozenset((".git", ".jarvis", ".claude", ".claude.json", ".mcp.json", ".codex", ".agents", ".gemini",
                      ".opencode", "opencode.json", "opencode.jsonc", ".qwen", ".kimi", ".copilot"))
_GUARDED_HOME = ("library", "appdata")  # with every hidden name there: shell profiles, SSH keys, programs that start at login
_PATH_KEYS = ("path", "file_path", "filePath", "filepath", "notebook_path")


def changed_paths(arguments: Mapping[str, Any]) -> list[str]:
    """The files that a call to a file tool names, whichever agent the tool belongs to."""
    listed = arguments.get("paths")
    found = [*(arguments.get(key) for key in _PATH_KEYS), *(listed if isinstance(listed, list) else [])]
    return [path for path in found if isinstance(path, str) and path]


def change_risk(arguments: Mapping[str, Any], context: ToolContext) -> str:
    """The risk of a file change. Only ``edit``, a change inside the working folder, runs in auto mode.

    ``guarded`` is a file that can decide what runs (see ``_GUARDED``). ``outside`` is any other file outside the
    working folder, or a change that does not say which file it is for.
    """
    paths = changed_paths(arguments)
    try:
        if any(_is_guarded(path, context) for path in paths):
            return "guarded"
    except (ValueError, OSError, RuntimeError):
        return "outside"
    return "edit" if paths and all(inside_cwd(path, context) for path in paths) else "outside"


def _is_guarded(path: str, context: ToolContext) -> bool:
    cwd = Path(context.cwd or os.getcwd())
    typed = Path(os.path.normpath(cwd / Path(path).expanduser()))  # a guarded name can be a link to another folder
    return any(_guards(target, cwd.resolve()) for target in (resolve(path, context), typed))


def _guards(path: Path, cwd: Path) -> bool:
    own = (data_dir(), os.environ.get("CLAUDE_CONFIG_DIR"), os.environ.get("CODEX_HOME"))
    if any(folder and _below(path, Path(folder).expanduser().resolve()) is not None for folder in own):
        return True
    inside = _below(path, cwd)
    # Inside the working folder only the names from there on count: the folder itself can be in .claude/worktrees.
    names = _names(path) if inside is None else (*_names(cwd)[-1:], *inside)
    for start in range(len(names) - 3):
        if names[start:start + 2] == (".claude", "worktrees"):  # the copy of the project that a sub-agent of Claude works in
            names = names[:start] + names[start + 3:]
            break
    if _GUARDED.intersection(names):
        return True
    if inside == ("head",):  # with a "config" next to it, git takes the folder itself for a repository
        return True
    # A git folder can have any name: ".bare" next to worktrees, or the working folder itself.
    if any((folder / "HEAD").exists() and (folder / "objects").exists() for folder in list(path.parents)[:len(inside or ())]):
        return True
    home = Path.home().resolve()
    under = _below(path, home)
    if not under or not (under[0].startswith(".") or under[0] in _GUARDED_HOME):
        return False
    return (_below(cwd, home) or ("",))[0] != under[0]  # unless the user opened that folder, or one inside it


def _names(path: Path) -> tuple[str, ...]:
    """The parts of a path as macOS and Windows compare them: in any case, and without dots or spaces at the end."""
    return tuple(part.rstrip(". ").casefold() for part in path.parts)


def _below(path: Path, folder: Path) -> tuple[str, ...] | None:
    """The names that lead from ``folder`` to ``path``, or None when it is somewhere else."""
    names, start = _names(path), _names(folder)
    return names[len(start):] if names[:len(start)] == start else None


# --- shell -------------------------------------------------------------------

# Windows process creation flags (subprocess has these names only on Windows).
_NEW_PROCESS_GROUP = 0x00000200
_NO_WINDOW = 0x08000000  # no console window appears when the desktop app runs a command


def child_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment for a program that Jarvis starts: this process's own, then ``extra``.

    A packaged Linux or BSD app runs with LD_LIBRARY_PATH set to its own libraries. PyInstaller sets that and
    keeps the user's value in LD_LIBRARY_PATH_ORIG. A system program must not load the app's libraries, so
    the user's value goes back, as the PyInstaller manual says.
    """
    environment = dict(os.environ)
    if getattr(sys, "frozen", False) and sys.platform not in ("win32", "darwin"):
        original = environment.get("LD_LIBRARY_PATH_ORIG")
        if original is not None:
            environment["LD_LIBRARY_PATH"] = original
        else:
            environment.pop("LD_LIBRARY_PATH", None)  # it was not set before the app started
    environment.update(extra or {})
    return environment


def own_group() -> dict[str, Any]:
    """Arguments for a subprocess call that put the child in its own process group, so kill_tree can stop all of it."""
    if os.name == "nt":
        return {"creationflags": _NEW_PROCESS_GROUP | _NO_WINDOW}
    return {"start_new_session": True}


def kill_tree(process: Any) -> None:
    """Stop a process started with own_group() and every process below it."""
    if os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGKILL)  # the whole group, so child processes stop too
        except (ProcessLookupError, PermissionError):
            pass
        return
    try:
        done = subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=10, creationflags=_NO_WINDOW)
        if done.returncode == 0:
            return
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        process.kill()  # taskkill is missing or failed: stop at least the process itself
    except OSError:
        pass


def _descendants(pid: int) -> list[int]:
    """The processes below ``pid`` now (POSIX). Once a parent exits, nothing leads to its children."""
    try:
        table = subprocess.run(["ps", "-Ao", "pid=,ppid="], stdin=subprocess.DEVNULL, capture_output=True,
                               text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    children: dict[int, list[int]] = {}
    for line in table.splitlines():
        fields = line.split()
        if len(fields) == 2:
            children.setdefault(int(fields[1]), []).append(int(fields[0]))
    found: list[int] = []
    waiting = [pid]
    while waiting:
        below = children.get(waiting.pop(), [])
        found += below
        waiting += below
    return found


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


async def stop_process(process: Any, grace: float = 2.0) -> None:
    """End a process started with own_group(), and everything it started. First its input closes, so
    it can end by itself. Then whatever is left is killed, also when the caller is cancelled. A child
    can have a process group of its own, so the children are listed while their parent still runs."""
    family = _descendants(process.pid) if os.name != "nt" and process.returncode is None else []
    try:
        if process.stdin:
            try:
                process.stdin.close()
            except (OSError, RuntimeError):
                pass
        if process.returncode is None:
            try:
                await asyncio.wait_for(process.wait(), grace)
            except asyncio.TimeoutError:
                pass
        for _ in range(20):  # a child that ends with its parent gets a moment to do so
            if not any(_running(pid) for pid in family):
                break
            await asyncio.sleep(0.05)
    finally:
        for pid in family:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        if os.name != "nt" or process.returncode is None:
            kill_tree(process)  # on POSIX also after a normal exit: the group can still hold processes
    try:
        await asyncio.wait_for(process.wait(), 2)
    except asyncio.TimeoutError:
        pass


def stop_command(pid: int) -> str:
    """The command that stops a background job and its child processes."""
    return f"taskkill /T /F /PID {pid}" if os.name == "nt" else f"kill -- -{pid}"


def find_program(name: str, folders: Iterable[str] = (), extensions: tuple[str, ...] = (".exe", ".cmd")) -> str | None:
    """The full path of a program: from PATH first, then from the usual install folders.

    The folders matter when PATH is short (a double-clicked app) or stale (right after an install).
    On Windows the file needs one of the extensions. PATH is read by hand there, because
    shutil.which also looks in the working folder, which can be a project that nobody checked.
    A full path names one file, so nothing is searched.
    """
    names: tuple[str, ...] = (name,)
    if os.name == "nt" and not name.lower().endswith(extensions):
        names = tuple(name + extension for extension in extensions)
    if os.path.isabs(name):
        return next((file for file in names if os.path.isfile(file) and os.access(file, os.X_OK)), None)
    if os.name != "nt":
        found = shutil.which(name)
        if found:
            return found
    else:
        folders = [entry for entry in os.environ.get("PATH", "").split(os.pathsep) if os.path.isabs(entry)] + list(folders)
    for folder in folders:
        for file in names:
            candidate = os.path.join(os.path.expanduser(folder), file)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return None


def shell_name() -> str:
    """The shell that runs a bash tool command on this platform, for the tool description."""
    if os.name == "nt":
        return ("cmd.exe, the Windows Command Prompt. Write Windows commands such as dir, type, findstr and where. "
                "POSIX commands do not work there. To use PowerShell, run powershell -NoProfile -Command \"...\"")
    return "/bin/sh (POSIX sh)"


async def _bash(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    command = arguments["command"]
    timeout = min(max(int(arguments.get("timeout") or 120), 1), 600)
    if arguments.get("background"):
        # For servers and watchers: start it, return at once, and leave the output in a file to read later.
        handle, log = tempfile.mkstemp(prefix="jarvis-job-", suffix=".log")
        try:
            job = await asyncio.create_subprocess_shell(command, cwd=context.cwd or None, stdin=asyncio.subprocess.DEVNULL,
                                                        stdout=handle, stderr=asyncio.subprocess.STDOUT,
                                                        env=child_env(), **own_group())
        except (OSError, NotImplementedError) as exc:
            return ToolResult(f"The command could not start: {exc}", True)
        finally:
            os.close(handle)
        _JOBS[job.pid] = {"process": job, "log": log, "read": 0}
        return ToolResult(f"Started in the background as job {job.pid}. Use the job tool with id {job.pid} to read its "
                          f"new output or to stop it. The output also goes to {log}; to stop it by hand: "
                          f"{stop_command(job.pid)}", meta={"pid": job.pid, "log": log})
    try:
        process = await asyncio.create_subprocess_shell(
            command, cwd=context.cwd or None, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=child_env(), **own_group())
    except (OSError, NotImplementedError) as exc:  # an event loop without subprocess support raises the second
        return ToolResult(f"The command could not start: {exc}", True)
    chunks: list[str] = []

    async def pump() -> None:
        assert process.stdout
        while data := await process.stdout.read(4096):
            text = data.decode("utf-8", "replace")
            chunks.append(text)
            if context.emit:
                context.emit(text)

    timed_out = False
    try:
        await asyncio.wait_for(asyncio.gather(pump(), process.wait()), timeout)
    except asyncio.TimeoutError:
        timed_out = True
        kill_tree(process)
        await process.wait()
    except asyncio.CancelledError:
        kill_tree(process)
        raise
    output = clip("".join(chunks).rstrip())
    if timed_out:
        return ToolResult(f"{output}\n\n[Stopped after {timeout} seconds.]".strip(), True, {"exit_code": None})
    code = process.returncode
    if code != 0:
        output = f"{output}\n\n[Exit code {code}]".strip()
    return ToolResult(output or "(no output)", code != 0, {"exit_code": code})


_JOBS: dict[int, dict[str, Any]] = {}  # background jobs of this run of Jarvis, by pid


async def _job(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
    job = _JOBS.get(int(arguments["id"]))
    if job is None:
        known = ", ".join(str(pid) for pid in _JOBS) or "none"
        return ToolResult(f"There is no background job {arguments['id']} in this run of Jarvis. Jobs: {known}.", True)
    process = job["process"]
    if arguments.get("stop") and process.returncode is None:
        kill_tree(process)
        try:
            await asyncio.wait_for(process.wait(), 5)
        except asyncio.TimeoutError:
            pass
    try:
        with open(job["log"], "rb") as handle:
            handle.seek(job["read"])
            data = handle.read()
    except OSError as exc:
        return ToolResult(f"Cannot read the output of job {arguments['id']}: {exc.strerror or exc}", True)
    job["read"] += len(data)
    code = process.returncode
    state = "is still running" if code is None else ("was stopped" if arguments.get("stop") else f"exited with code {code}")
    output = clip(data.decode("utf-8", "replace").rstrip()) or "(no new output)"
    return ToolResult(f"Job {arguments['id']} {state}.\n{output}", meta={"pid": process.pid, "exit_code": code})


# --- web ---------------------------------------------------------------------

class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "template"}
    _BREAK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "pre"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in self._BREAK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def _is_public(host: str) -> bool:
    """False for addresses on this machine or network, which a web page must not make Jarvis fetch."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return True  # let the request fail with a normal DNS error
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if address.is_private or address.is_loopback or address.is_link_local or address.is_reserved:
            return False
    return True


@dataclass(slots=True)
class WebConfig:
    """Optional web back ends. Empty means the built-in search and fetch."""

    searxng_url: str = ""
    firecrawl_url: str = ""
    firecrawl_key: str = ""
    tavily_key: str = ""

    @classmethod
    def load(cls, section: dict[str, Any] | None = None) -> WebConfig:
        section = section or {}
        key = os.environ.get("FIRECRAWL_API_KEY") or str(section.get("firecrawl_api_key") or "")
        url = os.environ.get("FIRECRAWL_URL") or str(section.get("firecrawl_url") or "")
        return cls(
            searxng_url=(os.environ.get("SEARXNG_URL") or str(section.get("searxng_url") or "")).rstrip("/"),
            firecrawl_url=(url or ("https://api.firecrawl.dev" if key else "")).rstrip("/"),
            firecrawl_key=key,
            tavily_key=os.environ.get("TAVILY_API_KEY") or str(section.get("tavily_api_key") or ""),
        )

    def firecrawl_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.firecrawl_key}"} if self.firecrawl_key else {}


def _format_results(rows: list[tuple[str, str, str]]) -> str:
    return "\n\n".join(f"{i}. {title}\n   {url}\n   {body}" for i, (title, url, body) in enumerate(rows, 1))


async def _firecrawl_scrape(url: str, web: WebConfig) -> str | None:
    """The page as Markdown from Firecrawl, or None so the caller can fetch it directly."""
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(f"{web.firecrawl_url}/v1/scrape", headers=web.firecrawl_headers(),
                                         json={"url": url, "formats": ["markdown"]})
        if response.status_code >= 400:
            return None
        data = response.json().get("data") or {}
    except (httpx.HTTPError, ValueError):
        return None
    markdown = data.get("markdown")
    if not isinstance(markdown, str) or not markdown.strip():
        return None
    title = (data.get("metadata") or {}).get("title")
    return f"# {title}\n\n{markdown}" if title else markdown


async def _web_fetch(arguments: dict[str, Any], context: ToolContext, web: WebConfig) -> ToolResult:
    url = arguments["url"]
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return ToolResult("Only http and https URLs can be fetched.", True)
    if not await asyncio.to_thread(_is_public, parsed.hostname):
        return ToolResult("That address is on this machine or the local network. Use bash with curl if you mean it.", True)
    if web.firecrawl_url:
        markdown = await _firecrawl_scrape(url, web)
        if markdown:
            return ToolResult(clip(markdown, 30_000), meta={"url": url, "via": "firecrawl"})
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=20, max_redirects=5,
                                     headers={"User-Agent": "Mozilla/5.0 (compatible; Jarvis)"}) as client:
            response = await client.get(url)
    except httpx.HTTPError as exc:
        return ToolResult(f"The page could not be fetched: {exc.__class__.__name__}", True)
    if response.status_code >= 400:
        return ToolResult(f"The server answered {response.status_code}.", True)
    kind = response.headers.get("content-type", "")
    if "html" in kind:
        parser = _TextExtractor()
        parser.feed(response.text)
        text = re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", html.unescape("".join(parser.parts)))).strip()
        text = f"# {parser.title.strip()}\n\n{text}" if parser.title.strip() else text
    elif kind.startswith("text/") or "json" in kind or "xml" in kind:
        text = response.text
    else:
        return ToolResult(f"The page is {kind or 'an unknown type'}, not text.", True)
    return ToolResult(clip(text, 30_000) or "(empty page)", meta={"url": str(response.url)})


async def _search_searxng(query: str, count: int, web: WebConfig) -> ToolResult:
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(f"{web.searxng_url}/search", params={"q": query, "format": "json"})
    except httpx.HTTPError:
        return ToolResult(f"Cannot reach SearXNG at {web.searxng_url}.", True)
    if response.status_code == 403:
        return ToolResult("SearXNG refused the JSON format. Add `json` to search.formats in its settings.yml.", True)
    if response.status_code >= 400:
        return ToolResult(f"SearXNG answered {response.status_code}.", True)
    try:
        rows = response.json().get("results") or []
    except ValueError:
        return ToolResult("SearXNG sent an answer that is not JSON.", True)
    found = [(str(r.get("title", "")), str(r.get("url", "")), str(r.get("content", ""))) for r in rows[:count]]
    return ToolResult(_format_results(found) if found else "No results.", meta={"via": "searxng"})


async def _search_tavily(query: str, count: int, web: WebConfig) -> ToolResult:
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            # "basic" costs one credit for each search.
            response = await client.post(_TAVILY_URL, headers={"Authorization": f"Bearer {web.tavily_key}"},
                                         json={"query": query, "max_results": count, "search_depth": "basic"})
        if response.status_code >= 400:
            return ToolResult(_TAVILY_ERRORS.get(response.status_code, f"Tavily answered {response.status_code}."), True)
        rows = response.json().get("results") or []
        found = [(str(r.get("title", "")), str(r.get("url", "")), str(r.get("content", ""))) for r in rows]
    except httpx.HTTPError:
        return ToolResult("Tavily could not be reached.", True)
    except (ValueError, AttributeError):
        return ToolResult("Tavily sent an answer that Jarvis cannot read.", True)
    return ToolResult(_format_results(found) if found else "No results.", meta={"via": "tavily"})


async def _search_firecrawl(query: str, count: int, web: WebConfig) -> ToolResult | None:
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(f"{web.firecrawl_url}/v1/search", headers=web.firecrawl_headers(),
                                         json={"query": query, "limit": count})
        if response.status_code >= 400:
            return None
        rows = response.json().get("data") or []
    except (httpx.HTTPError, ValueError):
        return None
    if isinstance(rows, dict):
        rows = rows.get("web") or []
    found = [(str(r.get("title", "")), str(r.get("url", "")), str(r.get("description", ""))) for r in rows if isinstance(r, dict)]
    return ToolResult(_format_results(found) if found else "No results.", meta={"via": "firecrawl"})


async def _web_search(arguments: dict[str, Any], context: ToolContext, web: WebConfig) -> ToolResult:
    query = arguments["query"]
    count = min(max(int(arguments.get("max_results") or 6), 1), 10)
    if web.searxng_url:
        return await _search_searxng(query, count, web)
    if web.tavily_key:
        result = await _search_tavily(query, count, web)
        if not result.is_error:
            return result
        # Another search still answers, but the user must see that the key does not work.
        other = await _web_search(arguments, context, replace(web, tavily_key=""))
        other.output = f"{result.output} Jarvis used another search instead.\n\n{other.output}"
        return other
    if web.firecrawl_url:
        result = await _search_firecrawl(query, count, web)
        if result is not None:
            return result
    try:
        from ddgs import DDGS
    except ImportError:
        return ToolResult("Web search needs a back end: set SEARXNG_URL, or install ddgs (pip install ddgs).", True)

    def built_in() -> list[dict[str, Any]]:
        started = time.monotonic()
        for left in range(_SEARCH_TRIES - 1, -1, -1):
            try:
                return list(DDGS().text(query, max_results=count))
            except Exception:  # the engines often send nothing the first time, and each try picks them in a new order
                if not left or time.monotonic() - started > _SEARCH_RETRY_SECONDS:
                    raise
        return []

    try:
        rows = await asyncio.wait_for(asyncio.to_thread(built_in), 25)
    except asyncio.TimeoutError:
        return ToolResult("The search took too long. Try again.", True)
    except Exception as exc:  # the search library raises many types
        return ToolResult(f"The search failed: {exc}", True)
    found = [(str(r.get("title", "")), str(r.get("href", "")), str(r.get("body", ""))) for r in rows]
    return ToolResult(_format_results(found) if found else "No results.")


def core_tools(web: WebConfig | None = None) -> list[Tool]:
    """File, shell and web tools. Providers that run their own tools have their own versions."""
    string = {"type": "string"}
    from .file_tools import file_tools  # these modules import this one, so they load here
    from .search_tools import search_tools
    web = web or WebConfig.load()

    async def web_search(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return await _web_search(arguments, context, web)

    async def web_fetch(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return await _web_fetch(arguments, context, web)

    return [
        *file_tools(),
        *search_tools(),
        Tool("bash", "Run a shell command in the working folder and return its output. Use it to run programs; "
             f"read, search and edit files with the file tools. The shell is {shell_name()}.",
             schema({"command": string, "description": {**string, "description": "What it does, in a few words"},
                     "timeout": {"type": "integer", "description": "Seconds, default 120, at most 600"},
                     "background": {"type": "boolean", "description": "For a server or watcher; check it with job"}},
                    ["command"]), "exec", _bash),
        Tool("job", "Show the new output of a background command, or stop it.",
             schema({"id": {"type": "integer"}, "stop": {"type": "boolean"}}, ["id"]),
             "safe", _job, risk_for=lambda arguments, context: "edit" if arguments.get("stop") else "safe"),
        Tool("web_search", "Search the web. Returns titles, links and short excerpts.",
             schema({"query": string, "max_results": {"type": "integer"}}, ["query"]), "safe", web_search),
        Tool("web_fetch", "Fetch a web page and return its text.", schema({"url": string}, ["url"]), "safe", web_fetch),
    ]
