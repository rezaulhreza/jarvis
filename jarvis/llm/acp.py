"""Any agent that speaks the Agent Client Protocol (ACP), over stdio.

The agent runs as a child process and talks JSON-RPC 2.0, one message per line on stdin and
stdout. It holds its own sign-in and model settings and runs its own tools. Jarvis shows those
tools as provider tool calls, and the agent's permission requests come to ``request.approve``.
Jarvis's shared tools reach the agent through ``tool_host.py``.

Specification: https://agentclientprotocol.com/protocol/overview
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import weakref
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from ..runtime.tools import ToolContext, change_risk, changed_paths, child_env, find_program, own_group, stop_process
from . import types as ev
from .base import Provider
from .convert import images, picture, transcript, user_text
from .names import model_name
from .tool_host import MCP_SERVER, ToolHost, no_proxy
from .types import Approval, Event, ModelInfo, ProviderError, Request, Status

PROTOCOL_VERSION = 1
_VERSION = "1.0.0"
_READ_LIMIT = 16 * 1024 * 1024  # one line can carry a whole file diff
_AUTH_REQUIRED = -32000
_METHOD_NOT_FOUND = -32601
# ToolKind -> Jarvis risk. Edits inside the working folder run in auto mode (see _change); a delete, a command, "other"
# or no kind asks first.
_RISK = {"read": "safe", "search": "safe", "think": "safe", "fetch": "safe",
         "edit": "edit", "move": "edit", "delete": "exec", "execute": "exec", "other": "connector"}
_STOP = {"end_turn": "end", "max_tokens": "max_tokens", "refusal": "refusal"}
_PLAN_MARKS = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}
_LIST_SECONDS = 20
_MODEL_LINE = re.compile(r"[\w.-]+/[\w./:@\[\]-]+")  # upstream/model; other lines of a list command are logs
_ERROR_WORDS = re.compile(r"error|unknown|invalid|not found|failed|denied|exception", re.IGNORECASE)
# A desktop app does not get the shell's PATH, so the usual install folders are checked too.
_FOLDERS = ("~/.local/bin", "/opt/homebrew/bin", "/usr/local/bin", "~/.opencode/bin")
# One agent boots at a time, until it answers initialize. Each OpenCode process boots a server on one
# shared database, and two boots at the same moment (a first turn and its title) fail: "database is locked".
_BOOT_SECONDS = 15  # an agent that hangs at start holds up the next one no longer than this
_BOOTS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Future] = weakref.WeakKeyDictionary()


def command_of(provider: Provider) -> list[str]:
    """The agent's start command: ``acp`` in settings, else the preset's."""
    configured = provider.config.get("acp")
    if isinstance(configured, list) and configured and all(isinstance(part, str) for part in configured):
        return list(configured)
    if isinstance(configured, str) and configured.strip():
        return configured.split()
    return list(provider.spec.command)


class _Agent:
    """One ACP agent process and its JSON-RPC line stream."""

    def __init__(self, command: list[str], cwd: str | None):
        self._command = command
        self._cwd = cwd
        self._process: asyncio.subprocess.Process | None = None
        self._next_id = 0
        self._stderr: deque[str] = deque(maxlen=20)
        self._errors: deque[str] = deque(maxlen=3)  # lines that name an error, which a long usage text can push out
        self._stderr_task: asyncio.Task | None = None
        self.started = False  # True once the agent answered initialize

    async def start(self) -> None:
        executable = find_program(self._command[0], _FOLDERS) or self._command[0]
        try:
            self._process = await asyncio.create_subprocess_exec(
                executable, *self._command[1:], cwd=self._cwd or None, limit=_READ_LIMIT,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                env=child_env(no_proxy()), **own_group())
        except (OSError, NotImplementedError) as exc:
            raise ProviderError("not_installed", f"The agent could not start: {exc}",
                                f"Check that `{self._command[0]}` is installed, or change the acp command in settings.") from exc
        self._stderr_task = asyncio.create_task(self._drain_stderr())

    async def open(self) -> dict[str, Any]:
        """Start the agent and answer initialize, after any other agent that is still booting."""
        loop = asyncio.get_running_loop()
        while (booting := _BOOTS.get(loop)) is not None and not booting.done():
            await asyncio.wait({booting}, timeout=_BOOT_SECONDS)
            if not booting.done():
                break
        mine = _BOOTS[loop] = loop.create_future()
        try:
            await self.start()
            init = await self.call("initialize", _initialize_params())
        finally:
            if not mine.done():
                mine.set_result(None)
        self.started = True
        return init

    async def _drain_stderr(self) -> None:
        """Agents write logs to stderr. The last lines go into the error when the agent stops."""
        assert self._process and self._process.stderr
        try:
            async for line in self._process.stderr:
                text = line.decode(errors="replace").strip()
                if text:
                    self._stderr.append(text)
                    if _ERROR_WORDS.search(text):
                        self._errors.append(text)
        except (Exception, asyncio.CancelledError):  # the process is gone
            pass

    def stopped(self) -> ProviderError:
        tail = " ".join(list(self._errors or self._stderr)[-3:])[-400:]
        # Before initialize is answered, the command is not a working ACP agent: trying again does not help.
        return ProviderError("network" if self.started else "not_installed", f"The agent stopped{': ' + tail if tail else '.'}",
                             f"Run `{' '.join(self._command)}` in a terminal to see why. "
                             "An older version of the agent may need another flag.")

    async def send(self, message: dict[str, Any]) -> None:
        assert self._process and self._process.stdin
        try:
            self._process.stdin.write((json.dumps({"jsonrpc": "2.0", **message}) + "\n").encode())
            await self._process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise self.stopped() from exc

    async def request(self, method: str, params: dict[str, Any]) -> int:
        self._next_id += 1
        await self.send({"id": self._next_id, "method": method, "params": params})
        return self._next_id

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        await self.send({"method": method, "params": params})

    async def read(self) -> dict[str, Any]:
        assert self._process and self._process.stdout
        while True:
            try:
                line = await self._process.stdout.readline()
            except ValueError as exc:  # a line longer than the limit
                raise ProviderError("bad_output", "The agent sent a message that is too large.") from exc
            if not line:
                await asyncio.sleep(0.05)  # let the last stderr lines arrive
                raise self.stopped()
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue  # agents may print other lines; only JSON-RPC counts
            if isinstance(message, dict):
                return message

    async def call(self, method: str, params: dict[str, Any], on_message=None) -> dict[str, Any]:
        """Send a request and wait for its answer. ``on_message`` sees what arrives in between."""
        request_id = await self.request(method, params)
        while True:
            message = await self.read()
            if message.get("id") == request_id and "method" not in message:
                if "error" in message:
                    raise rpc_error(message["error"])
                return message.get("result") or {}
            if on_message is not None:
                await on_message(message)
            elif "method" in message and "id" in message:
                await self.send(_unsupported(message))

    async def close(self) -> None:
        try:
            if self._process is not None:
                await stop_process(self._process)
        finally:
            if self._stderr_task:
                self._stderr_task.cancel()


async def _session_models(command: list[str]) -> tuple[list[ModelInfo], str]:
    """Open a session only to read its models, then delete it when the agent can. No prompt is sent."""
    with tempfile.TemporaryDirectory(prefix="jarvis-acp-", ignore_cleanup_errors=True) as folder:
        agent = _Agent(command, folder)
        try:
            init = await agent.open()
            result = await agent.call("session/new", {"cwd": folder, "mcpServers": []})
            offered = _models_of(result)
            sessions = (init.get("agentCapabilities") or {}).get("sessionCapabilities") or {}
            if "delete" in sessions and result.get("sessionId"):
                try:
                    await asyncio.wait_for(agent.call("session/delete", {"sessionId": result["sessionId"]}), 5)
                except (ProviderError, asyncio.TimeoutError):
                    pass  # the list is read; an empty session left behind does no harm
            return offered.models, offered.current
        finally:
            await agent.close()


async def _listed_models(command: tuple[str, ...]) -> list[ModelInfo]:
    """The models from the agent's own list command: one ``upstream/model`` id on each line."""
    executable = find_program(command[0], _FOLDERS) or command[0]
    try:
        process = await asyncio.create_subprocess_exec(
            executable, *command[1:], stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, **own_group())
    except (OSError, NotImplementedError):
        return []
    try:
        output, _ = await asyncio.wait_for(process.communicate(), _LIST_SECONDS)
    except asyncio.TimeoutError:
        return []
    finally:  # after an answer, an error, a timeout or a cancel
        await stop_process(process, grace=0)
    if process.returncode:
        return []
    return [ModelInfo(line.strip()) for line in output.decode(errors="replace").splitlines()
            if _MODEL_LINE.fullmatch(line.strip())]


@dataclass(slots=True)
class _Models:
    """The models of a session. ``option`` is the config option that sets one; without it,
    ``settable`` means the older ``session/set_model``."""

    models: list[ModelInfo]
    current: str = ""
    option: str = ""
    settable: bool = False

    def name(self, model_id: str) -> str:
        """The agent's own name for a model, or an empty string."""
        return next((item.label for item in self.models if item.id == model_id), "")


def _models_of(result: Any) -> _Models:
    """The models in a session answer: the ``model`` config option, else the older ``models`` field."""
    result = result if isinstance(result, dict) else {}
    for option in result.get("configOptions") or []:
        if not isinstance(option, dict) or "model" not in (option.get("category"), option.get("id")):
            continue
        rows = []
        for entry in option.get("options") or []:
            if isinstance(entry, dict):  # an entry is a choice or a group of choices
                rows += entry.get("options") or [] if "group" in entry else [entry]
        models = [ModelInfo(str(row["value"]), str(row.get("name") or "")) for row in rows
                  if isinstance(row, dict) and row.get("value")]
        return _Models(models, str(option.get("currentValue") or ""), str(option.get("id") or ""), bool(models))
    older = result.get("models")
    if not isinstance(older, dict):
        return _Models([])
    models = [ModelInfo(str(row["modelId"]), str(row.get("name") or ""))
              for row in older.get("availableModels") or [] if isinstance(row, dict) and row.get("modelId")]
    return _Models(models, str(older.get("currentModelId") or ""), settable=bool(models))


def _initialize_params() -> dict[str, Any]:
    return {
        "protocolVersion": PROTOCOL_VERSION,
        # Jarvis offers no file or terminal methods: the agent uses its own. It shows an agent's questions (form
        # elicitation) in its own question card.
        "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False,
                               "elicitation": {"form": {}}},
        "clientInfo": {"name": "jarvis", "title": "Jarvis", "version": _VERSION},
    }


class AcpProvider(Provider):
    runs_tools = True

    @property
    def command(self) -> list[str]:
        return command_of(self)

    async def status(self) -> Status:
        command = self.command
        if not command:
            return Status(False, "No command", f"Set one with: jarvis config set {self.id} acp \"<command>\"")
        if find_program(command[0], _FOLDERS) is None:
            return Status(False, f"{command[0]} not found", self.spec.help or f"Install {command[0]}")
        return Status(True, "Installed")

    async def list_models(self) -> list[ModelInfo]:
        """The agent's own choice, then the models it offers. An agent that is not installed, needs a
        sign-in or reports no models still gets the first entry."""
        found, current = await self._offered()
        names = {item.id: item.name for item in found}
        chosen = names.get(current) or (model_name(current) if current else "")
        label = f"The agent's own choice ({chosen})" if chosen else "The agent's own choice"
        return [ModelInfo("default", label, default=True, current=chosen)] + [m for m in found if m.id != "default"]

    async def default_model(self) -> str | None:
        return str(self.config.get("model") or "default")  # no list is needed, so no agent starts

    async def _offered(self) -> tuple[list[ModelInfo], str]:
        command = self.command
        if not command or find_program(command[0], _FOLDERS) is None:
            return [], ""
        found: list[ModelInfo] = []
        current = ""
        try:
            found, current = await asyncio.wait_for(_session_models(command), _LIST_SECONDS)
        except (ProviderError, asyncio.TimeoutError):
            pass
        listing = self.spec.models_command
        # Only for the preset's own program: a user's acp command may be another agent.
        if not found and listing and self.spec.command and command[0] == self.spec.command[0]:
            found = await _listed_models(listing)
        return found, current

    async def stream(self, request: Request) -> AsyncIterator[Event]:
        command = self.command
        if not command:
            raise ProviderError("not_found", f"{self.spec.label} has no start command.",
                                f"Set one with: jarvis config set {self.id} acp \"<command>\"")
        agent = _Agent(command, request.cwd or None)
        turn = _Turn(agent, request)
        try:
            async for event in turn.run():
                yield event
        finally:
            await asyncio.shield(turn.finish())


class _Turn:
    """One prompt: the session setup, the stream of updates and the cleanup."""

    def __init__(self, agent: _Agent, request: Request):
        self.agent = agent
        self.request = request
        self.session_id: str | None = None
        self.prompt_id: int | None = None
        self.done = False
        self.pending_permission: Any = None  # the id of a permission request not answered yet
        self.pending_question: Any = None  # the id of an agent's question not answered yet
        self.tools: dict[str, dict[str, Any]] = {}  # toolCallId -> {"name", "kind", "text", "done"}
        self.plan = ""
        self.usage: dict[str, Any] | None = None
        self.models = _Models([])
        self.reported = ""  # the model id sent to Jarvis last
        self.host = ToolHost(request.extra_tools, request.cwd, request.approve) if request.extra_tools and not request.plain else None

    async def run(self) -> AsyncIterator[Event]:
        request = self.request
        cwd = os.path.abspath(request.cwd or os.getcwd())
        init = await self.agent.open()
        capabilities = init.get("agentCapabilities") or {}
        servers = []
        if self.host:
            await self.host.start()
            servers = [self.host.acp_server(bool((capabilities.get("mcpCapabilities") or {}).get("http")))]
        previous = request.state.get("session_id")
        seen = int(request.state.get("seen", 0)) if previous else 0
        picked = "" if request.model == "default" else request.model
        if previous and picked != request.state.get("model", ""):
            previous, seen = None, 0  # the old session keeps its model, and the agent's own choice cannot be set back
        if previous and capabilities.get("loadSession"):
            try:
                # The agent replays the chat as updates before it answers. Jarvis has it already.
                loaded = await self.agent.call(
                    "session/load", {"sessionId": previous, "cwd": cwd, "mcpServers": servers}, self._ignore)
                self.session_id = previous
                self.models = _models_of(loaded)
            except ProviderError as exc:
                if exc.kind == "signed_out":
                    _auth_hint(exc, init)
                    raise
                seen = 0  # the session is gone: start again and send the history as text
        elif previous:
            seen = 0
        created = self.session_id is None
        if created:
            try:
                result = await self.agent.call("session/new", {"cwd": cwd, "mcpServers": servers}, self._ignore)
            except ProviderError as exc:
                if exc.kind == "signed_out":
                    _auth_hint(exc, init)
                raise
            self.session_id = str(result.get("sessionId") or "")
            if not self.session_id:
                raise ProviderError("bad_output", "The agent did not start a session.")
            self.models = _models_of(result)
        applied = picked
        if picked and created:  # a loaded session has its model already
            warning = await self._pick(picked)
            if warning:
                applied = ""
                yield ev.notice(warning, "warning")
        kept = {"model": applied} if applied or request.state.get("model") else {}
        yield ev.state({"session_id": self.session_id, "seen": len(request.messages), **kept})
        for event in self._report():
            yield event

        prompt = _prompt(request, seen, bool((capabilities.get("promptCapabilities") or {}).get("image")))
        self.prompt_id = await self.agent.request("session/prompt", {"sessionId": self.session_id, "prompt": prompt})
        while True:
            message = await (self.host.next(self.agent.read) if self.host else self.agent.read())
            if isinstance(message, Event):
                yield message
                continue
            if "method" not in message:
                if message.get("id") != self.prompt_id:
                    continue
                if "error" in message:
                    self.done = True  # the prompt is answered: nothing to cancel
                    error = rpc_error(message["error"])
                    if error.kind == "signed_out":
                        _auth_hint(error, init)
                    raise error
                self.done = True
                for event in self._close_tools():
                    yield event
                if self.usage:
                    size = self.usage.get("size")
                    yield ev.usage(int(self.usage["used"]), context_window=size if isinstance(size, int) else None)
                yield ev.state({"session_id": self.session_id, "seen": len(request.messages) + 1, **kept})
                reason = str((message.get("result") or {}).get("stopReason") or "end_turn")
                if reason == "max_turn_requests":
                    yield ev.notice("The agent reached its step limit for one turn. Send 'continue'.", "warning")
                elif reason == "cancelled":
                    yield ev.notice("The agent stopped the turn.", "warning")
                yield ev.stop(_STOP.get(reason, "end"))
                return
            if "id" in message:
                if message.get("method") == "elicitation/create":
                    await self.agent.send(await self._elicit(message))
                    continue
                if message.get("method") != "session/request_permission":
                    await self.agent.send(_unsupported(message))
                    continue
                call = (message.get("params") or {}).get("toolCall") or {}
                tool_id = str(call.get("toolCallId") or f"acp_{message['id']}")
                for event in self._announce({**call, "toolCallId": tool_id}):
                    yield event  # the call shows before the question about it
                await self.agent.send(await self._permission(message, tool_id))
                continue
            if message.get("method") == "session/update":
                for event in self._update((message.get("params") or {}).get("update") or {}):
                    yield event

    # --- the model -----------------------------------------------------------

    async def _pick(self, model_id: str) -> str:
        """Set the session's model. Returns a warning when the agent keeps its own choice instead."""
        offered = self.models
        if not offered.settable or all(item.id != model_id for item in offered.models):
            return f"The agent does not offer the model {model_id}. It uses its own choice."
        try:
            if offered.option:
                result = await self.agent.call("session/set_config_option", {
                    "sessionId": self.session_id, "configId": offered.option, "value": model_id}, self._ignore)
            else:
                result = await self.agent.call(
                    "session/set_model", {"sessionId": self.session_id, "modelId": model_id}, self._ignore)
        except ProviderError as exc:
            return f"{exc.message} The agent uses its own choice, not {model_id}."
        answered = _models_of(result)
        if answered.models:
            self.models = answered
        else:
            offered.current = model_id
        return ""

    def _report(self) -> list[Event]:
        current = self.models.current
        if not current or current == self.reported:
            return []
        self.reported = current
        return [ev.model(current, self.models.name(current))]

    async def _ignore(self, message: dict[str, Any]) -> None:
        """Messages during setup: replayed history is dropped, requests are refused."""
        if "method" in message and "id" in message:
            await self.agent.send(_unsupported(message))

    # --- updates -------------------------------------------------------------

    def _update(self, update: dict[str, Any]) -> list[Event]:
        kind = update.get("sessionUpdate")
        if kind == "agent_message_chunk":
            text = _content_text(update.get("content"))
            return [ev.text_delta(text)] if text else []
        if kind == "agent_thought_chunk":
            text = _content_text(update.get("content"))
            return [ev.thinking_delta(text)] if text else []
        if kind == "tool_call":
            return self._tool(update)
        if kind == "tool_call_update":
            return self._tool(update)
        if kind == "plan":
            return self._plan(update.get("entries") or [])
        if kind == "usage_update":
            # Tokens in the context now. Jarvis adds usage events up, so only the last one is sent, at the end.
            if isinstance(update.get("used"), int):
                self.usage = update
            return []
        if kind == "config_option_update":  # the agent may change its model during a turn
            changed = _models_of(update)
            if changed.current:
                self.models = changed
            return self._report()
        # user_message_chunk, available_commands_update, current_mode_update,
        # session_info_update, and kinds added later: nothing to show.
        return []

    def _tool(self, update: dict[str, Any]) -> list[Event]:
        tool_id = str(update.get("toolCallId") or "")
        if not tool_id:
            return []
        events = self._announce(update)
        tool = self.tools[tool_id]
        tool["paths"].update(_named_files(update))
        if tool["done"]:
            return events
        if update.get("kind"):
            tool["kind"] = update["kind"]
        pictures = _tool_images(update)
        if pictures:
            tool["images"] = pictures
        text = _tool_text(update)
        if text is not None and text != tool["text"]:
            if text.startswith(tool["text"]):
                events.append(ev.tool_output_delta(tool_id, text[len(tool["text"]):]))
            tool["text"] = text
        status = update.get("status")
        if status in ("completed", "failed"):
            tool["done"] = True
            if tool["own"] and self.host:
                self.host.forget(tool_id)
            output = tool["text"]
            if not output and update.get("rawOutput") is not None:
                output = _short_json(update["rawOutput"])
            events.append(ev.tool_result(tool_id, output, status == "failed", origin="provider", images=tool["images"]))
        return events

    def _announce(self, update: dict[str, Any]) -> list[Event]:
        """tool.start and tool.call the first time a tool call is seen, from any message."""
        tool_id = str(update.get("toolCallId") or "")
        if tool_id in self.tools:
            return []
        # The tool's own name when the agent sends one (stable, so "always allow" can match it), else its title.
        title = str(update.get("title") or "")
        name = str(update.get("name") or title or update.get("kind") or "tool")[:120]
        own = self._own_tool(name, update.get("kind"))
        raw = update.get("rawInput")
        arguments = raw if isinstance(raw, dict) else ({} if raw is None else {"input": raw})
        locations = [item.get("path") for item in update.get("locations") or [] if isinstance(item, dict) and item.get("path")]
        if locations and "path" not in arguments:
            arguments = {**arguments, "paths": locations}
        if own and self.host:
            name = own
            self.host.announce(own, arguments, tool_id)
        self.tools[tool_id] = {"name": name, "kind": update.get("kind") or "other", "text": "", "done": False, "images": [],
                               "own": bool(own), "paths": set(_named_files(update))}
        return [ev.tool_start(tool_id, name, "provider"),
                ev.tool_call(tool_id, name, arguments, origin="provider", kind=update.get("kind") or "other",
                             title=title)]

    def _own_tool(self, name: str, kind: Any) -> str | None:
        """The shared Jarvis tool a call is for. A command or a file change never is one, whatever its title says."""
        return self.host.own_name(name) if self.host and _RISK.get(str(kind)) not in ("exec", "edit") else None

    def _close_tools(self) -> list[Event]:
        events = []
        for tool_id, tool in self.tools.items():
            if not tool["done"]:
                tool["done"] = True
                events.append(ev.tool_result(tool_id, tool["text"] or "The agent gave no result.", False, origin="provider",
                                             images=tool["images"]))
        return events

    def _plan(self, entries: list[Any]) -> list[Event]:
        lines = [f"{_PLAN_MARKS.get(str(entry.get('status')), '[ ]')} {entry.get('content', '')}"
                 for entry in entries if isinstance(entry, dict)]
        text = "\n".join(lines)
        if not text or text == self.plan:
            return []
        self.plan = text
        return [ev.notice(f"Plan:\n{text}")]

    # --- requests from the agent ---------------------------------------------

    async def _permission(self, message: dict[str, Any], tool_id: str) -> dict[str, Any]:
        """Ask Jarvis about a session/request_permission and pick the matching option."""
        params = message.get("params") or {}
        options = [option for option in params.get("options") or [] if isinstance(option, dict)]
        call = params.get("toolCall") or {}
        tool = self.tools[tool_id]
        kind = call.get("kind") or tool["kind"]
        if tool["own"] and self._own_tool(f"{MCP_SERVER}_{tool['name']}", kind):  # the host asks when the call arrives
            choice = _option(options, True)
            if choice is not None:
                return {"id": message["id"], "result": {"outcome": {"outcome": "selected", "optionId": choice}}}
        raw = call.get("rawInput")
        arguments = raw if isinstance(raw, dict) else {}
        risk = _RISK.get(str(kind), "exec")
        if risk == "edit":
            tool["paths"].update(_named_files(call))
            arguments, risk = _change(arguments, sorted(tool["paths"]), str(kind), self.request.cwd)
        approval = Approval(tool_id, tool["name"], arguments, risk, str(call.get("title") or ""))
        self.pending_permission = message["id"]
        allowed = self.request.approve is not None and await self.request.approve(approval)
        self.pending_permission = None
        choice = _option(options, allowed)
        if choice is None:
            return {"id": message["id"], "result": {"outcome": {"outcome": "cancelled"}}}
        return {"id": message["id"], "result": {"outcome": {"outcome": "selected", "optionId": choice}}}

    async def _elicit(self, message: dict[str, Any]) -> dict[str, Any]:
        """An agent's question (ACP form elicitation), asked field by field in Jarvis's question card."""
        params = message.get("params") or {}
        fields = _form_fields(params.get("requestedSchema"))
        if params.get("mode", "form") != "form" or not fields or self.request.ask is None:
            return {"id": message["id"], "result": {"action": "decline"}}
        intro = str(params.get("message") or "").strip()
        content: dict[str, Any] = {}
        self.pending_question = message["id"]
        try:
            for number, field in enumerate(fields):
                # The form's message leads the first question. A field named only by its key adds nothing.
                own = field.question if field.question not in (intro, field.key) else ""
                question = "\n\n".join(part for part in (intro if number == 0 else "", own) if part) or field.key
                answer = (await self.request.ask(question, [title for title, _ in field.options], field.multiple)).strip()
                if not answer:
                    if field.required:
                        return {"id": message["id"], "result": {"action": "cancel"}}
                    continue
                content.update(field.answer(answer))
        finally:
            self.pending_question = None
        return {"id": message["id"], "result": {"action": "accept", "content": content}}

    async def finish(self) -> None:
        """A stopped turn cancels the prompt. Then the process ends."""
        try:
            if self.host:  # first: after Stop, no shared tool may work on while the agent ends
                await self.host.close()
            if not self.done and self.session_id and self.prompt_id is not None:
                if self.pending_permission is not None:
                    await asyncio.wait_for(self.agent.send(
                        {"id": self.pending_permission, "result": {"outcome": {"outcome": "cancelled"}}}), 2)
                if self.pending_question is not None:
                    await asyncio.wait_for(self.agent.send(
                        {"id": self.pending_question, "result": {"action": "cancel"}}), 2)
                await asyncio.wait_for(self.agent.notify("session/cancel", {"sessionId": self.session_id}), 2)
                await asyncio.wait_for(self._drain_until_answer(), 3)
        except (Exception, asyncio.CancelledError):  # best effort: the process may be gone
            pass
        await self.agent.close()

    async def _drain_until_answer(self) -> None:
        while True:
            message = await self.agent.read()
            if "method" not in message and message.get("id") == self.prompt_id:
                return
            if "method" in message and "id" in message:
                if message.get("method") == "session/request_permission":
                    await self.agent.send({"id": message["id"], "result": {"outcome": {"outcome": "cancelled"}}})
                elif message.get("method") == "elicitation/create":
                    await self.agent.send({"id": message["id"], "result": {"action": "cancel"}})
                else:
                    await self.agent.send(_unsupported(message))


def _option(options: list[dict[str, Any]], allowed: bool) -> str | None:
    """The option that matches the user's answer. "Always" is Jarvis's choice to keep, so "once" comes first."""
    order = ("allow_once", "allow_always") if allowed else ("reject_once", "reject_always")
    for kind in order:
        for option in options:
            if option.get("kind") == kind and option.get("optionId"):
                return str(option["optionId"])
    return None


@dataclass
class _FormField:
    """One property of an elicitation form, as a question with optional choices."""
    key: str
    kind: str  # string | number | integer | boolean | array
    question: str
    options: list[tuple[str, Any]]  # (title shown, value sent)
    multiple: bool
    required: bool
    other: str | None  # the key that takes a typed answer, when the agent offers one

    def answer(self, text: str) -> dict[str, Any]:
        """The form content for the user's answer."""
        if self.kind == "boolean":
            return {self.key: text.lower() in ("yes", "true", "y")}
        if self.kind in ("number", "integer"):
            try:
                number = float(text)
            except ValueError:
                return {}
            return {self.key: int(number) if self.kind == "integer" else number}
        if not self.options:
            return {self.key: text}
        values = {title: value for title, value in self.options}
        picked = [part.strip() for part in text.split(",")] if self.multiple else [text]
        chosen = [values[part] for part in picked if part in values]
        typed = [part for part in picked if part not in values]
        out: dict[str, Any] = {}
        if chosen:
            out[self.key] = chosen if self.multiple else chosen[0]
        if typed and self.other:
            out[self.other] = ", ".join(typed)
            if not chosen and self.required:  # the choice must still hold a value; the typed answer wins
                out[self.key] = [self.options[0][1]] if self.multiple else self.options[0][1]
        elif typed:
            out.setdefault(self.key, [] if self.multiple else text)
        return out


def _form_fields(schema: Any) -> list[_FormField]:
    """The questions of a ``requestedSchema``. A property named "<key>_custom" is the typed answer of <key>."""
    if not isinstance(schema, dict) or not isinstance(schema.get("properties"), dict):
        return []
    properties = {str(key): value for key, value in schema["properties"].items() if isinstance(value, dict)}
    required = {str(key) for key in schema.get("required") or []}
    fields = []
    for key, prop in properties.items():
        if key.endswith("_custom") and key[:-len("_custom")] in properties:
            continue
        kind = str(prop.get("type") or "string")
        multiple = kind == "array"
        choices = (prop.get("items") or {}).get("anyOf") if multiple else prop.get("oneOf")
        options = [(str(option.get("title") or option.get("const")), option.get("const"))
                   for option in choices or [] if isinstance(option, dict) and "const" in option]
        if not options and isinstance(prop.get("enum"), list):
            options = [(str(value), value) for value in prop["enum"]]
        if kind == "boolean":
            options = [("Yes", True), ("No", False)]
        question = " ".join(str(part) for part in (prop.get("title"), prop.get("description")) if part) or key
        other = f"{key}_custom" if f"{key}_custom" in properties else None
        fields.append(_FormField(key, kind, question, options, multiple, key in required, other))
    return fields


def _unsupported(message: dict[str, Any]) -> dict[str, Any]:
    return {"id": message["id"], "error": {"code": _METHOD_NOT_FOUND,
                                           "message": f"Jarvis does not support {message.get('method')}"}}


def _prompt(request: Request, seen: int, with_images: bool) -> list[dict[str, Any]]:
    last = request.messages[-1]
    earlier = request.messages[seen:-1]
    text = user_text(last)
    if earlier:
        text = (f"<conversation_so_far>\n{transcript(earlier)}\n</conversation_so_far>\n\n"
                f"Continue this conversation. The new message:\n\n{text}")
    if seen == 0 and request.system:
        text = f"<instructions>\n{request.system}\n</instructions>\n\n{text}"
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text or "(no text)"}]
    if with_images:
        blocks += [{"type": "image", "mimeType": p["media_type"], "data": p["data"]} for p in images(last)]
    return blocks


def _content_text(content: Any) -> str:
    if isinstance(content, dict):
        if content.get("type") == "text":
            return str(content.get("text") or "")
        if content.get("type") == "resource_link":
            return str(content.get("uri") or "")
    return ""


def _tool_images(update: dict[str, Any]) -> list[dict[str, str]]:
    """The image content blocks of a tool call: ``{"type": "content", "content": {"type": "image", "data", "mimeType"}}``."""
    found = []
    for item in update.get("content") or []:
        inner = item.get("content") if isinstance(item, dict) and item.get("type") == "content" else None
        if isinstance(inner, dict) and inner.get("type") == "image":
            image = picture(inner.get("mimeType"), inner.get("data"))
            if image:
                found.append(image)
    return found


def _tool_text(update: dict[str, Any]) -> str | None:
    """The text of a tool call's content, or None when the update carries none."""
    content = update.get("content")
    if not isinstance(content, list):
        return None
    parts = []
    for item in content:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "content":
            parts.append(_content_text(item.get("content")))
        elif item.get("type") == "diff":
            parts.append(f"Changed {item.get('path', '')}")
        elif item.get("type") == "terminal":
            parts.append(f"[terminal {item.get('terminalId', '')}]")
    return "\n".join(part for part in parts if part)


def _named_files(update: dict[str, Any]) -> list[str]:
    """The files that the agent names for a tool call: its locations and its diffs."""
    diffs = [item for item in update.get("content") or [] if isinstance(item, dict) and item.get("type") == "diff"]
    return [str(item["path"]) for item in [*(update.get("locations") or []), *diffs]
            if isinstance(item, dict) and item.get("path")]


def _change(arguments: dict[str, Any], files: list[str], kind: str, cwd: str) -> tuple[dict[str, Any], str]:
    """The arguments of a file change with all its files, and its risk. When the agent does not name the files, it asks."""
    shown = {**arguments, "paths": sorted({*files, *changed_paths(arguments)})}
    if not files or (kind == "move" and len(files) < 2):
        return shown, "outside"
    return shown, change_risk(shown, ToolContext(cwd=cwd))


def _short_json(value: Any) -> str:
    if isinstance(value, str):
        return value[:8000]
    try:
        return json.dumps(value, ensure_ascii=False)[:8000]
    except (TypeError, ValueError):
        return str(value)[:8000]


def rpc_error(error: Any) -> ProviderError:
    code = error.get("code") if isinstance(error, dict) else None
    message = str(error.get("message") if isinstance(error, dict) else error) or "The agent failed."
    data = error.get("data") if isinstance(error, dict) else None
    detail = f"{message}: {_short_json(data)[:300]}" if data else message
    lowered = detail.lower()
    if code == _AUTH_REQUIRED or "auth" in lowered and "required" in lowered or "not logged in" in lowered:
        return ProviderError("signed_out", f"The agent needs a sign-in: {detail}", "Sign in with the agent's own command, then try again.")
    if code == _METHOD_NOT_FOUND:
        return ProviderError("bad_request", f"The agent does not support this: {detail}", "Update the agent.")
    if "usage limit" in lowered or "quota" in lowered:
        return ProviderError("quota", f"The agent reported: {detail}", "Wait for the limit to reset, or switch provider with /model.")
    if "rate limit" in lowered or "429" in lowered:
        return ProviderError("rate_limit", f"The agent reported: {detail}", "Try again shortly.")
    if "context" in lowered and ("too long" in lowered or "exceed" in lowered):
        return ProviderError("context", f"The agent reported: {detail}", "Start a new chat.")
    return ProviderError("unknown", f"The agent reported: {detail}")


def _auth_hint(error: ProviderError, init: dict[str, Any]) -> None:
    """Name the agent's sign-in methods in the hint. Jarvis does not run them: they can open a browser."""
    methods = [str(item.get("name") or item.get("id")) for item in init.get("authMethods") or [] if isinstance(item, dict)]
    if methods:
        error.hint = f"Sign in with the agent first ({', '.join(methods)}), then try again."
