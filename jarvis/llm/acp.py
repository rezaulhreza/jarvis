"""Any agent that speaks the Agent Client Protocol (ACP), over stdio.

The agent runs as a child process and talks JSON-RPC 2.0, one message per line on stdin and
stdout. It holds its own sign-in and model settings and runs its own tools. Jarvis shows those
tools as provider tool calls, and the agent's permission requests come to ``request.approve``.

Specification: https://agentclientprotocol.com/protocol/overview
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections import deque
from collections.abc import AsyncIterator
from typing import Any

from ..runtime.tools import find_program, kill_tree, own_group
from . import types as ev
from .base import Provider
from .convert import images, picture, transcript, user_text
from .types import Approval, Event, ModelInfo, ProviderError, Request, Status

PROTOCOL_VERSION = 1
_VERSION = "1.0.0"
_READ_LIMIT = 16 * 1024 * 1024  # one line can carry a whole file diff
_AUTH_REQUIRED = -32000
_METHOD_NOT_FOUND = -32601
# ToolKind -> Jarvis risk. Edits run in auto mode; a delete, a command, "other" or no kind asks first.
_RISK = {"read": "safe", "search": "safe", "think": "safe", "fetch": "safe",
         "edit": "edit", "move": "edit", "delete": "exec", "execute": "exec"}
_STOP = {"end_turn": "end", "max_tokens": "max_tokens", "refusal": "refusal"}
_PLAN_MARKS = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}
_ERROR_WORDS = re.compile(r"error|unknown|invalid|not found|failed|denied|exception", re.IGNORECASE)
# A desktop app does not get the shell's PATH, so the usual install folders are checked too.
_FOLDERS = ("~/.local/bin", "/opt/homebrew/bin", "/usr/local/bin", "~/.opencode/bin")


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
                **own_group())
        except (OSError, NotImplementedError) as exc:
            raise ProviderError("not_installed", f"The agent could not start: {exc}",
                                f"Check that `{self._command[0]}` is installed, or change the acp command in settings.") from exc
        self._stderr_task = asyncio.create_task(self._drain_stderr())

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
        process = self._process
        if process is not None and process.returncode is None:
            if process.stdin:
                try:
                    process.stdin.close()
                except (OSError, RuntimeError):
                    pass
            try:
                await asyncio.wait_for(process.wait(), 2)
            except asyncio.TimeoutError:
                await asyncio.to_thread(kill_tree, process)
                try:
                    await asyncio.wait_for(process.wait(), 2)
                except asyncio.TimeoutError:
                    pass
        if self._stderr_task:
            self._stderr_task.cancel()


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
        # The agent picks its model from its own settings. ACP version 1 has no stable way to set one.
        return [ModelInfo("default", "The agent's own choice", default=True)]

    async def stream(self, request: Request) -> AsyncIterator[Event]:
        command = self.command
        if not command:
            raise ProviderError("not_found", f"{self.spec.label} has no start command.",
                                f"Set one with: jarvis config set {self.id} acp \"<command>\"")
        agent = _Agent(command, request.cwd or None)
        await agent.start()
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
        self.tools: dict[str, dict[str, Any]] = {}  # toolCallId -> {"name", "kind", "text", "done"}
        self.plan = ""
        self.usage: dict[str, Any] | None = None

    async def run(self) -> AsyncIterator[Event]:
        request = self.request
        cwd = os.path.abspath(request.cwd or os.getcwd())
        init = await self.agent.call("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            # Jarvis offers no file or terminal methods: the agent uses its own.
            "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
            "clientInfo": {"name": "jarvis", "title": "Jarvis", "version": _VERSION},
        })
        self.agent.started = True
        capabilities = init.get("agentCapabilities") or {}
        previous = request.state.get("session_id")
        seen = int(request.state.get("seen", 0)) if previous else 0
        if previous and capabilities.get("loadSession"):
            try:
                # The agent replays the chat as updates before it answers. Jarvis has it already.
                await self.agent.call("session/load", {"sessionId": previous, "cwd": cwd, "mcpServers": []},
                                      self._ignore)
                self.session_id = previous
            except ProviderError as exc:
                if exc.kind == "signed_out":
                    _auth_hint(exc, init)
                    raise
                seen = 0  # the session is gone: start again and send the history as text
        elif previous:
            seen = 0
        if self.session_id is None:
            try:
                result = await self.agent.call("session/new", {"cwd": cwd, "mcpServers": []}, self._ignore)
            except ProviderError as exc:
                if exc.kind == "signed_out":
                    _auth_hint(exc, init)
                raise
            self.session_id = str(result.get("sessionId") or "")
            if not self.session_id:
                raise ProviderError("bad_output", "The agent did not start a session.")
        yield ev.state({"session_id": self.session_id, "seen": len(request.messages)})

        prompt = _prompt(request, seen, bool((capabilities.get("promptCapabilities") or {}).get("image")))
        self.prompt_id = await self.agent.request("session/prompt", {"sessionId": self.session_id, "prompt": prompt})
        while True:
            message = await self.agent.read()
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
                yield ev.state({"session_id": self.session_id, "seen": len(request.messages) + 1})
                reason = str((message.get("result") or {}).get("stopReason") or "end_turn")
                if reason == "max_turn_requests":
                    yield ev.notice("The agent reached its step limit for one turn. Send 'continue'.", "warning")
                elif reason == "cancelled":
                    yield ev.notice("The agent stopped the turn.", "warning")
                yield ev.stop(_STOP.get(reason, "end"))
                return
            if "id" in message:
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
        # user_message_chunk, available_commands_update, current_mode_update, config_option_update,
        # session_info_update, and kinds added later: nothing to show.
        return []

    def _tool(self, update: dict[str, Any]) -> list[Event]:
        tool_id = str(update.get("toolCallId") or "")
        if not tool_id:
            return []
        events = self._announce(update)
        tool = self.tools[tool_id]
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
        raw = update.get("rawInput")
        arguments = raw if isinstance(raw, dict) else ({} if raw is None else {"input": raw})
        locations = [item.get("path") for item in update.get("locations") or [] if isinstance(item, dict) and item.get("path")]
        if locations and "path" not in arguments:
            arguments = {**arguments, "paths": locations}
        self.tools[tool_id] = {"name": name, "kind": update.get("kind") or "other", "text": "", "done": False, "images": []}
        return [ev.tool_start(tool_id, name, "provider"),
                ev.tool_call(tool_id, name, arguments, origin="provider", kind=update.get("kind") or "other",
                             title=title)]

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
        raw = call.get("rawInput")
        arguments = raw if isinstance(raw, dict) else {}
        approval = Approval(tool_id, tool["name"], arguments, _RISK.get(str(kind), "exec"), str(call.get("title") or ""))
        self.pending_permission = message["id"]
        allowed = self.request.approve is not None and await self.request.approve(approval)
        self.pending_permission = None
        choice = _option(options, allowed)
        if choice is None:
            return {"id": message["id"], "result": {"outcome": {"outcome": "cancelled"}}}
        return {"id": message["id"], "result": {"outcome": {"outcome": "selected", "optionId": choice}}}

    async def finish(self) -> None:
        """A stopped turn cancels the prompt. Then the process ends."""
        try:
            if not self.done and self.session_id and self.prompt_id is not None:
                if self.pending_permission is not None:
                    await asyncio.wait_for(self.agent.send(
                        {"id": self.pending_permission, "result": {"outcome": {"outcome": "cancelled"}}}), 2)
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
