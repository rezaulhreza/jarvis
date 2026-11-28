"""Code as a tool: the model writes one Python script that calls Jarvis's tools.

A script can loop, filter and combine many tool results and hand back only what
matters, which costs far fewer model steps than one call per step. The script
runs in a child process and reaches the tools over a private socket: a Unix
socket in a private folder, or on Windows a loopback TCP port. Each call starts
with a random token that only the script has, so no other local process or web
page can use the port.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import secrets
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from .tools import Tool, ToolContext, ToolResult, child_env, clip, kill_tree, own_group, schema, validate

_LINE_LIMIT = 16 * 1024 * 1024  # one request line can carry a whole file for write_file

# Tools a script may call. The script itself needed approval, and Python can
# already read and write files, so file tools add no new power.
CALLABLE = ("read_file", "write_file", "edit_file", "list_dir", "glob", "grep", "web_search", "web_fetch",
            "search_knowledge", "search_history")

_STUB = '''
import json as _json, os as _os, socket as _socket

class ToolError(Exception):
    pass

def call(_name, **arguments):
    """Call a Jarvis tool and return its text output. Raises ToolError when the tool fails."""
    port = _os.environ.get("JARVIS_TOOL_PORT")
    if port:
        connection = _socket.create_connection(("127.0.0.1", int(port)))
    else:
        connection = _socket.socket(_socket.AF_UNIX)
        connection.connect(_os.environ["JARVIS_TOOL_SOCKET"])
    with connection:
        request = _json.dumps({"name": _name, "arguments": arguments})
        connection.sendall((_os.environ["JARVIS_TOOL_TOKEN"] + "\\n" + request + "\\n").encode())
        data = b""
        while not data.endswith(b"\\n"):
            chunk = connection.recv(65536)
            if not chunk:
                break
            data += chunk
    answer = _json.loads(data or b"{}")
    if answer.get("is_error"):
        raise ToolError(answer.get("output", "tool failed"))
    return answer.get("output", "")

'''


def _unix_sockets() -> bool:
    return os.name == "posix" and hasattr(asyncio, "start_unix_server")


def _python() -> str | None:
    """The interpreter for scripts. A packaged app is its own sys.executable, so it needs a Python from PATH."""
    if not getattr(sys, "frozen", False):
        return sys.executable
    return shutil.which("python3") or shutil.which("python") or shutil.which("py")


def run_code_tool(tools: list[Tool]) -> Tool:
    available = {tool.name: tool for tool in tools if tool.name in CALLABLE}
    names = ", ".join(available)

    async def run(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        timeout = min(max(int(arguments.get("timeout") or 120), 1), 600)
        stub = _STUB + "".join(f"def {name}(**arguments):\n    return call({name!r}, **arguments)\n\n" for name in available)

        token = secrets.token_hex(16)

        async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                sent = (await reader.readline()).strip()
                if not hmac.compare_digest(sent, token.encode()):
                    return  # not the script: close without an answer
                request = json.loads(await reader.readline() or b"{}")
                tool = available.get(request.get("name"))
                call_arguments = request.get("arguments") or {}
                if tool is None:
                    result = ToolResult(f"A script cannot call {request.get('name')}. It can call: {names}.", True)
                elif problem := validate(tool, call_arguments):
                    result = ToolResult(problem, True)
                else:
                    result = await tool.run(call_arguments, ToolContext(cwd=context.cwd))
                writer.write((json.dumps({"output": result.output, "is_error": result.is_error}) + "\n").encode())
                await writer.drain()
            except Exception as exc:  # the script gets the failure as a tool error
                writer.write((json.dumps({"output": f"tool call failed: {exc}", "is_error": True}) + "\n").encode())
            finally:
                writer.close()

        python = _python()
        if python is None:
            return ToolResult("run_code needs Python 3 on the PATH.", True)
        # Windows can keep a file locked for a moment after the script stops, so cleanup errors are ignored.
        with tempfile.TemporaryDirectory(prefix="jarvis-code-", ignore_cleanup_errors=True) as folder:
            (Path(folder) / "jarvis_tools.py").write_text(stub, encoding="utf-8")
            script = Path(folder) / "script.py"
            script.write_text(arguments["code"], encoding="utf-8")
            # UTF-8 output on every platform; a Windows child would use the ANSI code page.
            environment = child_env({"JARVIS_TOOL_TOKEN": token, "PYTHONPATH": folder, "PYTHONUNBUFFERED": "1",
                                     "PYTHONIOENCODING": "utf-8"})
            if _unix_sockets():
                environment["JARVIS_TOOL_SOCKET"] = str(Path(folder) / "tools.sock")
                server = await asyncio.start_unix_server(serve, environment["JARVIS_TOOL_SOCKET"], limit=_LINE_LIMIT)
            else:
                server = await asyncio.start_server(serve, "127.0.0.1", 0, limit=_LINE_LIMIT)
                environment["JARVIS_TOOL_PORT"] = str(server.sockets[0].getsockname()[1])
            try:
                process = await asyncio.create_subprocess_exec(
                    python, str(script), cwd=context.cwd or None, env=environment, stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, **own_group())
                try:
                    output, _ = await asyncio.wait_for(process.communicate(), timeout)
                except asyncio.TimeoutError:
                    kill_tree(process)
                    await process.wait()
                    return ToolResult(f"The script was stopped after {timeout} seconds.", True)
                except asyncio.CancelledError:
                    kill_tree(process)
                    raise
            except (OSError, NotImplementedError) as exc:
                return ToolResult(f"The script could not start: {exc}", True)
            finally:
                server.close()
                await server.wait_closed()
        text = clip(output.decode("utf-8", "replace").rstrip())
        if process.returncode != 0:
            return ToolResult(f"{text}\n\n[Exit code {process.returncode}]".strip(), True, {"exit_code": process.returncode})
        return ToolResult(text or "(no output)", meta={"exit_code": 0})

    return Tool(
        "run_code",
        "Run a Python script that can call your tools as functions. Use it when a task needs many tool calls, "
        "loops or filtering: do the work in the script and print only the result. "
        f"In the script: `from jarvis_tools import {names}`. Each function takes the tool's arguments by keyword "
        "and returns its text output; a failed call raises jarvis_tools.ToolError.",
        schema({"code": {"type": "string", "description": "The Python script. Print what you need back."},
                "timeout": {"type": "integer", "description": "Seconds, default 120, at most 600"}}, ["code"]),
        "exec", run)


def supported() -> bool:
    return _python() is not None
