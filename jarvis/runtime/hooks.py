"""Hooks: shell commands from the user's settings file that run around tools.

``pre_tool`` runs before a tool call and blocks it with a non-zero exit.
``post_tool`` runs after it; what it prints is added to the tool result.
``on_stop`` runs once when a turn ends.

Each hook reads one JSON object on stdin and runs in the chat's working folder.
Hooks come only from the user's own settings, never from a project folder.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
from dataclasses import dataclass
from typing import Any

from .tools import child_env, kill_tree, own_group

EVENTS = ("pre_tool", "post_tool", "on_stop")
DEFAULT_TIMEOUT, MAX_TIMEOUT = 30, 300
MAX_OUTPUT = 4000


@dataclass(slots=True)
class Outcome:
    command: str
    code: int | None = None  # None when the hook did not start or did not finish
    stdout: str = ""
    stderr: str = ""
    problem: str = ""  # why the hook did not run to the end


class Hooks:
    def __init__(self, section: dict[str, Any]):
        self.rules: dict[str, list[dict[str, Any]]] = {}
        for event in EVENTS:
            rows = section.get(event)
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict) or not str(row.get("command") or "").strip():
                    continue
                try:
                    timeout = float(row.get("timeout") or DEFAULT_TIMEOUT)
                except (TypeError, ValueError):
                    timeout = DEFAULT_TIMEOUT
                self.rules.setdefault(event, []).append({
                    "match": str(row.get("match") or "*"), "command": str(row["command"]),
                    "timeout": min(max(timeout, 1), MAX_TIMEOUT)})

    def matching(self, event: str, tool: str = "") -> list[dict[str, Any]]:
        rows = self.rules.get(event, [])
        if event == "on_stop":
            return rows
        return [row for row in rows if fnmatch.fnmatchcase(tool, row["match"])]

    async def run(self, event: str, payload: dict[str, Any], cwd: str, tool: str = "") -> list[Outcome]:
        """Run every hook of this event that matches the tool, in the order they are set."""
        data = json.dumps({"event": event, **payload}).encode()
        return [await _run_one(row["command"], data, cwd, row["timeout"]) for row in self.matching(event, tool)]


async def _run_one(command: str, data: bytes, cwd: str, timeout: float) -> Outcome:
    outcome = Outcome(command)
    try:
        process = await asyncio.create_subprocess_shell(
            command, cwd=cwd or None, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, env=child_env(), **own_group())
    except (OSError, NotImplementedError) as exc:
        outcome.problem = f"could not start: {exc}"
        return outcome
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(data), timeout)
    except asyncio.TimeoutError:
        kill_tree(process)  # the whole tree, so the hook's child processes stop too
        outcome.problem = f"timed out after {timeout:g} s"
        return outcome
    except asyncio.CancelledError:
        kill_tree(process)
        raise
    outcome.code = process.returncode
    outcome.stdout = stdout.decode(errors="replace").strip()[:MAX_OUTPUT]
    outcome.stderr = stderr.decode(errors="replace").strip()[:MAX_OUTPUT]
    return outcome

