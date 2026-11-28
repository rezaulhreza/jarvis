"""Jarvis stops every process it starts, also after an error, a timeout or a cancelled request."""

from __future__ import annotations

import asyncio
import os
import sys
import textwrap

import pytest

from jarvis.llm import codex
from jarvis.llm.acp import AcpProvider
from jarvis.llm.catalog import acp_spec
from jarvis.llm.types import ProviderError, Request

pytestmark = pytest.mark.skipif(os.name == "nt", reason="uses POSIX process ids and groups")

# The fake agent starts a helper, as real agents do. Where the agent is still running when Jarvis
# stops it, the helper has a process group of its own (OpenCode's server does), so stopping the
# agent's group does not reach it. Where the agent exits by itself, the helper shares its group:
# nothing leads to a helper that left both. MODE says what the agent does.
FAKE_AGENT = textwrap.dedent('''
    import json, os, subprocess, sys, time
    MODE = os.environ["FAKE_MODE"]
    helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                              start_new_session=MODE not in ("list-ok", "list-fails", "crashes"),
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(os.environ["FAKE_PIDS"], "a") as handle:
        handle.write(f"{os.getpid()}\\n{helper.pid}\\n")

    if MODE.startswith("list"):  # the models command
        print("up/some-model", flush=True)
        if MODE == "list-hangs":
            time.sleep(60)
        sys.exit(1 if MODE == "list-fails" else 0)

    def send(message):
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\\n")
        sys.stdout.flush()

    while True:
        line = sys.stdin.readline()
        if not line:
            if MODE == "ignores-stdin":
                time.sleep(60)
            sys.exit(0)
        message = json.loads(line)
        method, mid = message.get("method"), message.get("id")
        if method == "initialize":
            if MODE == "crashes":
                sys.exit(3)
            send({"id": mid, "result": {"protocolVersion": 1}})
        elif method == "session/new":
            if MODE == "errors":
                send({"id": mid, "error": {"code": -32603, "message": "broken"}})
            elif MODE != "hangs":
                send({"id": mid, "result": {"sessionId": "s1"}})
        elif method == "session/prompt" and MODE != "hangs-on-prompt":
            send({"id": mid, "result": {"stopReason": "end_turn"}})
''')


@pytest.fixture
def agent(tmp_path, monkeypatch):
    script = tmp_path / "agent.py"
    script.write_text(FAKE_AGENT)
    pids = tmp_path / "pids"
    monkeypatch.setenv("FAKE_PIDS", str(pids))
    command = [sys.executable, str(script)]

    def make(mode: str) -> AcpProvider:
        monkeypatch.setenv("FAKE_MODE", mode)
        return AcpProvider(acp_spec("fake", {"acp": command}), {"acp": command})

    def started() -> list[int]:
        return [int(line) for line in pids.read_text().split()] if pids.exists() else []

    yield make, started, command
    for pid in started():  # a failing test must not leave processes behind
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def _all_stopped(pids: list[int]) -> bool:
    for _ in range(60):
        if not any(_alive(pid) for pid in pids):
            return True
        await asyncio.sleep(0.05)
    return False


async def _until_started(started, count: int = 2) -> None:
    for _ in range(100):
        if len(started()) >= count:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the fake agent did not start")


def _request(tmp_path) -> Request:
    return Request(model="default", messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                   cwd=str(tmp_path))


@pytest.mark.parametrize("mode", ["ok", "errors", "crashes", "ignores-stdin"])
async def test_a_turn_leaves_no_process(agent, tmp_path, mode):
    make, started, _ = agent
    try:
        [event async for event in make(mode).stream(_request(tmp_path))]
    except ProviderError:
        pass
    assert len(started()) == 2 and await _all_stopped(started())


async def test_a_cancel_while_codex_is_closing_still_kills_it():
    # A fake app server that ignores the polite stop.
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); time.sleep(60)",
        stdout=asyncio.subprocess.PIPE)
    await process.stdout.readline()
    server = codex._AppServer("codex", None, ["app-server"])
    server._process = process
    task = asyncio.create_task(server.close())
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    try:
        assert await _all_stopped([process.pid]) or await asyncio.wait_for(process.wait(), 2) is not None
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()
