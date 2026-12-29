"""Stdio to HTTP: connects an agent that only starts stdio MCP servers to the turn's ``ToolHost``.

The agent runs this file as a program of its own, so it uses only the standard library and imports
nothing from Jarvis. One JSON-RPC message per line comes in on stdin, and the answers go to stdout.
"""

import json
import os
import sys
import threading
import urllib.request
import uuid

_LOCK = threading.Lock()
_SESSION = uuid.uuid4().hex  # keeps the request ids of this client apart from those of another one


def _write(message: bytes) -> None:
    with _LOCK:
        sys.stdout.buffer.write(message.strip() + b"\n")
        sys.stdout.buffer.flush()


def _forward(line: bytes, url: str, token: str) -> None:
    request = urllib.request.Request(url, data=line, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json",
        "Mcp-Session-Id": _SESSION,
        "Accept": "application/json, text/event-stream"})
    try:
        # No proxy: the host is on this computer. No timeout: the user may be reading a question.
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request) as response:
            if "text/event-stream" in response.headers.get("Content-Type", ""):
                for part in response:
                    if part.startswith(b"data:"):
                        _write(part[len(b"data:"):])
            else:
                body = response.read()
                if body.strip():
                    _write(body)
    except (OSError, ValueError) as problem:  # the turn is over, so the host is gone
        try:
            request_id = json.loads(line).get("id")
        except (ValueError, AttributeError):
            return
        if request_id is not None:
            _write(json.dumps({"jsonrpc": "2.0", "id": request_id,
                               "error": {"code": -32603, "message": f"Jarvis did not answer: {problem}"}}).encode())


def main() -> None:
    url, token = os.environ["JARVIS_TOOLS_URL"], os.environ["JARVIS_TOOLS_TOKEN"]
    for line in sys.stdin.buffer:
        if line.strip():
            # A thread for each message: one slow call must not hold up the others.
            threading.Thread(target=_forward, args=(line, url, token), daemon=True).start()


if __name__ == "__main__":
    main()
