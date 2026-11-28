"""A terminal for the web UI: the user's shell in a pseudo-terminal, over a WebSocket.

The server opens it only for a page on this machine (see ``app.py``). It uses the
standard library only, so it works on macOS and Linux. Windows has no pseudo-terminals here.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import os
import signal
import struct
import subprocess
from collections.abc import AsyncIterator
from typing import Any

try:  # POSIX only
    import fcntl
    import termios
    SUPPORTED = True
except ImportError:  # pragma: no cover - Windows
    SUPPORTED = False

READ_SIZE = 65536


def default_shell() -> list[str]:
    shell = os.environ.get("SHELL") or "/bin/sh"
    return [shell, "-l"] if shell.endswith(("bash", "zsh", "fish")) else [shell]


class Terminal:
    """One shell process on a pseudo-terminal. ``output`` yields its text as it comes."""

    def __init__(self, cwd: str, command: list[str] | None = None, cols: int = 80, rows: int = 24):
        if not SUPPORTED:
            raise RuntimeError("The terminal needs macOS or Linux.")
        self.closed = False
        self.master, slave = os.openpty()
        self.resize(cols, rows)
        env = {**os.environ, "TERM": "xterm-256color", "COLORTERM": "truecolor"}

        def child_setup() -> None:  # runs in the child: its own session, with the pty as its terminal
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

        try:
            self.process = subprocess.Popen(command or default_shell(), stdin=slave, stdout=slave, stderr=slave,
                                            cwd=cwd, env=env, preexec_fn=child_setup, close_fds=True)
        except BaseException:
            os.close(self.master)
            raise
        finally:
            os.close(slave)
        os.set_blocking(self.master, False)
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._loop = asyncio.get_running_loop()
        self._loop.add_reader(self.master, self._readable)

    def _readable(self) -> None:
        try:
            data = os.read(self.master, READ_SIZE)
        except BlockingIOError:
            return
        except OSError:  # EIO: the shell exited and the pty closed
            data = b""
        if not data:
            self._loop.remove_reader(self.master)
            self._queue.put_nowait(None)
            return
        if text := self._decoder.decode(data):
            self._queue.put_nowait(text)

    async def output(self) -> AsyncIterator[str]:
        while (text := await self._queue.get()) is not None:
            yield text

    def write(self, text: str) -> None:
        data = text.encode()
        while data and not self.closed:
            try:
                written = os.write(self.master, data)
            except BlockingIOError:
                continue  # the terminal's input buffer is full for a moment
            except OSError:
                return
            data = data[written:]

    def resize(self, cols: int, rows: int) -> None:
        cols, rows = max(2, min(int(cols), 1000)), max(1, min(int(rows), 1000))
        with contextlib.suppress(OSError):
            fcntl.ioctl(self.master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        with contextlib.suppress(Exception):
            self._loop.remove_reader(self.master)
        with contextlib.suppress(OSError):
            os.killpg(self.process.pid, signal.SIGHUP)
        with contextlib.suppress(OSError):
            os.close(self.master)
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                os.killpg(self.process.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=1)


def parse(message: Any) -> tuple[str, dict[str, Any]]:
    """A client message: {"type": "input", "data"} or {"type": "resize", "cols", "rows"}."""
    if not isinstance(message, dict):
        return "", {}
    return str(message.get("type") or ""), message
