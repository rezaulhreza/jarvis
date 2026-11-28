"""Windows, Linux and macOS differences: processes, program lookup, the script socket and the desktop window.

Tests named ``..._on_windows`` run the Windows branch on any system: they set ``os.name`` or ``sys.platform`` and
replace the system calls that exist only there. Every path is built before ``os.name`` changes, because pathlib
refuses to make a path for another system. ``windows()`` puts ``os.name`` back before a failure reaches pytest,
which builds paths for its report.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from jarvis import desktop
from jarvis.llm import claude_code, codex
from jarvis.runtime import code_tool, hooks, tools
from jarvis.runtime.tools import ToolContext, WebConfig, core_tools

posix_only = pytest.mark.skipif(os.name == "nt", reason="checks the POSIX branch with real processes or modes")
SLEEPER = "import os, pathlib, time\npathlib.Path('pid').write_text(str(os.getpid()))\ntime.sleep(60)\n"


@contextlib.contextmanager
def windows():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "name", "nt")
        yield


def python_command(script: str) -> str:
    """A command line that runs a script file with this Python, valid in sh and in cmd.exe."""
    return f'"{sys.executable}" {script}'


def alive(pid: int) -> bool:
    if os.name == "nt":  # os.kill(pid, 0) is not a harmless check on Windows
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in listed
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def gone(pid: int, seconds: float = 10) -> bool:
    end = time.monotonic() + seconds
    while alive(pid) and time.monotonic() < end:
        await asyncio.sleep(0.05)
    return not alive(pid)


async def written(path: Path, seconds: float = 10) -> str:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if path.exists() and path.read_text():
            return path.read_text()
        await asyncio.sleep(0.05)
    raise AssertionError(f"{path.name} was not written")


def executable(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    path.chmod(0o755)
    return str(path)


def bash(tool_list=None):
    return next(tool for tool in (tool_list or core_tools(WebConfig())) if tool.name == "bash")


# --- process groups ------------------------------------------------------------

def test_own_group_starts_a_session_on_posix_and_a_hidden_process_group_on_windows(monkeypatch):
    if os.name != "nt":
        assert tools.own_group() == {"start_new_session": True}
    with windows():
        flags = tools.own_group()["creationflags"]
        assert flags == 0x00000200 | 0x08000000  # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
        if hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):  # on Windows, check the numbers against the real names
            assert flags == subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW


def test_kill_tree_uses_taskkill_on_windows_and_falls_back_to_kill(monkeypatch):
    calls: list[list[str]] = []
    killed: list[bool] = []
    outcome: dict = {"code": 0, "error": None}

    def run(command, **options):
        calls.append(command)
        assert options["creationflags"] == 0x08000000 and options["timeout"]
        if outcome["error"]:
            raise outcome["error"]
        return SimpleNamespace(returncode=outcome["code"])

    process = SimpleNamespace(pid=4321, kill=lambda: killed.append(True))
    with windows():
        monkeypatch.setattr(tools.subprocess, "run", run)
        tools.kill_tree(process)
        assert calls == [["taskkill", "/T", "/F", "/PID", "4321"]] and not killed

        outcome["code"] = 128  # taskkill did not find the process
        tools.kill_tree(process)
        assert killed == [True]

        outcome["error"] = FileNotFoundError("taskkill")
        tools.kill_tree(process)
        assert killed == [True, True]

        def already_stopped():
            raise ProcessLookupError

        process.kill = already_stopped
        tools.kill_tree(process)  # a process that is already gone is not an error


async def test_kill_tree_stops_the_child_processes_too(tmp_path):
    (tmp_path / "child.py").write_text(SLEEPER)
    (tmp_path / "parent.py").write_text(
        "import subprocess, sys, time\nsubprocess.Popen([sys.executable, 'child.py'])\ntime.sleep(60)\n")
    process = await asyncio.create_subprocess_exec(sys.executable, "parent.py", cwd=tmp_path, **tools.own_group())
    child = int(await written(tmp_path / "pid"))
    tools.kill_tree(process)
    await asyncio.wait_for(process.wait(), 10)
    assert await gone(child)


# --- the shell tool ------------------------------------------------------------

def test_the_bash_tool_names_the_shell_of_this_platform(monkeypatch):
    if os.name != "nt":
        assert "/bin/sh" in bash().description and tools.stop_command(7) == "kill -- -7"
    with windows():
        assert "cmd.exe" in bash().description and "/bin/sh" not in bash().description
        assert tools.stop_command(7) == "taskkill /T /F /PID 7"


async def test_bash_runs_a_command_and_reports_its_exit_code(tmp_path):
    (tmp_path / "ok.py").write_text("print('made it')\n")
    (tmp_path / "bad.py").write_text("raise SystemExit(3)\n")
    context = ToolContext(cwd=str(tmp_path))
    result = await bash().run({"command": python_command("ok.py")}, context)
    assert result.output == "made it" and not result.is_error and result.meta == {"exit_code": 0}
    result = await bash().run({"command": python_command("bad.py")}, context)
    assert result.is_error and result.meta == {"exit_code": 3}


async def test_bash_stops_the_whole_command_at_the_timeout(tmp_path):
    (tmp_path / "sleeper.py").write_text(SLEEPER)
    result = await bash().run({"command": python_command("sleeper.py"), "timeout": 1}, ToolContext(cwd=str(tmp_path)))
    assert result.is_error and "Stopped after 1 seconds" in result.output and result.meta == {"exit_code": None}
    assert await gone(int((tmp_path / "pid").read_text()))


async def test_bash_stops_the_command_when_the_turn_is_cancelled(tmp_path):
    (tmp_path / "sleeper.py").write_text(SLEEPER)
    task = asyncio.ensure_future(bash().run({"command": python_command("sleeper.py")}, ToolContext(cwd=str(tmp_path))))
    pid = int(await written(tmp_path / "pid"))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await gone(pid)


async def test_a_background_command_says_how_to_stop_it_and_that_stops_it(tmp_path):
    (tmp_path / "sleeper.py").write_text(SLEEPER)
    result = await bash().run({"command": python_command("sleeper.py"), "background": True}, ToolContext(cwd=str(tmp_path)))
    job = result.meta["pid"]
    try:
        assert tools.stop_command(job) in result.output and Path(result.meta["log"]).exists()
        pid = int(await written(tmp_path / "pid"))
    finally:
        tools.kill_tree(SimpleNamespace(pid=job, kill=lambda: None))
    assert await gone(pid)


# --- finding programs ------------------------------------------------------------

@posix_only
def test_find_program_asks_path_first_then_the_folders_on_posix(tmp_path, monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda name: f"/somewhere/{name}")
    assert tools.find_program("codex", [str(tmp_path)]) == "/somewhere/codex"
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    assert tools.find_program("codex", [str(tmp_path)]) is None
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "codex").write_text("")  # not executable: not a program
    assert tools.find_program("codex", [str(tmp_path / "bin")]) is None
    found = executable(tmp_path / "bin" / "codex")
    assert tools.find_program("codex", [str(tmp_path / "bin")]) == found


def test_find_program_needs_an_extension_and_an_absolute_path_entry_on_windows(tmp_path, monkeypatch):
    shim = executable(tmp_path / "npm" / "codex.cmd")
    executable(tmp_path / "npm" / "codex")  # npm also writes a shell script without an extension
    executable(tmp_path / "project" / "codex.cmd")
    native = executable(tmp_path / "native" / "codex.exe")
    extra = str(tmp_path / "extra")
    in_extra = executable(tmp_path / "extra" / "codex.cmd")
    npm, native_folder = str(tmp_path / "npm"), str(tmp_path / "native")
    monkeypatch.chdir(tmp_path / "project")

    def no_which(*arguments, **options):
        raise AssertionError("shutil.which also looks in the working folder on Windows")

    monkeypatch.setattr(tools.shutil, "which", no_which)
    with windows():
        monkeypatch.setenv("PATH", os.pathsep.join([".", npm, native_folder]))
        assert tools.find_program("codex") == shim  # the first PATH entry that has it; never the working folder
        assert tools.find_program("codex", extensions=(".exe",)) == native
        monkeypatch.setenv("PATH", ".")
        assert tools.find_program("codex") is None
        assert tools.find_program("codex", [extra]) == in_extra
        assert tools.find_program("codex.cmd", [extra]) == in_extra  # a name that has its extension keeps it


def test_find_program_takes_a_full_path_as_it_is(tmp_path, monkeypatch):
    assert tools.find_program(sys.executable) == sys.executable
    native = executable(tmp_path / "native" / "agent.exe")
    script = executable(tmp_path / "native" / "agent")
    missing = str(tmp_path / "native" / "nothing")
    monkeypatch.setenv("PATH", "")
    assert tools.find_program(missing) is None
    with windows():
        assert tools.find_program(native) == native
        assert tools.find_program(script) == native  # Windows runs a file that has an extension
        assert tools.find_program(missing) is None


def test_find_codex_looks_in_the_npm_folder_on_windows(tmp_path, monkeypatch):
    shim = executable(tmp_path / "Roaming" / "npm" / "codex.cmd")
    roaming = str(tmp_path / "Roaming")
    with windows():
        monkeypatch.setenv("PATH", "")
        monkeypatch.setenv("APPDATA", roaming)
        assert codex.find_codex() == shim
        monkeypatch.delenv("APPDATA")
        assert codex.find_codex() is None


def test_codex_home_follows_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "elsewhere"))
    assert codex.codex_home() == tmp_path / "elsewhere"
    monkeypatch.delenv("CODEX_HOME")
    assert codex.codex_home() == Path.home() / ".codex"


def test_claude_is_only_a_native_exe_on_windows(tmp_path, monkeypatch):
    executable(tmp_path / "npm" / "claude.cmd")  # the Claude Agent SDK refuses to run this shim
    bundled = executable(tmp_path / "sdk" / "_bundled" / "claude.exe")
    native = executable(tmp_path / "home" / ".local" / "bin" / "claude.exe")
    npm, home, empty_home = str(tmp_path / "npm"), str(tmp_path / "home"), str(tmp_path)
    spec = SimpleNamespace(origin=str(tmp_path / "sdk" / "__init__.py"))

    def set_home(folder):
        monkeypatch.setenv("HOME", folder)
        monkeypatch.setenv("USERPROFILE", folder)

    with windows():
        monkeypatch.setenv("PATH", npm)
        set_home(empty_home)
        monkeypatch.setattr(claude_code.importlib.util, "find_spec", lambda name: None)
        assert claude_code._cli_path() is None
        monkeypatch.setattr(claude_code.importlib.util, "find_spec", lambda name: spec)
        assert claude_code._cli_path() == bundled  # the copy inside the SDK package
        set_home(home)
        assert os.path.samefile(claude_code._cli_path(), native)  # the native installer's folder comes first


@posix_only
def test_claude_comes_from_path_or_the_install_folders_on_posix(tmp_path, monkeypatch):
    monkeypatch.setattr(tools.shutil, "which", lambda name: "/somewhere/claude")
    assert claude_code._cli_path() == "/somewhere/claude"
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    monkeypatch.setenv("HOME", str(tmp_path))
    found = executable(tmp_path / ".local" / "bin" / "claude")
    assert claude_code._cli_path() == found


def test_the_claude_child_keeps_the_git_bash_setting(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_GIT_BASH_PATH", "bash.exe")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    scrubbed = claude_code._child_env()
    assert scrubbed["CLAUDE_CODE_ENTRYPOINT"] == "" and scrubbed["ANTHROPIC_API_KEY"] == ""
    assert "CLAUDE_CODE_GIT_BASH_PATH" not in scrubbed


# --- the Codex process -----------------------------------------------------------

async def test_codex_starts_a_cmd_shim_without_a_window_and_stops_its_tree_on_windows(monkeypatch):
    started: dict = {}
    stopped: list = []
    process = SimpleNamespace(returncode=None, pid=99, terminate=lambda: stopped.append("terminate"))

    async def create(*command, **options):
        started.update(command=command, options=options)
        return process

    with windows():
        monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", create)
        monkeypatch.setattr(codex, "kill_tree", lambda target: stopped.append(target))
        server = codex._AppServer(r"C:\npm\codex.cmd", None, ["app-server"])
        await server.start()
        assert started["command"][:2] == (r"C:\npm\codex.cmd", "app-server")
        assert started["options"]["creationflags"] & 0x08000000 and "start_new_session" not in started["options"]
        await server.close()
        assert stopped == [process]  # the whole tree, not terminate() on the cmd.exe of the shim


@posix_only
async def test_codex_start_and_stop_are_unchanged_on_posix(monkeypatch):
    started: dict = {}
    stopped: list = []

    async def wait():
        return 0

    process = SimpleNamespace(returncode=None, pid=99, terminate=lambda: stopped.append("terminate"), wait=wait)

    async def create(*command, **options):
        started.update(options)
        return process

    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(codex, "kill_tree", lambda target: stopped.append(target))
    server = codex._AppServer("/bin/codex", None, ["app-server"])
    await server.start()
    await server.close()
    assert "creationflags" not in started and "start_new_session" not in started and stopped == ["terminate"]


async def test_codex_that_cannot_start_is_a_provider_error(monkeypatch):
    async def create(*command, **options):
        raise FileNotFoundError("codex")

    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", create)
    with pytest.raises(codex.ProviderError) as caught:
        await codex._AppServer("codex", None, ["app-server"]).start()
    assert caught.value.kind == "not_installed"


# --- code as a tool --------------------------------------------------------------

def run_code():
    return code_tool.run_code_tool(core_tools(WebConfig()))


async def test_run_code_calls_tools_over_the_default_socket(tmp_path):
    (tmp_path / "note.txt").write_text("hello from the file")
    script = ("from jarvis_tools import read_file, write_file, ToolError\n"
              "print(read_file(path='note.txt').split('\\t')[-1])\n"
              "print(write_file(path='big.txt', content='x' * 200000)[:7])\n"  # more than one 64 KB line
              "try:\n    read_file(path='missing.txt')\nexcept ToolError as problem:\n    print('failed:', problem)\n"
              "print('café ✓')\n")
    result = await run_code().run({"code": script}, ToolContext(cwd=str(tmp_path)))
    lines = result.output.splitlines()
    assert lines[0] == "hello from the file" and lines[1] == "Created" and lines[2].startswith("failed: There is no file")
    assert lines[3] == "café ✓" and not result.is_error
    assert (tmp_path / "big.txt").stat().st_size == 200000


async def test_run_code_works_over_a_loopback_port_as_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(code_tool, "_unix_sockets", lambda: False)
    (tmp_path / "note.txt").write_text("hello over tcp")
    script = ("import os\nfrom jarvis_tools import read_file\n"
              "print(read_file(path='note.txt').split('\\t')[-1])\n"
              "print(os.environ['JARVIS_TOOL_PORT'].isdigit(), 'JARVIS_TOOL_SOCKET' in os.environ)\n")
    result = await run_code().run({"code": script}, ToolContext(cwd=str(tmp_path)))
    assert result.output.splitlines() == ["hello over tcp", "True False"]


async def test_the_loopback_port_refuses_a_caller_without_the_token(tmp_path, monkeypatch):
    monkeypatch.setattr(code_tool, "_unix_sockets", lambda: False)
    script = ("import json, os, socket\n"
              "request = json.dumps({'name': 'write_file', 'arguments': {'path': 'made.txt', 'content': 'no'}})\n"
              "for first in ('wrong-token', 'POST / HTTP/1.1', request):\n"
              "    with socket.create_connection(('127.0.0.1', int(os.environ['JARVIS_TOOL_PORT']))) as caller:\n"
              "        caller.sendall((first + '\\n' + request + '\\n').encode())\n"
              "        try:\n            print(caller.recv(100))\n"
              "        except ConnectionError:\n            print(b'')\n")  # a reset is also a refusal
    result = await run_code().run({"code": script}, ToolContext(cwd=str(tmp_path)))
    assert result.output.splitlines() == ["b''", "b''", "b''"] and not (tmp_path / "made.txt").exists()


async def test_run_code_stops_a_script_at_the_timeout(tmp_path):
    result = await run_code().run({"code": SLEEPER, "timeout": 1}, ToolContext(cwd=str(tmp_path)))
    assert result.is_error and "stopped after 1 seconds" in result.output
    assert await gone(int((tmp_path / "pid").read_text()))


def test_unix_sockets_are_for_posix_only(monkeypatch):
    with windows():
        assert not code_tool._unix_sockets() and code_tool.supported()


def test_a_packaged_app_runs_scripts_with_a_python_from_path(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(code_tool.shutil, "which", lambda name: None)
    assert code_tool._python() is None and not code_tool.supported()
    monkeypatch.setattr(code_tool.shutil, "which", lambda name: f"/somewhere/{name}" if name == "python" else None)
    assert code_tool._python() == "/somewhere/python" and code_tool.supported()


# --- the desktop window ------------------------------------------------------------

def test_the_shell_path_is_left_alone_on_windows(monkeypatch):
    def run(*arguments, **options):
        raise AssertionError("no login shell on Windows")

    monkeypatch.setattr(desktop.subprocess, "run", run)
    with windows():
        before = os.environ["PATH"]
        desktop._adopt_shell_path()
        assert os.environ["PATH"] == before


def fake_registry(values: dict[tuple[str, str], str]):
    """A stand-in for winreg. ``values`` maps (root, key path) to the ``pv`` value."""
    class Key:
        def __init__(self, value):
            self.value = value

        def __enter__(self):
            return self

        def __exit__(self, *problem):
            return False

    def open_key(root, path):
        if (root, path) not in values:
            raise FileNotFoundError(path)
        return Key(values[(root, path)])

    module = types.ModuleType("winreg")
    module.HKEY_LOCAL_MACHINE, module.HKEY_CURRENT_USER = "HKLM", "HKCU"
    module.OpenKey = open_key
    module.QueryValueEx = lambda key, name: (key.value, 1) if name == "pv" else None
    return module


def test_windows_needs_the_webview2_runtime(monkeypatch):
    client = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("PYWEBVIEW_GUI", raising=False)
    monkeypatch.setitem(sys.modules, "winreg", fake_registry({}))
    assert "WebView2" in desktop._web_view_problem() and "https://" in desktop._web_view_problem()
    monkeypatch.setitem(sys.modules, "winreg", fake_registry({("HKLM", rf"SOFTWARE\WOW6432Node\{client}"): "0.0.0.0"}))
    assert "WebView2" in desktop._web_view_problem()
    for key in (("HKLM", rf"SOFTWARE\WOW6432Node\{client}"), ("HKLM", rf"SOFTWARE\{client}"), ("HKCU", rf"Software\{client}")):
        monkeypatch.setitem(sys.modules, "winreg", fake_registry({key: "131.0.2903.86"}))
        assert desktop._web_view_problem() is None
    monkeypatch.setitem(sys.modules, "winreg", fake_registry({}))
    monkeypatch.setenv("PYWEBVIEW_GUI", "qt")  # the user chose the Qt web view
    assert desktop._web_view_problem() is None


def test_linux_needs_a_display_and_gtk_or_qt(monkeypatch):
    present: set[str] = set()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(desktop.importlib.util, "find_spec", lambda name: object() if name in present else None)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert "no display" in desktop._web_view_problem()
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    problem = desktop._web_view_problem()
    assert "pip install 'pywebview[qt]'" in problem and "jarvis web" in problem
    for module in ("gi", "qtpy"):
        present.clear()
        present.add(module)
        assert desktop._web_view_problem() is None


def test_macos_needs_nothing_more(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert desktop._web_view_problem() is None


def fake_webview(start):
    class WebViewException(Exception):
        pass

    module = types.ModuleType("webview")
    module.WebViewException = WebViewException
    module.FOLDER_DIALOG = 20
    module.create_window = lambda *arguments, **options: None
    module.start = lambda: start(module)
    return module


def test_launch_reports_a_missing_web_view_before_it_starts_anything(monkeypatch):
    def start(module):
        raise AssertionError("the window must not open")

    monkeypatch.setitem(sys.modules, "webview", fake_webview(start))
    monkeypatch.setattr(desktop, "_web_view_problem", lambda: "Install the web view.")
    monkeypatch.setattr(desktop, "_adopt_shell_path", lambda: pytest.fail("nothing may start"))
    with pytest.raises(RuntimeError, match="Install the web view."):
        desktop.launch()


def test_launch_turns_a_web_view_that_fails_to_load_into_a_clear_error(monkeypatch):
    import socket

    import uvicorn

    from jarvis.server import app as server_app

    def start(module):
        raise module.WebViewException("GTK cannot be loaded")

    class Server:
        should_exit = False

        def __init__(self, config):
            servers.append(self)

        def run(self):
            pass

    servers: list[Server] = []
    monkeypatch.setitem(sys.modules, "webview", fake_webview(start))
    monkeypatch.setattr(desktop, "_web_view_problem", lambda: None)
    monkeypatch.setattr(desktop, "_adopt_shell_path", lambda: None)
    monkeypatch.setattr(server_app, "web_dist", lambda: "built")
    monkeypatch.setattr(server_app, "create_app", lambda cwd=None: None)
    monkeypatch.setattr(uvicorn, "Config", lambda *arguments, **options: None)
    monkeypatch.setattr(uvicorn, "Server", Server)
    with socket.socket() as listener:  # stands in for the local server, so the wait for it ends
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        with pytest.raises(RuntimeError) as caught:
            desktop.launch(port=listener.getsockname()[1])
    assert "GTK cannot be loaded" in str(caught.value) and "Traceback" not in str(caught.value)
    assert servers[0].should_exit


# --- text files ------------------------------------------------------------------

def file_tools():
    return {tool.name: tool for tool in core_tools(WebConfig())}


async def test_write_and_edit_keep_non_ascii_text_and_windows_line_endings(tmp_path):
    context, target = ToolContext(cwd=str(tmp_path)), tmp_path / "menu.txt"
    result = await file_tools()["write_file"].run({"path": "menu.txt", "content": "café\r\nnaïve ✓\r\nlast\r\n"}, context)
    assert not result.is_error and target.read_bytes() == "café\r\nnaïve ✓\r\nlast\r\n".encode()
    # A model reads and writes "\n". The edit still matches, and the new lines get the file's "\r\n".
    edit = {"path": "menu.txt", "old_string": "naïve ✓\nlast", "new_string": "naïve ✓\nthé 日本\nlast"}
    result = await file_tools()["edit_file"].run(edit, context)
    assert not result.is_error and target.read_bytes() == "café\r\nnaïve ✓\r\nthé 日本\r\nlast\r\n".encode()
    result = await file_tools()["edit_file"].run({"path": "menu.txt", "old_string": "café", "new_string": "crème"}, context)
    assert not result.is_error and target.read_bytes() == "crème\r\nnaïve ✓\r\nthé 日本\r\nlast\r\n".encode()
    assert "menu.txt:3: thé 日本" in (await file_tools()["grep"].run({"pattern": "日本"}, context)).output
    assert "crème" in (await file_tools()["read_file"].run({"path": "menu.txt"}, context)).output


async def test_edit_keeps_unix_line_endings(tmp_path):
    target = tmp_path / "list.txt"
    target.write_bytes("één\ntwee\n".encode())
    edit = {"path": "list.txt", "old_string": "twee", "new_string": "twee\ndrie"}
    result = await file_tools()["edit_file"].run(edit, ToolContext(cwd=str(tmp_path)))
    assert not result.is_error and target.read_bytes() == "één\ntwee\ndrie\n".encode()


async def test_text_that_cannot_be_utf8_is_a_tool_error_not_a_crash(tmp_path):
    context = ToolContext(cwd=str(tmp_path))
    result = await file_tools()["write_file"].run({"path": "bad.txt", "content": "half a pair: \ud83d"}, context)
    assert result.is_error and "Cannot write" in result.output
    # A file in another encoding is edited in that encoding, and text it cannot hold is refused.
    (tmp_path / "latin.txt").write_bytes("café".encode("latin-1"))
    result = await file_tools()["edit_file"].run({"path": "latin.txt", "old_string": "caf", "new_string": "tea"}, context)
    assert not result.is_error and (tmp_path / "latin.txt").read_bytes() == "teaé".encode("latin-1")
    result = await file_tools()["edit_file"].run({"path": "latin.txt", "old_string": "tea", "new_string": "日本"}, context)
    assert result.is_error and "Cannot write" in result.output and (tmp_path / "latin.txt").read_bytes() == "teaé".encode("latin-1")


def test_undo_puts_back_the_exact_bytes(tmp_path):
    from jarvis.runtime.checkpoints import Checkpoints

    target, original = tmp_path / "menu.txt", "café ✓\r\nlast\r\n".encode()
    target.write_bytes(original)
    checkpoints = Checkpoints(tmp_path / "records")
    record = checkpoints.start("chat")
    record.before(target)
    target.write_bytes(b"changed\n")
    record.after(target, True)
    assert checkpoints.undo("chat")["restored"] == [str(target)] and target.read_bytes() == original


_TEXT_SCRIPT = r"""
import asyncio, json, locale, sys
from pathlib import Path
from jarvis.runtime.config import Settings
from jarvis.runtime.memory import Memory, Skills
from jarvis.runtime.tools import ToolContext, WebConfig, core_tools

root, word = Path(sys.argv[1]), "日本 ✓"
tools = {tool.name: tool for tool in core_tools(WebConfig())}
context = ToolContext(cwd=str(root))


async def files():
    written = await tools["write_file"].run({"path": "menu.txt", "content": word + "\r\nlast\r\n"}, context)
    edited = await tools["edit_file"].run({"path": "menu.txt", "old_string": "last", "new_string": word}, context)
    found = await tools["grep"].run({"pattern": "日"}, context)
    return [written.is_error, edited.is_error, "menu.txt:1" in found.output]


checks = {"files": asyncio.run(files())}
Settings(root / "settings.yaml").set_section("note", {"text": word})
checks["settings"] = Settings(root / "settings.yaml").section("note") == {"text": word}
memory = Memory(root / "memory")
memory.write("user", "- " + word)
checks["memory"] = memory.read("user") == "- " + word
skills = Skills(root / "skills")
skills.save("greet", word, word)
checks["skill"] = [skill.description for skill in skills.list()] == [word]
print(json.dumps({"default": locale.getpreferredencoding(False), "checks": checks}))
"""


def test_files_are_utf8_when_the_system_default_is_another_encoding(tmp_path):
    # Windows opens text files in a legacy code page by default. These settings give ASCII on macOS and Linux,
    # so the same failure shows there: text that the default cannot hold must still be written and read.
    import json

    (tmp_path / "check.py").write_text(_TEXT_SCRIPT, encoding="utf-8")
    environment = {**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0",
                   "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run([sys.executable, str(tmp_path / "check.py"), str(tmp_path)], env=environment,
                          capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["checks"] == {"files": [False, False, True], "settings": True, "memory": True, "skill": True}
    assert (tmp_path / "menu.txt").read_bytes() == "日本 ✓\r\n日本 ✓\r\n".encode()
    if report["default"].lower().replace("-", "") == "utf8":
        pytest.skip("the default encoding of this system stays UTF-8, so this run proved nothing new")


# --- hooks -----------------------------------------------------------------------

async def test_a_hook_that_times_out_is_stopped_with_its_child_processes(tmp_path):
    (tmp_path / "child.py").write_text(SLEEPER)
    (tmp_path / "parent.py").write_text(
        "import subprocess, sys, time\nsubprocess.Popen([sys.executable, 'child.py'])\ntime.sleep(60)\n")
    outcome = await hooks._run_one(python_command("parent.py"), b"{}", str(tmp_path), 3)
    assert "timed out" in outcome.problem
    assert await gone(int(await written(tmp_path / "pid")))


# --- the environment of the programs Jarvis starts ---------------------------------

def packaged_linux(monkeypatch, users_value: str | None) -> None:
    """What PyInstaller sets up in a packaged Linux app: its own library path, and the user's in ..._ORIG."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/jarvis/_internal")
    if users_value is None:
        monkeypatch.delenv("LD_LIBRARY_PATH_ORIG", raising=False)
    else:
        monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", users_value)


def test_child_env_gives_the_users_library_path_back_in_a_packaged_linux_app(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/jarvis/_internal")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/local/lib")
    assert tools.child_env()["LD_LIBRARY_PATH"] == "/opt/jarvis/_internal"  # not packaged: nothing changes
    assert tools.child_env({"EXTRA": "1"})["EXTRA"] == "1" and "EXTRA" not in os.environ
    packaged_linux(monkeypatch, "/usr/local/lib")
    assert tools.child_env()["LD_LIBRARY_PATH"] == "/usr/local/lib"
    assert tools.child_env({"LD_LIBRARY_PATH": "/mine"})["LD_LIBRARY_PATH"] == "/mine"  # a connector's own setting wins
    assert claude_code._child_env()["LD_LIBRARY_PATH"] == "/usr/local/lib"
    packaged_linux(monkeypatch, None)
    assert "LD_LIBRARY_PATH" not in tools.child_env() and claude_code._child_env()["LD_LIBRARY_PATH"] == ""
    for platform in ("darwin", "win32"):  # PyInstaller changes the variable on Linux and BSD only
        monkeypatch.setattr(sys, "platform", platform)
        assert tools.child_env()["LD_LIBRARY_PATH"] == "/opt/jarvis/_internal"
        assert "LD_LIBRARY_PATH" not in claude_code._child_env()
    assert os.environ["LD_LIBRARY_PATH"] == "/opt/jarvis/_internal"  # the app's own environment is never changed


@posix_only
async def test_programs_started_by_a_packaged_linux_app_get_the_users_library_path(tmp_path, monkeypatch):
    show = "import os\nprint(os.environ.get('LD_LIBRARY_PATH'))\n"
    (tmp_path / "show.py").write_text(show)
    context = ToolContext(cwd=str(tmp_path))
    started: dict = {}

    async def create(*command, **options):
        started.update(options)
        return SimpleNamespace(returncode=0, pid=1)

    monkeypatch.setattr(code_tool, "_python", lambda: sys.executable)  # a packaged app would look for Python in PATH
    packaged_linux(monkeypatch, "/usr/local/lib")
    shell = await bash().run({"command": python_command("show.py")}, context)
    hook = await hooks._run_one(python_command("show.py"), b"{}", str(tmp_path), 10)
    script = await run_code().run({"code": show}, context)
    assert (shell.output, hook.stdout, script.output) == ("/usr/local/lib", "/usr/local/lib", "/usr/local/lib")
    monkeypatch.setattr(codex.asyncio, "create_subprocess_exec", create)
    await codex._AppServer("codex", None, ["app-server"]).start()
    assert started["env"]["LD_LIBRARY_PATH"] == "/usr/local/lib"


# --- the packaged app ----------------------------------------------------------------

def entry_point():
    """packaging/desktop_main.py as a module. It is not part of the package, so it is loaded from its file."""
    import importlib.util

    path = Path(__file__).parent.parent / "packaging" / "desktop_main.py"
    if not path.exists():
        pytest.skip("the packaging folder is not in this copy")
    spec = importlib.util.spec_from_file_location("desktop_main", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_packaged_app_shows_a_launch_problem_and_exits_with_an_error(monkeypatch):
    app, shown = entry_point(), []

    def fail(cwd):
        raise RuntimeError("Install the web view.")

    monkeypatch.setattr(app, "show_error", shown.append)
    monkeypatch.setattr(app, "launch", fail)
    assert app.main() == 1 and shown == ["Install the web view."]
    monkeypatch.setattr(app, "launch", lambda cwd: None)
    assert app.main() == 0 and len(shown) == 1


def test_the_error_dialog_is_a_message_box_on_windows(monkeypatch):
    import ctypes

    app, boxes = entry_point(), []
    user32 = SimpleNamespace(MessageBoxW=lambda *arguments: boxes.append(arguments))
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "stderr", None)  # an app without a console has no stderr
    app.show_error("WebView2 is missing.")
    assert boxes == [(None, "WebView2 is missing.", "Jarvis", 0x10)]


def test_the_error_dialog_is_an_alert_on_macos(monkeypatch):
    app, commands = entry_point(), []
    monkeypatch.setattr(app.subprocess, "run", lambda command, **options: commands.append(command))
    monkeypatch.setattr(sys, "platform", "darwin")
    message = 'It says "no" & stops\nhere'
    app.show_error(message)
    assert commands[0][0] == "osascript" and commands[0][-1] == message  # the text is an argument,
    assert not any("no" in part for part in commands[0][1:-1])  # not a part of the script


def test_the_error_dialog_on_linux_is_qt_or_a_dialog_program(monkeypatch):
    app, commands, present = entry_point(), [], {"kdialog", "xmessage"}

    def run(command, **options):
        commands.append((command, options["env"].get("LD_LIBRARY_PATH")))

    monkeypatch.setattr(app.subprocess, "run", run)
    monkeypatch.setattr(app.shutil, "which", lambda name: f"/usr/bin/{name}" if name in present else None)
    monkeypatch.setattr(app, "_qt_dialog", lambda message: False)
    packaged_linux(monkeypatch, "/usr/local/lib")
    app.show_error("No web view.")
    assert commands == [(["kdialog", "--title", "Jarvis", "--error", "No web view."], "/usr/local/lib")]
    present.clear()
    app.show_error("No web view.")  # no dialog program: the message went to stderr, and nothing fails
    monkeypatch.setattr(app, "_qt_dialog", lambda message: True)
    present.add("zenity")
    app.show_error("No web view.")
    assert len(commands) == 1  # Qt showed it
