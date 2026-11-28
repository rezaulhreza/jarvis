"""Computer use against a fake back end: no real screen, mouse or keyboard is touched."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from jarvis.runtime import computer
from jarvis.runtime.agent import decide
from jarvis.runtime.computer import Capture, Computer, Pointer, blocked, fit, make_shot, parse_keys
from jarvis.runtime.tools import ToolContext

from .conftest import call, run, say

PIL = pytest.importorskip("PIL.Image")


class FakeBackend:
    """A screen of ``points`` points, captured at ``scale`` pixels per point, with its top left at ``origin``."""

    def __init__(self, points=(1440, 900), scale=2.0, origin=(0.0, 0.0)):
        self.points, self.scale, self.origin = points, scale, origin
        self.log: list[tuple[Any, ...]] = []
        self.pos = (5.0, 5.0)
        self.type_delay = 0.0
        self.problem: str | None = None

    def capture(self) -> Capture:
        size = (int(self.points[0] * self.scale), int(self.points[1] * self.scale))
        return Capture(PIL.new("RGB", size, "white"), self.origin[0], self.origin[1], *self.points)

    def position(self):
        return self.pos

    def move(self, x, y, duration):
        self.pos = (x, y)

    def click(self, x, y, button, count):
        self.log.append(("click", x, y, button, count))

    def drag(self, x, y, to_x, to_y):
        self.log.append(("drag", x, y, to_x, to_y))
        self.pos = (to_x, to_y)

    def type(self, text):
        if self.type_delay:
            time.sleep(self.type_delay)
        self.log.append(("type", text))

    def press(self, keys):
        self.log.append(("press", tuple(keys)))

    def scroll(self, x, y, dx, dy):
        self.log.append(("scroll", x, y, dx, dy))

    def check_key(self, name):
        return name != "nosuchkey"

    def check_text(self, text):
        return ""

    def permission_problem(self, acting):
        return self.problem


def make(backend=None, **config) -> tuple[Computer, FakeBackend]:
    backend = backend or FakeBackend()
    return Computer({"settle_seconds": 0, **config}, backend, Pointer(False)), backend


async def act(machine: Computer, **arguments):
    return await machine.run(arguments, ToolContext())


# --- coordinates -------------------------------------------------------------

def test_screenshots_fit_the_long_edge():
    assert fit(2880, 1800) == (1280, 800)
    assert fit(800, 600) == (800, 600)
    assert fit(1080, 1920) == (720, 1280)


def test_retina_screenshot_maps_back_to_points():
    shot = make_shot(FakeBackend(points=(1440, 900), scale=2.0).capture())
    assert (shot.width, shot.height) == (1280, 800) and shot.native == 2.0
    assert shot.to_screen(640, 400) == (720, 450)
    assert shot.to_screen(1279, 799) == (1438.875, 898.875)  # 1279 x 1440/1280


def test_offset_origin_and_odd_scale():
    shot = make_shot(FakeBackend(points=(1710, 1107), scale=1.0, origin=(-1710, 200)).capture())
    assert (shot.width, shot.height) == (1280, 829)
    x, y = shot.to_screen(640, 414.5)
    assert x == pytest.approx(-1710 + 855, abs=0.5) and y == pytest.approx(200 + 553.5, abs=0.5)
    assert shot.to_image(*shot.to_screen(100, 50)) == pytest.approx((100, 50))


def test_small_screen_is_not_scaled_up():
    shot = make_shot(FakeBackend(points=(1024, 768), scale=1.0).capture())
    assert (shot.width, shot.height) == (1024, 768) and shot.to_screen(10, 20) == (10, 20)


# --- actions -----------------------------------------------------------------

async def test_every_action_returns_a_new_screenshot():
    machine, backend = make()
    first = await act(machine, action="screenshot")
    assert first.images and not first.is_error and "1280x800" in first.output
    steps = [
        dict(action="click", x=640, y=400),
        dict(action="double_click", x=100, y=100),
        dict(action="right_click", x=200, y=50),
        dict(action="move", x=10, y=10),
        dict(action="drag", x=100, y=100, to_x=300, to_y=200),
        dict(action="type", text="hello", field="search box"),
        dict(action="key", keys="ctrl+c"),
        dict(action="scroll", x=640, y=400, direction="down", amount=4),
        dict(action="scroll", direction="left"),
        dict(action="wait", seconds=0.1),
    ]
    for step in steps:
        result = await act(machine, **step)
        assert not result.is_error, (step, result.output)
        assert result.images and result.images[0]["media_type"] == "image/jpeg", step
    assert backend.log == [
        ("click", 720.0, 450.0, "left", 1),
        ("click", 112.5, 112.5, "left", 2),
        ("click", 225.0, 56.25, "right", 1),
        ("drag", 112.5, 112.5, 337.5, 225.0),
        ("type", "hello"),
        ("press", ("ctrl", "c")),
        ("scroll", 720.0, 450.0, 0, -4),
        ("scroll", 720.0, 450.0, -3, 0),
    ]
    assert machine.actions == 11


async def test_acting_before_any_screenshot_only_looks():
    machine, backend = make()
    result = await act(machine, action="click", x=10, y=10)
    assert result.is_error and result.images and "no screenshot" in result.output
    assert backend.log == []
    assert not (await act(machine, action="click", x=10, y=10)).is_error


async def test_points_outside_the_screenshot_and_missing_arguments_are_refused():
    machine, backend = make()
    await act(machine, action="screenshot")
    assert "outside the screenshot" in (await act(machine, action="click", x=1280, y=10)).output
    assert "needs x and y" in (await act(machine, action="click")).output
    assert "needs text" in (await act(machine, action="type")).output
    assert "action must be" in (await act(machine, action="dance")).output
    assert "does not know the key" in (await act(machine, action="key", keys="nosuchkey")).output
    assert backend.log == []


async def test_typing_is_done_in_pieces():
    machine, backend = make()
    await act(machine, action="screenshot")
    await act(machine, action="type", text="x" * 40, field="note")
    assert [len(entry[1]) for entry in backend.log] == [16, 16, 8]


# --- safety ------------------------------------------------------------------

@pytest.mark.parametrize("keys,platform", [
    ("ctrl+cmd+q", "darwin"), ("cmd+shift+q", "darwin"), ("cmd+option+shift+q", "darwin"),
    ("cmd+shift+delete", "darwin"), ("cmd+alt+delete", "darwin"), ("ctrl+cmd+eject", "darwin"),
    ("win+l", "win32"), ("ctrl+alt+delete", "win32"), ("shift+delete", "win32"),
    ("super+l", "linux"), ("ctrl+alt+l", "linux"), ("ctrl+alt+backspace", "linux"), ("ctrl+alt+del", "linux"),
    ("power", "darwin"), ("sleep", "linux"),
])
def test_combinations_that_lock_log_out_shut_down_or_erase_are_blocked(keys, platform):
    assert blocked(parse_keys(keys, platform), platform)


@pytest.mark.parametrize("keys,platform", [
    ("cmd+l", "darwin"), ("cmd+q", "darwin"), ("delete", "darwin"), ("cmd+shift+t", "darwin"),
    ("ctrl+l", "win32"), ("delete", "win32"), ("alt+tab", "win32"), ("enter", "linux"), ("ctrl+shift+t", "linux"),
])
def test_everyday_combinations_are_allowed(keys, platform):
    assert blocked(parse_keys(keys, platform), platform) is None


def test_key_names_are_canonical():
    assert parse_keys("Command + Option + Delete", "darwin") == ["cmd", "alt", "backspace"]
    assert parse_keys("super+Return", "linux") == ["win", "enter"]
    assert parse_keys("cmd+l", "win32") == ["win", "l"]


async def test_blocked_keys_are_not_pressed():
    machine, backend = make()
    await act(machine, action="screenshot")
    result = await act(machine, action="key", keys="ctrl+alt+delete" if computer.platform_family() != "darwin" else "cmd+shift+q")
    assert result.is_error and "Jarvis does not press" in result.output
    assert backend.log == []


@pytest.mark.parametrize("arguments", [
    {"field": "Password", "text": "hunter2"},
    {"field": "PIN code", "text": "1234"},
    {"field": "sign-in form", "text": "secret", "password_field": True},
])
async def test_never_types_into_a_password_field(arguments):
    machine, backend = make()
    await act(machine, action="screenshot")
    result = await act(machine, action="type", **arguments)
    assert result.is_error and "password" in result.output
    assert backend.log == []


async def test_the_action_cap_stops_the_turn():
    machine, backend = make(max_actions=3)
    for _ in range(3):
        assert not (await act(machine, action="screenshot")).is_error
    result = await act(machine, action="screenshot")
    assert result.is_error and "limit of 3" in result.output and not result.images


async def test_a_user_who_moves_the_mouse_takes_over():
    machine, backend = make()
    await act(machine, action="screenshot")
    await act(machine, action="click", x=100, y=100)
    backend.pos = (backend.pos[0] + 40, backend.pos[1])  # the user moves the mouse
    result = await act(machine, action="click", x=200, y=200)
    assert result.is_error and "took over" in result.output
    assert len(backend.log) == 1
    # Paused: the next step looks first instead of acting on an old screenshot.
    again = await act(machine, action="click", x=200, y=200)
    assert again.is_error and again.images and len(backend.log) == 1


async def test_a_small_drift_is_not_a_take_over():
    machine, backend = make()
    await act(machine, action="screenshot")
    backend.pos = (backend.pos[0] + 2, backend.pos[1] + 2)
    assert not (await act(machine, action="click", x=100, y=100)).is_error


async def test_taking_over_while_typing_stops_the_typing():
    machine, backend = make()
    await act(machine, action="screenshot")
    original = backend.type

    def typing(text):
        original(text)
        backend.pos = (500.0, 500.0)  # the user grabs the mouse after the first piece

    backend.type = typing
    result = await act(machine, action="type", text="y" * 64, field="note")
    assert result.is_error and "took over after 16" in result.output
    assert len(backend.log) == 1


async def test_stopping_the_turn_stops_input_at_once():
    machine, backend = make()
    await act(machine, action="screenshot")
    backend.type_delay = 0.05
    task = asyncio.create_task(act(machine, action="type", text="z" * 16 * 20, field="note"))
    await asyncio.sleep(0.12)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.2)  # let the worker reach its next check
    typed = len(backend.log)
    await asyncio.sleep(0.2)
    assert typed == len(backend.log) and typed < 8


async def test_a_permission_problem_is_reported_before_anything_runs():
    machine, backend = make()
    backend.problem = computer.mac_permission_text(["Accessibility"])
    result = await act(machine, action="screenshot")
    assert result.is_error and "Accessibility" in result.output and "System Settings" in result.output
    assert "quit" in result.output.lower()


def test_mac_permission_text_names_both_panes_and_the_app(monkeypatch):
    monkeypatch.setenv("TERM_PROGRAM", "iTerm.app")
    text = computer.mac_permission_text(["Screen Recording", "Accessibility"])
    assert "iTerm" in text and "Privacy & Security > Accessibility" in text
    assert "Screen & System Audio Recording" in text


async def test_one_action_at_a_time():
    machine, backend = make()
    await act(machine, action="screenshot")
    inside, worst = 0, 0
    lock = threading.Lock()
    original = backend.click

    def click(*args):
        nonlocal inside, worst
        with lock:
            inside += 1
            worst = max(worst, inside)
        time.sleep(0.03)
        original(*args)
        with lock:
            inside -= 1

    backend.click = click
    await asyncio.gather(*(act(machine, action="click", x=10, y=10) for _ in range(4)))
    assert worst == 1


# --- settings and the agent ----------------------------------------------------

def test_off_by_default_and_on_when_enabled(services):
    assert "computer" not in {tool.name for tool in services.tools()}
    services.settings.set_section("computer", {"enabled": True})
    tool = next(tool for tool in services.tools() if tool.name == "computer")
    assert tool.risk == "exec" and tool.hosted
    assert decide("auto", tool.risk, {"action": "screenshot"}) == "ask"
    assert decide("bypass", tool.risk, {"action": "screenshot"}) == "allow"
    first, second = (next(t for t in services.tools() if t.name == "computer") for _ in range(2))
    assert first.run.__self__ is not second.run.__self__  # each turn gets its own action count


async def test_auto_mode_asks_once_and_always_allow_covers_the_chat(harness, services, monkeypatch):
    services.settings.set_section("computer", {"enabled": True, "settle_seconds": 0})
    backend = FakeBackend()
    monkeypatch.setattr(computer, "RealBackend", lambda: backend)
    monkeypatch.setattr(computer, "Pointer", lambda enabled=True: Pointer(False))
    agent, provider, session = harness([call("t1", "computer", {"action": "screenshot"}),
                                        call("t2", "computer", {"action": "click", "x": 10, "y": 10}), say("Clicked.")])
    events = await run(agent, session, "click it", approve="always")
    assert [e["type"] for e in events].count("approval.request") == 1
    results = [e for e in events if e["type"] == "tool.result"]
    assert len(results) == 2 and all(r.get("images") for r in results) and not any(r["is_error"] for r in results)
    assert backend.log == [("click", 11.25, 11.25, "left", 1)]


# --- CLI -----------------------------------------------------------------------

@pytest.fixture
def cli(tmp_path, monkeypatch):
    from jarvis.cli import main
    from jarvis.runtime import connectors
    from jarvis.runtime.config import Settings
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.delenv("BROWSER_PILOT_TOKEN", raising=False)
    monkeypatch.delenv("BROWSER_PILOT_PORT", raising=False)
    probes: list[tuple[str, dict[str, Any]]] = []
    answer = {"ready": True, "error": "", "tools": ["open", "read", "status"], "output": "Extension connected."}

    async def probe(name, entry, call=None):
        probes.append((name, entry))
        return dict(answer)

    monkeypatch.setattr(connectors, "probe", probe)
    runner = CliRunner()

    def invoke(*args: str):
        return runner.invoke(main, list(args), catch_exceptions=False)

    def settings():
        return Settings(tmp_path / "data" / "config" / "settings.yaml")

    return invoke, settings, probes, answer, tmp_path


def test_connectors_add_and_remove(cli):
    invoke, settings, probes, _, _ = cli
    result = invoke("connectors", "add", "files", "--command", "npx", "--arg=-y", "--arg", "server-files",
                    "--env", "ROOT=/srv")
    assert result.exit_code == 0 and "Added the connector files" in result.output and "3 tools" in result.output
    assert settings().section("connectors")["files"] == {"command": "npx", "args": ["-y", "server-files"],
                                                         "env": {"ROOT": "/srv"}}
    result = invoke("connectors", "add", "remote", "--url", "https://example.com/mcp", "--header", "Authorization: Bearer x")
    assert result.exit_code == 0
    assert settings().section("connectors")["remote"] == {"url": "https://example.com/mcp",
                                                          "headers": {"Authorization": "Bearer x"}}
    assert invoke("connectors", "remove", "files").exit_code == 0
    assert "files" not in settings().section("connectors")
    assert invoke("connectors", "remove", "files").exit_code != 0


@pytest.mark.parametrize("args", [
    ["connectors", "add", "x"],
    ["connectors", "add", "x", "--command", "a", "--url", "https://e.com"],
    ["connectors", "add", "bad name", "--command", "a"],
    ["connectors", "add", "x", "--url", "ftp://e.com"],
    ["connectors", "add", "x", "--url", "https://e.com", "--arg", "a"],
])
def test_connectors_add_refuses_a_bad_entry(cli, args):
    invoke, settings, *_ = cli
    assert invoke(*args).exit_code != 0
    assert settings().section("connectors") == {}


def test_browser_use_connects_to_a_running_bridge(cli):
    invoke, settings, probes, _, _ = cli
    result = invoke("browser-use")
    assert result.exit_code == 0, result.output
    assert settings().section("connectors")["browser"] == {"url": "http://127.0.0.1:8790/mcp"}
    assert "chrome://extensions" in result.output and "Load unpacked" in result.output
    assert "Extension connected." in result.output and "open, read, status" in result.output


def test_browser_use_sends_the_bridge_password(cli, monkeypatch):
    invoke, settings, *_ = cli
    monkeypatch.setenv("BROWSER_PILOT_TOKEN", "test-token")
    assert invoke("browser-use", "--port", "8791").exit_code == 0
    entry = settings().section("connectors")["browser"]
    assert entry == {"url": "http://127.0.0.1:8791/mcp", "headers": {"Authorization": "Bearer test-token"}}


def test_browser_use_remove_takes_only_the_connector_out(cli):
    invoke, settings, *_ = cli
    invoke("browser-use")
    result = invoke("browser-use", "--remove")
    assert result.exit_code == 0 and "still installed" in result.output
    assert "browser" not in settings().section("connectors")
    assert invoke("browser-use", "--remove").exit_code != 0


def test_browser_use_without_a_known_address_says_to_install_by_hand(cli, monkeypatch):
    from jarvis.runtime import connectors
    invoke, settings, probes, answer, _ = cli
    monkeypatch.setattr(connectors, "BROWSER_PILOT_REPOSITORY", None)
    calls = []
    monkeypatch.setattr("jarvis.cli.subprocess.call", lambda *a, **k: calls.append(a) or 0)
    answer.update(ready=False, error="Connection refused", tools=[])
    result = invoke("browser-use")
    assert result.exit_code == 1 and "install it by hand" in result.output.lower() and "README" in result.output
    assert "http" not in result.output.replace("--port", "")  # no invented address
    assert calls == [] and settings().section("connectors") == {}


def _installing(cli, monkeypatch, reply: str):
    from jarvis.runtime import connectors
    invoke, settings, probes, answer, tmp_path = cli
    monkeypatch.setattr(connectors, "BROWSER_PILOT_REPOSITORY", "https://example.com/browser-pilot.git")
    monkeypatch.setattr("jarvis.cli.sys.platform", "darwin")
    monkeypatch.setattr("jarvis.cli.time.sleep", lambda seconds: None)
    monkeypatch.setattr("jarvis.cli.shutil.which", lambda name, *rest, **options: f"/usr/bin/{name}")  # git is there
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_call(command, **options):
        calls.append((command, options))
        if command[0] == "git":
            (Path(command[-1]) / "extension").mkdir(parents=True)
        else:
            answer.update(ready=True, error="", tools=["open", "status"])  # the install script started the bridge
        return 0

    monkeypatch.setattr("jarvis.cli.subprocess.call", fake_call)
    answer.update(ready=False, error="Connection refused", tools=[])
    runner = CliRunner()
    from jarvis.cli import main
    result = runner.invoke(main, ["browser-use"], input=reply, catch_exceptions=False)
    return result, calls, settings, tmp_path


def test_browser_use_installs_after_a_yes(cli, monkeypatch):
    result, calls, settings, tmp_path = _installing(cli, monkeypatch, "y\n")
    target = tmp_path / "data" / "browser-pilot"
    assert "git clone --depth 1 https://example.com/browser-pilot.git" in result.output and "install.sh" in result.output
    assert [c[0] for c in calls] == [["git", "clone", "--depth", "1", "https://example.com/browser-pilot.git", str(target)],
                                     ["sh", str(target / "scripts" / "install.sh")]]
    assert result.exit_code == 0, result.output
    assert settings().section("connectors")["browser"] == {"url": "http://127.0.0.1:8790/mcp"}
    assert str(target / "extension") in result.output


def test_browser_use_installs_nothing_after_a_no(cli, monkeypatch):
    result, calls, settings, _ = _installing(cli, monkeypatch, "n\n")
    assert result.exit_code == 1 and "Nothing was installed" in result.output
    assert calls == [] and settings().section("connectors") == {}


def test_browser_use_with_a_stopped_bridge_says_how_to_start_it(cli):
    invoke, settings, probes, answer, tmp_path = cli
    bridge = tmp_path / "share" / "browser-pilot" / "bridge.py"
    bridge.parent.mkdir(parents=True)
    bridge.write_text("")
    answer.update(ready=False, error="Connection refused", tools=[])
    result = invoke("browser-use")
    assert result.exit_code == 1 and f"python3 {bridge} --port 8790" in result.output
    assert settings().section("connectors")["browser"] == {"url": "http://127.0.0.1:8790/mcp"}


def test_computer_enable_and_disable(cli):
    invoke, settings, *_ = cli
    assert computer.is_enabled(settings().section("computer")) is False
    result = invoke("computer", "enable")
    assert result.exit_code == 0 and "Computer use is on" in result.output and "pauses" in result.output
    assert settings().section("computer")["enabled"] is True
    assert invoke("computer", "disable").exit_code == 0
    assert settings().section("computer")["enabled"] is False


def test_computer_check_reports_size_scale_and_permissions(cli, monkeypatch):
    invoke, *_ = cli
    backend = FakeBackend(points=(1440, 900), scale=2.0)
    monkeypatch.setattr(computer, "RealBackend", lambda: backend)
    monkeypatch.setattr(computer, "platform_family", lambda platform=None: "linux")
    monkeypatch.setattr(computer, "permission_problem", lambda acting: None)
    result = invoke("computer", "check")
    assert result.exit_code == 0, result.output
    assert "1440x900" in result.output and "2880x1800" in result.output and "scale 2" in result.output
    assert "1280x800" in result.output and "Input control permitted: yes" in result.output
    assert backend.log == []  # nothing was clicked, typed or pressed


def test_server_offers_browser_pilot_as_a_preset(services, tmp_path):
    from fastapi.testclient import TestClient

    from jarvis.server.app import create_app
    with TestClient(create_app(services, cwd=str(tmp_path))) as client:
        presets = client.get("/api/connectors/presets").json()["presets"]
    assert presets["browser"]["url"] == "http://127.0.0.1:8790/mcp"
