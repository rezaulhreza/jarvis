"""Computer use: Jarvis sees the screen and uses the mouse and keyboard.

One tool, ``computer``, with an ``action``. Every action that acts returns a new
screenshot. Coordinates are pixels of the latest screenshot sent to the model;
they are mapped back to screen points here (Retina scale, the main display's
origin). The tool is off until the user enables it, and every call is risk
``exec``, so in ``auto`` mode the user says yes first.

The back end sits behind a small interface (``Backend``) so tests use a fake.
The real one uses pyautogui for input and mss for capture, from the optional
``computer`` extra. Jarvis's own pointer is a small always-on-top window drawn by
a helper process (``python -m jarvis.runtime.computer pointer``): AppKit on
macOS, tkinter elsewhere. It moves to each target before the action.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

from .tools import Tool, ToolContext, ToolResult, schema

log = logging.getLogger("jarvis.computer")

ACTIONS = ("screenshot", "click", "double_click", "right_click", "move", "drag", "type", "key", "scroll", "wait")
ACTING = frozenset(ACTIONS) - {"screenshot"}
MAX_EDGE = 1280  # the long edge of a screenshot as the model gets it
JPEG_QUALITY = 70
TAKEOVER_SLACK = 6  # points the pointer may drift before Jarvis decides the user moved it
TYPE_CHUNK = 16  # characters typed between two checks for a stop or a take-over
MAX_TEXT = 4000
DEFAULTS: dict[str, Any] = {"enabled": False, "max_actions": 60, "pointer": True, "settle_seconds": 0.5}
INSTALL = "pip install 'jarvis-ai-assistant[computer]'"

# Words that mark a field for a secret. Jarvis never types into one; the user types it.
_SECRET_FIELD = re.compile(r"pass(word|code|phrase)|\bpin\b|\bcvv\b|\bcvc\b|security code|one[- ]time code|\b2fa\b|\botp\b", re.I)

# Key combinations Jarvis refuses: they lock the screen, log out, shut down, restart or erase.
# Keys are canonical names (see ``parse_keys``), compared as sets.
BLOCKED_KEYS: dict[str, list[tuple[frozenset[str], str]]] = {
    "darwin": [
        (frozenset({"ctrl", "cmd", "q"}), "locks the screen"),
        (frozenset({"cmd", "shift", "q"}), "logs out"),
        (frozenset({"cmd", "alt", "shift", "q"}), "logs out"),
        (frozenset({"ctrl", "cmd", "eject"}), "restarts the Mac"),
        (frozenset({"ctrl", "alt", "cmd", "eject"}), "shuts down the Mac"),
        (frozenset({"ctrl", "eject"}), "opens the shut down dialog"),
        (frozenset({"cmd", "shift", "backspace"}), "empties the Bin"),
        (frozenset({"cmd", "alt", "shift", "backspace"}), "empties the Bin"),
        (frozenset({"cmd", "alt", "backspace"}), "deletes files at once, without the Bin"),
    ],
    "win32": [
        (frozenset({"win", "l"}), "locks the computer"),
        (frozenset({"ctrl", "alt", "delete"}), "opens the security screen (lock, sign out, shut down)"),
        (frozenset({"shift", "delete"}), "deletes files at once, without the Recycle Bin"),
    ],
    "linux": [
        (frozenset({"win", "l"}), "locks the screen"),
        (frozenset({"ctrl", "alt", "l"}), "locks the screen"),
        (frozenset({"ctrl", "alt", "delete"}), "logs out or restarts"),
        (frozenset({"ctrl", "alt", "backspace"}), "ends the graphical session"),
        (frozenset({"shift", "delete"}), "deletes files at once, without the Bin"),
    ],
}
# Keys that switch the computer off or put it to sleep, refused on every system.
_POWER_KEYS = frozenset({"power", "sleep", "eject", "shutdown", "logoff", "lock"})

_ALIASES = {
    "command": "cmd", "meta": "cmd", "super": "win", "windows": "win", "control": "ctrl", "option": "alt", "opt": "alt",
    "return": "enter", "escape": "esc", "spacebar": "space", "page_up": "pageup", "page_down": "pagedown",
    "pgup": "pageup", "pgdn": "pagedown", "arrowup": "up", "arrowdown": "down", "arrowleft": "left", "arrowright": "right",
    "del": "delete", "forwarddelete": "forward_delete", "forward_delete": "forward_delete",
}


def platform_family(platform: str | None = None) -> str:
    platform = platform or sys.platform
    if platform == "darwin" or platform.startswith("win"):
        return "darwin" if platform == "darwin" else "win32"
    return "linux"


def parse_keys(keys: str, platform: str | None = None) -> list[str]:
    """``"cmd+shift+t"`` as canonical names. The system key is ``cmd`` on macOS and ``win`` elsewhere.

    On a Mac keyboard the key labelled delete is backspace, so ``delete`` means backspace there.
    """
    family = platform_family(platform)
    out = []
    for raw in re.split(r"\s*\+\s*", keys.strip().lower()):
        if not raw:
            continue
        name = _ALIASES.get(raw, raw)
        if name in ("cmd", "win"):
            name = "cmd" if family == "darwin" else "win"
        if family == "darwin" and name == "delete":
            name = "backspace"
        if name == "forward_delete":
            name = "delete"
        out.append(name)
    return out


def blocked(keys: list[str], platform: str | None = None) -> str | None:
    """Why a key combination is refused, or None."""
    pressed = frozenset(keys)
    if pressed & _POWER_KEYS:
        return "switches the computer off, locks it or puts it to sleep"
    for combination, reason in BLOCKED_KEYS[platform_family(platform)]:
        if pressed == combination:
            return reason
    return None


# --- screenshots and coordinates ---------------------------------------------

@dataclass(slots=True)
class Capture:
    """A raw capture of the main display. ``left``, ``top``, ``width`` and ``height`` are in input
    coordinates (points on macOS, pixels elsewhere); the image is in physical pixels."""

    image: Any  # a PIL image
    left: float
    top: float
    width: float
    height: float


@dataclass(slots=True)
class Shot:
    """A screenshot as the model got it, and how its pixels map to the screen."""

    width: int
    height: int
    left: float
    top: float
    scale_x: float  # screenshot pixels per input point
    scale_y: float
    native: float  # physical pixels per point of the display: 2.0 on a Retina display
    data: str
    media_type: str = "image/jpeg"

    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        return self.left + x / self.scale_x, self.top + y / self.scale_y

    def to_image(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.left) * self.scale_x, (y - self.top) * self.scale_y


def fit(width: int, height: int, limit: int = MAX_EDGE) -> tuple[int, int]:
    """The size a screenshot is scaled down to: the long edge at most ``limit``."""
    factor = min(1.0, limit / max(width, height))
    return max(1, round(width * factor)), max(1, round(height * factor))


def make_shot(capture: Capture, limit: int = MAX_EDGE) -> Shot:
    image = capture.image
    size = fit(image.width, image.height, limit)
    if size != (image.width, image.height):
        from PIL import Image
        image = image.resize(size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=JPEG_QUALITY)
    return Shot(size[0], size[1], capture.left, capture.top, size[0] / capture.width, size[1] / capture.height,
                capture.image.width / capture.width, base64.b64encode(buffer.getvalue()).decode())


# --- back ends ---------------------------------------------------------------

class Backend(Protocol):
    def capture(self) -> Capture: ...
    def position(self) -> tuple[float, float]: ...
    def move(self, x: float, y: float, duration: float) -> None: ...
    def click(self, x: float, y: float, button: str, count: int) -> None: ...
    def drag(self, x: float, y: float, to_x: float, to_y: float) -> None: ...
    def type(self, text: str) -> None: ...
    def press(self, keys: list[str]) -> None: ...
    def scroll(self, x: float, y: float, dx: int, dy: int) -> None: ...
    def check_key(self, name: str) -> bool: ...
    def check_text(self, text: str) -> str: ...  # characters that cannot be typed, empty when all can
    def permission_problem(self, acting: bool) -> str | None: ...


class SetupError(Exception):
    """Computer use cannot run here, with a message the user can act on."""


class RealBackend:
    """pyautogui for input, mss for capture."""

    def __init__(self) -> None:
        if platform_family() == "win32":
            _per_monitor_dpi()  # before pyautogui, whose import sets a weaker mode that cannot be changed later
        try:
            import mss
            import pyautogui
            from PIL import Image  # noqa: F401
        except ImportError as exc:
            raise SetupError(f"Computer use needs extra packages: {INSTALL}") from exc
        except Exception as exc:  # pyautogui fails on import when there is no display
            raise SetupError(f"Computer use cannot start: {exc}. {_display_hint()}") from exc
        pyautogui.PAUSE = 0  # Jarvis waits where it needs to
        pyautogui.FAILSAFE = True  # the pointer in a screen corner stops everything
        self._gui = pyautogui
        self._mss = mss
        self._family = platform_family()

    def capture(self) -> Capture:
        from PIL import Image
        with self._mss.mss() as grabber:
            monitors = grabber.monitors[1:] or grabber.monitors
            # mss 10.2+ knows the primary display on Windows and Linux. macOS lists the main display first, at (0, 0).
            main = getattr(grabber, "primary_monitor", None) or next(
                (m for m in monitors if m["left"] == 0 and m["top"] == 0), monitors[0])
            raw = grabber.grab(main)
            image = Image.frombytes("RGB", raw.size, raw.rgb)
        return Capture(image, main["left"], main["top"], main["width"], main["height"])

    def position(self) -> tuple[float, float]:
        point = self._gui.position()
        return float(point[0]), float(point[1])

    def move(self, x: float, y: float, duration: float) -> None:
        self._gui.moveTo(x, y, duration=duration)

    def click(self, x: float, y: float, button: str, count: int) -> None:
        if count == 2:
            self._gui.doubleClick(x, y, button=button)  # carries the click count, so apps see one double click
        else:
            self._gui.click(x, y, button=button)

    def drag(self, x: float, y: float, to_x: float, to_y: float) -> None:
        self._gui.moveTo(x, y)
        self._gui.mouseDown(button="left")
        time.sleep(0.12)  # apps ignore a drag that starts at the same instant as the press
        # Drag events in small steps, so sliders and knobs follow. (moveTo would send plain moves on macOS.)
        self._gui.dragTo(to_x, to_y, duration=0.4, button="left", mouseDownUp=False)
        time.sleep(0.08)
        self._gui.mouseUp(button="left")

    def type(self, text: str) -> None:
        if self._family == "darwin":
            _type_unicode_mac(text)
        else:
            self._gui.write(text, interval=0.01)

    def press(self, keys: list[str]) -> None:
        names = [_gui_key(key, self._family) for key in keys]
        if len(names) == 1:
            self._gui.press(names[0])
        else:
            self._gui.hotkey(*names, interval=0.03)

    def scroll(self, x: float, y: float, dx: int, dy: int) -> None:
        self._gui.moveTo(x, y)
        # One notch: 120 wheel units on Windows (pyautogui passes the number through), about three lines on macOS.
        unit = {"win32": 120, "darwin": 3}.get(self._family, 1)
        if dy:
            self._gui.scroll(dy * unit)
        if not dx:
            return
        if self._family == "win32":
            # pyautogui's hscroll scrolls vertically on Windows. Shift with the wheel scrolls sideways in most apps.
            self._gui.keyDown("shift")
            try:
                self._gui.scroll(-dx * unit)
            finally:
                self._gui.keyUp("shift")
        elif self._family == "darwin":
            # pyautogui's hscroll sends part of a leftward scroll to the right on macOS, so post the event here.
            import Quartz
            event = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 2, 0, -dx * unit)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        else:
            self._gui.hscroll(dx * unit)

    def check_key(self, name: str) -> bool:
        return _gui_key(name, self._family) in self._gui.KEYBOARD_KEYS

    def check_text(self, text: str) -> str:
        if self._family == "darwin":
            return ""  # macOS types any character
        known = set(self._gui.KEYBOARD_KEYS)
        return "".join(sorted({c for c in text if c not in known and c not in "\n\t"}))

    def permission_problem(self, acting: bool) -> str | None:
        return permission_problem(acting)


def _per_monitor_dpi() -> None:
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass  # older Windows: pyautogui sets the system-wide mode


def _gui_key(name: str, family: str) -> str:
    if name == "cmd":
        return "command"
    if name == "alt" and family == "darwin":
        return "option"
    return name


def _type_unicode_mac(text: str) -> None:
    """Type any text on macOS: each piece is sent as a Unicode string, so the keyboard layout does not matter."""
    import Quartz
    for number, line in enumerate(text.split("\n")):
        if number:
            for down in (True, False):
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, Quartz.CGEventCreateKeyboardEvent(None, 36, down))
        for start in range(0, len(line), TYPE_CHUNK):
            piece = line[start:start + TYPE_CHUNK]
            for down in (True, False):
                event = Quartz.CGEventCreateKeyboardEvent(None, 0, down)
                Quartz.CGEventKeyboardSetUnicodeString(event, len(piece.encode("utf-16-le")) // 2, piece)
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
            time.sleep(0.005)


# --- permissions -------------------------------------------------------------

def _host_app() -> str:
    """The app that macOS asks the permission for: the terminal, or the Jarvis app."""
    names = {"Apple_Terminal": "Terminal", "iTerm.app": "iTerm", "vscode": "Visual Studio Code", "WezTerm": "WezTerm",
             "ghostty": "Ghostty", "WarpTerminal": "Warp", "Hyper": "Hyper", "Tabby": "Tabby", "zed": "Zed"}
    program = os.environ.get("TERM_PROGRAM", "")
    if program:
        return names.get(program, program)
    return "the app that runs Jarvis (your terminal app, or the Jarvis app)"


def _mac_flags() -> tuple[bool | None, bool | None]:
    """(input permitted, screen recording permitted) on macOS, through the system frameworks. None: unknown."""
    import ctypes
    import ctypes.util

    def call(framework: str, name: str) -> bool | None:
        try:
            library = ctypes.cdll.LoadLibrary(ctypes.util.find_library(framework) or framework)
            function = getattr(library, name)
        except (OSError, AttributeError):
            return None
        function.restype = ctypes.c_bool
        return bool(function())

    return call("ApplicationServices", "AXIsProcessTrusted"), call("CoreGraphics", "CGPreflightScreenCaptureAccess")


def permission_problem(acting: bool) -> str | None:
    """What stops computer use on this system, with the fix, or None."""
    family = platform_family()
    if family == "darwin":
        can_act, can_see = _mac_flags()
        missing = [name for name, ok, needed in (("Screen Recording", can_see, True), ("Accessibility", can_act, acting))
                   if needed and ok is False]
        if missing:
            return mac_permission_text(missing)
        return None
    if family == "linux":
        return _display_hint() if (_wayland() or not os.environ.get("DISPLAY")) else None
    return None


def mac_permission_text(missing: list[str]) -> str:
    app = _host_app()
    panes = {"Accessibility": "System Settings > Privacy & Security > Accessibility",
             "Screen Recording": "System Settings > Privacy & Security > Screen & System Audio Recording "
                                 "(called Screen Recording before macOS 15)"}
    lines = [f"macOS has not given {app} the {' and '.join(missing)} permission"
             f"{'s' if len(missing) > 1 else ''}. Jarvis needs Screen Recording to see the screen and "
             "Accessibility to use the mouse and keyboard."]
    lines += [f"Open {panes[name]}, and switch on {app}." for name in missing]
    lines.append(f"Then quit {app} and open it again, so the change takes effect.")
    return " ".join(lines)


def _wayland() -> bool:
    return os.environ.get("XDG_SESSION_TYPE") == "wayland" or bool(os.environ.get("WAYLAND_DISPLAY"))


def _display_hint() -> str:
    if platform_family() != "linux":
        return ""
    if _wayland():
        return ("This is a Wayland session. Computer use needs X11: choose an Xorg session at the login screen "
                "(for example 'Ubuntu on Xorg').")
    if not os.environ.get("DISPLAY"):
        return "No X11 display was found (DISPLAY is not set). Run Jarvis inside the desktop session."
    return ""


# --- Jarvis's own pointer ----------------------------------------------------

class Pointer:
    """Starts the pointer helper on first use and tells it where Jarvis is about to act."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._process: subprocess.Popen | None = None

    def show(self, x: float, y: float, label: str = "") -> bool:
        if not self.enabled:
            return False
        try:
            if self._process is None or self._process.poll() is not None:
                self._process = subprocess.Popen(
                    [sys.executable, "-m", "jarvis.runtime.computer", "pointer"], stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
            assert self._process.stdin is not None
            self._process.stdin.write(json.dumps({"x": x, "y": y, "label": label[:60]}) + "\n")
            self._process.stdin.flush()
            return True
        except (OSError, ValueError) as exc:
            log.info("no pointer: %s", exc)
            self.enabled = False
            return False

    def close(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
        self._process = None


def _pointer_main() -> None:
    """The helper process: reads {"x", "y"} lines on stdin and draws the pointer there."""
    family = platform_family()
    try:
        if family == "darwin":
            _pointer_appkit()
        else:
            _pointer_tk(family)
    except Exception as exc:  # no GUI library: the system pointer still moves to each target
        log.info("pointer helper stopped: %s", exc)


ARROW = [(0, 0), (0, 25), (7, 19), (12, 30), (17, 28), (12, 17), (21, 17)]  # tip at the top left
_YELLOW = (1.0, 0.77, 0.19)
_SIZE = 34
_GAP = 2  # the window starts beside the target, so it never covers the point Jarvis clicks
_IDLE = 6.0  # seconds before the pointer hides


def _glide(start: tuple[float, float] | None, end: tuple[float, float], steps: int = 15) -> list[tuple[float, float]]:
    """The points from ``start`` to ``end``, easing in and out."""
    if start is None:
        return [end]
    out = []
    for step in range(1, steps + 1):
        t = step / steps
        t = 2 * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 2 / 2
        out.append((start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t))
    return out


def _pointer_appkit() -> None:
    import AppKit
    from Foundation import NSObject

    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)  # no Dock icon, never takes focus

    class ArrowView(AppKit.NSView):
        def drawRect_(self, rect):
            height = self.bounds().size.height
            path = AppKit.NSBezierPath.bezierPath()
            path.moveToPoint_((ARROW[0][0] + 1, height - ARROW[0][1] - 1))  # AppKit's y goes up
            for x, y in ARROW[1:]:
                path.lineToPoint_((x + 1, height - y - 1))
            path.closePath()
            AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(*_YELLOW, 1.0).setFill()
            path.fill()
            AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.1, 1.0).setStroke()
            path.setLineWidth_(1.5)
            path.stroke()

    style = AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel
    panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        ((0, 0), (_SIZE, _SIZE)), style, AppKit.NSBackingStoreBuffered, False)
    panel.setLevel_(AppKit.NSStatusWindowLevel)
    panel.setOpaque_(False)
    panel.setBackgroundColor_(AppKit.NSColor.clearColor())
    panel.setHasShadow_(True)
    panel.setIgnoresMouseEvents_(True)  # click-through
    panel.setSharingType_(AppKit.NSWindowSharingNone)  # left out of screenshots, so it hides nothing from the model
    panel.setCollectionBehavior_(AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                                 | AppKit.NSWindowCollectionBehaviorStationary
                                 | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary)
    panel.setContentView_(ArrowView.alloc().initWithFrame_(((0, 0), (_SIZE, _SIZE))))

    class Mover(NSObject):
        def place_(self, value):
            x, y, visible = value
            if not visible:
                panel.orderOut_(None)
                return
            screen = AppKit.NSScreen.screens()[0].frame().size.height  # the main display, where y is flipped
            panel.setFrameTopLeftPoint_((x + _GAP, screen - y - _GAP))
            panel.orderFrontRegardless()

        def finish_(self, _value):
            app.terminate_(None)

    mover = Mover.alloc().init()

    def send(selector: str, value: Any) -> None:
        mover.performSelectorOnMainThread_withObject_waitUntilDone_(selector, value, False)

    def read() -> None:
        _pointer_loop(lambda x, y: send("place:", (x, y, True)), lambda: send("place:", (0, 0, False)))
        send("finish:", None)

    threading.Thread(target=read, daemon=True).start()
    app.run()


def _pointer_tk(family: str) -> None:
    import tkinter

    if family == "win32":
        _per_monitor_dpi()  # the same pixels as the input back end
    root = tkinter.Tk()
    root.withdraw()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    key = "#ff00ff"
    canvas = tkinter.Canvas(root, width=_SIZE, height=_SIZE, highlightthickness=0, bg=key if family == "win32" else "#1a1a1a")
    canvas.pack()
    canvas.create_polygon([value + 1 for point in ARROW for value in point], fill="#ffc430", outline="#1a1a1a", width=2)
    if family == "win32":
        root.attributes("-transparentcolor", key)
        root.update_idletasks()
        _click_through_windows(root)
    moves: list[tuple[float, float] | None] = []
    lock = threading.Lock()

    def tick() -> None:
        with lock:
            pending = list(moves)
            moves.clear()
        for item in pending:
            if item is None:
                root.withdraw()
            else:
                root.geometry(f"+{int(item[0]) + _GAP}+{int(item[1]) + _GAP}")
                root.deiconify()
                root.lift()
        root.after(16, tick)

    def push(item: tuple[float, float] | None) -> None:
        with lock:
            moves.append(item)

    def read() -> None:
        _pointer_loop(lambda x, y: push((x, y)), lambda: push(None))
        root.after(0, root.destroy)

    threading.Thread(target=read, daemon=True).start()
    root.after(16, tick)
    root.mainloop()


def _click_through_windows(root: Any) -> None:
    import ctypes
    user32 = ctypes.windll.user32
    hwnd = user32.GetParent(root.winfo_id())
    layered, transparent, tool_window, no_activate = 0x80000, 0x20, 0x80, 0x8000000
    style = user32.GetWindowLongW(hwnd, -20)
    user32.SetWindowLongW(hwnd, -20, style | layered | transparent | tool_window | no_activate)
    user32.SetWindowDisplayAffinity(hwnd, 0x11)  # WDA_EXCLUDEFROMCAPTURE: left out of screenshots (Windows 10 2004+)


def _pointer_loop(place, hide) -> None:
    """Read targets from stdin and glide to each one. Hide after a few idle seconds. Ends at end of input."""
    import queue
    lines: queue.Queue[str | None] = queue.Queue()

    def reader() -> None:
        for line in sys.stdin:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    current: tuple[float, float] | None = None
    while True:
        try:
            line = lines.get(timeout=_IDLE)
        except queue.Empty:
            hide()
            current = None
            continue
        if line is None:
            return
        try:
            target = json.loads(line)
            end = (float(target["x"]), float(target["y"]))
        except (ValueError, KeyError, TypeError):
            continue
        for point in _glide(current, end):
            place(*point)
            time.sleep(0.016)
        current = end


# --- the tool ----------------------------------------------------------------

def settings_of(section: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(DEFAULTS)
    if isinstance(section, dict):
        merged.update({k: v for k, v in section.items() if k in DEFAULTS})
    return merged


def is_enabled(section: dict[str, Any] | None) -> bool:
    return settings_of(section)["enabled"] is True


_DESCRIPTION = (
    "See and use this computer's screen, mouse and keyboard. Start with action `screenshot`. Coordinates are pixels "
    "of the latest screenshot. Every other action returns a new screenshot: check it before the next step. "
    "The click, double_click, right_click and move actions take x, y; drag takes x, y, to_x, to_y; type takes text and "
    "field; key takes keys such as `enter`, `tab`, `esc`, `cmd+l`, `ctrl+c`; scroll takes direction and amount "
    "(1 to 10) at x, y; wait takes seconds. Prefer the browser tools for web pages when you have them. Never type a "
    "password or other secret: ask the user to type it. When a result says the user took over, stop and ask the user "
    "before you go on."
)


class Computer:
    """The state of computer use for one turn: the latest screenshot, the action count, the pointer."""

    def __init__(self, config: dict[str, Any] | None = None, backend: Backend | None = None,
                 pointer: Pointer | None = None):
        self.config = settings_of(config)
        self._backend = backend
        self.pointer = pointer if pointer is not None else Pointer(bool(self.config["pointer"]))
        self.shot: Shot | None = None
        self.actions = 0
        self._left_at: tuple[float, float] | None = None  # where Jarvis left the pointer
        self._lock = asyncio.Lock()  # sub-agents share the tool; one action at a time
        self._abort = threading.Event()

    @property
    def backend(self) -> Backend:
        if self._backend is None:
            self._backend = RealBackend()
        return self._backend

    def tool(self) -> Tool:
        string, number = {"type": "string"}, {"type": "number"}
        parameters = schema({
            "action": {**string, "enum": list(ACTIONS)},
            "x": {**number, "description": "Pixels from the left of the latest screenshot"},
            "y": {**number, "description": "Pixels from the top of the latest screenshot"},
            "to_x": {**number, "description": "drag: where to let go"},
            "to_y": number,
            "text": {**string, "description": "type: the text"},
            "field": {**string, "description": "type: the field the text goes into, in a few words"},
            "password_field": {"type": "boolean", "description": "type: true when the field is for a password or secret"},
            "keys": {**string, "description": "key: a key or a combination joined with +"},
            "direction": {**string, "enum": ["up", "down", "left", "right"]},
            "amount": {"type": "integer", "description": "scroll: 1 to 10, default 3"},
            "seconds": {**number, "description": "wait: 0.1 to 10"},
            "label": {**string, "description": "What this step does, in a few words"},
        }, ["action"])
        return Tool("computer", _DESCRIPTION, parameters, "exec", self.run, hosted=True)

    async def run(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        async with self._lock:
            limit = int(self.config["max_actions"])
            if self.actions >= limit:
                return ToolResult(f"This turn reached the limit of {limit} computer actions, so nothing was done. "
                                  "Stop and tell the user what is done and what is left.", True)
            self.actions += 1
            self._abort = threading.Event()
            try:
                return await asyncio.to_thread(self._perform, dict(arguments))
            except asyncio.CancelledError:
                self._abort.set()  # the worker stops before its next key or step
                raise

    # Everything below runs in a worker thread.

    def _perform(self, arguments: dict[str, Any]) -> ToolResult:
        action = arguments.get("action")
        if action not in ACTIONS:
            return ToolResult(f"action must be one of: {', '.join(ACTIONS)}.", True)
        try:
            backend = self.backend
            problem = backend.permission_problem(action in ACTING)
            if problem:
                return ToolResult(problem, True)
            if action == "screenshot":
                return self._look("The screen now.")
            if self.shot is None:
                return self._look("There was no screenshot yet, so nothing was done. This is the screen now: "
                                  "use its coordinates.", error=True)
            if self._user_moved():
                self.shot = None
                return ToolResult("The user took over: the pointer moved while Jarvis was working, so Jarvis paused "
                                  "and did not do this step. Stop and ask the user whether to go on.", True)
            done = self._act(action, arguments)
            if isinstance(done, ToolResult):
                return done
            settle = float(self.config["settle_seconds"])
            if settle > 0:
                time.sleep(settle)
            return self._look(done)
        except SetupError as exc:
            return ToolResult(str(exc), True)
        except Exception as exc:
            if type(exc).__name__ == "FailSafeException":
                self.shot = None
                return ToolResult("The user stopped computer use by moving the pointer into a corner of the screen. "
                                  "Stop and ask the user before you go on.", True)
            log.exception("computer action failed")
            return ToolResult(f"The {action} action failed: {exc}", True)

    def _point(self, arguments: dict[str, Any], x_key: str = "x", y_key: str = "y") -> tuple[float, float] | str:
        assert self.shot is not None
        x, y = arguments.get(x_key), arguments.get(y_key)
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return f"{arguments['action']} needs {x_key} and {y_key}."
        if not (0 <= x < self.shot.width and 0 <= y < self.shot.height):
            return f"({x}, {y}) is outside the screenshot, which is {self.shot.width}x{self.shot.height} pixels."
        return self.shot.to_screen(float(x), float(y))

    def _act(self, action: str, arguments: dict[str, Any]) -> str | ToolResult:
        backend = self.backend
        label = str(arguments.get("label") or action)
        if action == "wait":
            seconds = min(max(float(arguments.get("seconds") or 1), 0.1), 10)
            end = time.monotonic() + seconds
            while time.monotonic() < end and not self._abort.is_set():
                time.sleep(min(0.1, end - time.monotonic()))
            return f"Waited {seconds:g} s."
        if action == "type":
            text = arguments.get("text")
            if not isinstance(text, str) or not text:
                return ToolResult("type needs text.", True)
            field = str(arguments.get("field") or "")
            if arguments.get("password_field") is True or _SECRET_FIELD.search(field):
                return ToolResult("Jarvis never types into a password or secret field. Ask the user to type it.", True)
            if len(text) > MAX_TEXT:
                return ToolResult(f"type takes at most {MAX_TEXT} characters at a time.", True)
            missing = backend.check_text(text)
            if missing:
                return ToolResult(f"These characters cannot be typed on this system: {missing}", True)
            for start in range(0, len(text), TYPE_CHUNK):
                if self._abort.is_set():
                    return ToolResult("Stopped.", True)
                if start and self._user_moved():
                    self.shot = None
                    return ToolResult(f"The user took over after {start} of {len(text)} characters, so Jarvis paused. "
                                      "Stop and ask the user whether to go on.", True)
                backend.type(text[start:start + TYPE_CHUNK])
            return f"Typed {len(text)} characters" + (f" into {field}." if field else ".")
        if action == "key":
            keys = parse_keys(str(arguments.get("keys") or ""))
            if not keys:
                return ToolResult("key needs keys, for example enter or cmd+l.", True)
            reason = blocked(keys)
            if reason:
                return ToolResult(f"Jarvis does not press {'+'.join(keys)}: it {reason}. Ask the user to do it.", True)
            unknown = [key for key in keys if not backend.check_key(key)]
            if unknown:
                return ToolResult(f"Jarvis does not know the key name {', '.join(unknown)}.", True)
            backend.press(keys)
            self._left_at = backend.position()
            return f"Pressed {'+'.join(keys)}."

        if action == "scroll" and arguments.get("x") is None and arguments.get("y") is None:
            arguments = {**arguments, "x": self.shot.width / 2, "y": self.shot.height / 2}  # type: ignore[union-attr]
        target = self._point(arguments)
        if isinstance(target, str):
            return ToolResult(target, True)
        end = None
        if action == "drag":
            end = self._point(arguments, "to_x", "to_y")
            if isinstance(end, str):
                return ToolResult(end, True)
        if self.pointer.show(target[0], target[1], label):
            time.sleep(0.35)  # the user sees where Jarvis is about to act
        if self._abort.is_set():
            return ToolResult("Stopped.", True)
        backend.move(target[0], target[1], 0.25)
        x, y = arguments["x"], arguments["y"]
        if action in ("click", "double_click", "right_click"):
            backend.click(target[0], target[1], "right" if action == "right_click" else "left",
                          2 if action == "double_click" else 1)
            message = f"{action.replace('_', ' ').capitalize()} at ({x:g}, {y:g})."
        elif action == "move":
            message = f"Moved the pointer to ({x:g}, {y:g})."
        elif action == "drag":
            assert end is not None
            backend.drag(target[0], target[1], end[0], end[1])
            message = f"Dragged from ({x:g}, {y:g}) to ({arguments['to_x']:g}, {arguments['to_y']:g})."
        else:
            direction = arguments.get("direction") or "down"
            if direction not in ("up", "down", "left", "right"):
                return ToolResult("direction must be up, down, left or right.", True)
            amount = min(max(int(arguments.get("amount") or 3), 1), 10)
            dx = {"left": -amount, "right": amount}.get(direction, 0)
            dy = {"up": amount, "down": -amount}.get(direction, 0)
            backend.scroll(target[0], target[1], dx, dy)
            message = f"Scrolled {direction} by {amount} at ({x:g}, {y:g})."
        self._left_at = backend.position()
        return message

    def _user_moved(self) -> bool:
        if self._left_at is None:
            return False
        x, y = self.backend.position()
        return math.dist((x, y), self._left_at) > TAKEOVER_SLACK

    def _look(self, text: str, error: bool = False) -> ToolResult:
        backend = self.backend
        shot = make_shot(backend.capture())
        self.shot = shot
        self._left_at = backend.position()
        return ToolResult(f"{text} Screenshot {shot.width}x{shot.height} pixels.", error,
                          images=[{"media_type": shot.media_type, "data": shot.data}])

    def close(self) -> None:
        self.pointer.close()


def computer_tool(config: dict[str, Any] | None = None, backend: Backend | None = None,
                  pointer: Pointer | None = None) -> Tool:
    """A fresh tool, so each turn starts with no screenshot and a new action count."""
    return Computer(config, backend, pointer).tool()


def check() -> dict[str, Any]:
    """One screenshot and the permission state, for ``jarvis computer check``. Clicks and types nothing."""
    backend = RealBackend()
    report: dict[str, Any] = {"platform": platform_family(), "problems": []}
    if report["platform"] == "darwin":
        can_act, can_see = _mac_flags()
        report["input_permitted"], report["screen_permitted"] = can_act, can_see
        missing = [name for name, ok in (("Screen Recording", can_see), ("Accessibility", can_act)) if ok is False]
        if missing:
            report["problems"].append(mac_permission_text(missing))
    else:
        problem = permission_problem(True)
        report["input_permitted"] = None if problem else True
        if problem:
            report["problems"].append(problem)
        if report["platform"] == "win32":
            report["problems"].append("Windows does not let Jarvis use windows of apps that run as administrator, "
                                      "unless Jarvis also runs as administrator.")
    capture = backend.capture()
    shot = make_shot(capture)
    report.update({"display": (capture.width, capture.height), "origin": (capture.left, capture.top),
                   "captured": (capture.image.width, capture.image.height), "native_scale": shot.native,
                   "screenshot": (shot.width, shot.height), "scale": (shot.scale_x, shot.scale_y),
                   "pointer": backend.position()})
    return report


if __name__ == "__main__" and sys.argv[1:] == ["pointer"]:
    _pointer_main()
