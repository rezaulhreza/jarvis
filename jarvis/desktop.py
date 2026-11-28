"""The desktop app: the web UI in a native window.

The window uses the system web view (WebKit on macOS, WebView2 on Windows, GTK
or Qt on Linux), so nothing is bundled and there is no browser tab. The server
runs inside this process on a free local port and stops when the window closes.
"""

from __future__ import annotations

import importlib.util
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import cookie_import
from .browser_view import ImportedSites, web_page

_LOCAL_PAGE_HOSTS = {"localhost", "127.0.0.1", "::1"}
_WEBVIEW2 = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"


class WindowApi:
    """What the page in the window can call, as ``window.pywebview.api.<name>()``.

    pywebview exposes the public methods only, so the window itself stays out of reach. Only the Jarvis window has
    this bridge: pages in the Browser pane and in windows it opens do not.
    """

    def __init__(self, folder_dialog: int, webview: Any = None, app_url: str = "", browser: Any = None,
                 imported: ImportedSites | None = None, save_dialog: int | None = None):
        self._folder_dialog = folder_dialog
        self._save_dialog = save_dialog
        self._webview = webview
        self._window: Any = None
        self._app_url = app_url
        self._browser = browser  # the Browser pane's own web view, on macOS
        self._imported = imported

    def open_page(self, url: str) -> bool:
        """Open a web page in a window of its own, for the Browser pane where it cannot show the page itself."""
        if self._webview is None or not web_page(url):
            return False
        self._webview.create_window(urlparse(url).netloc, url, width=1100, height=760)
        return True

    def open_in_browser(self, url: str) -> bool:
        """Open a page of this machine (an artifact, a file preview) in the system's own browser."""
        return local_page(url) and bool(webbrowser.open(str(url)))

    def save_file(self, name: str, text: str) -> str | None:
        """Save a text (an artifact) where the user picks in the system's save dialog. The path, or None."""
        if self._window is None or self._save_dialog is None:
            return None
        chosen = self._window.create_file_dialog(self._save_dialog, save_filename=Path(str(name)).name)
        if not chosen:
            return None
        path = Path(chosen if isinstance(chosen, str) else chosen[0])
        path.write_text(str(text), encoding="utf-8")
        return str(path)

    def pick_folder(self) -> str | None:
        """Open the system's own folder dialog. The chosen folder, or None when the user cancels."""
        if self._window is None:
            return None
        chosen = self._window.create_file_dialog(self._folder_dialog)
        if not chosen:
            return None
        return str(chosen if isinstance(chosen, str) else chosen[0])

    # --- the Browser pane ------------------------------------------------------------

    def browser_info(self) -> dict[str, bool]:
        """What the Browser pane can do here: show any site in the pane, and import cookies."""
        return {"embedded": self._browser is not None, "cookies": self._browser is not None}

    def browser_open(self, url: str, rect: dict[str, float]) -> bool:
        return self._browser is not None and self._from_app() and self._browser.open(url, rect)

    def browser_place(self, rect: dict[str, float]) -> None:
        if self._browser is not None:
            self._browser.place(rect)

    def browser_hide(self) -> None:
        if self._browser is not None:
            self._browser.hide()

    def browser_go(self, action: str) -> None:
        if self._browser is not None:
            self._browser.go(action)

    def browser_state(self) -> dict[str, Any]:
        return self._browser.state() if self._browser is not None else {}

    # --- cookie import: the values never come back to the page ----------------------------

    def cookie_sources(self) -> list[dict[str, str]]:
        """The user's browsers that have cookies: names only."""
        if self._browser is None or not self._from_app():
            return []
        return [source.public() for source in cookie_import.find_sources()]

    def cookie_sites(self, source_id: str) -> dict[str, Any]:
        """The sites that have cookies in one browser, with a count each. No values."""
        source = self._source(source_id)
        if source is None:
            return {"error": "Jarvis cannot find that browser any more."}
        try:
            return {"sites": cookie_import.list_sites(source)}
        except (cookie_import.CookieError, sqlite3.Error) as exc:
            return {"error": str(exc) if isinstance(exc, cookie_import.CookieError) else "Jarvis cannot read that browser's cookies."}

    def cookie_import(self, source_id: str, sites: list[str]) -> dict[str, Any]:
        """Copy the cookies of the chosen sites into the Browser pane, after the user confirms in a system dialog."""
        source = self._source(source_id)
        chosen = sorted({str(site) for site in sites or [] if str(site).strip()})
        if source is None or not chosen:
            return {"error": "Choose a browser and at least one site."}
        listed = ", ".join(chosen[:8]) + (f" and {len(chosen) - 8} more" if len(chosen) > 8 else "")
        if not self._window.create_confirmation_dialog(
                "Import cookies",
                f"Copy the cookies for {listed} from {source.name} into the Jarvis browser? "
                "You will be signed in to these sites in the Browser pane."
                + (" macOS asks for access to the browser's key next." if source.kind == "chromium" else "")):
            return {"cancelled": True}
        try:
            cookies, skipped = cookie_import.read_cookies(source, chosen)
        except (cookie_import.CookieError, sqlite3.Error) as exc:
            return {"error": str(exc) if isinstance(exc, cookie_import.CookieError) else "Jarvis cannot read that browser's cookies."}
        imported = self._browser.add_cookies(cookies)
        if self._imported is not None:
            self._imported.add(chosen)
        return {"imported": imported, "skipped": skipped + len(cookies) - imported}

    def cookie_clear(self) -> dict[str, Any]:
        """Delete the cookies of the sites the user imported, from the Browser pane only."""
        if self._browser is None or not self._from_app() or self._imported is None:
            return {"error": "Cookie import works in the desktop app on macOS."}
        sites = self._imported.load()
        if not sites:
            return {"removed": 0}
        if not self._window.create_confirmation_dialog(
                "Clear imported cookies",
                f"Delete the cookies for {', '.join(sorted(sites))} from the Jarvis browser? You will be signed out of "
                "these sites in the Browser pane. Your own browser does not change."):
            return {"cancelled": True}
        removed = self._browser.remove_cookies(sites)
        self._imported.clear()
        return {"removed": removed}

    def _source(self, source_id: str) -> cookie_import.Source | None:
        if self._browser is None or not self._from_app():
            return None
        return next((source for source in cookie_import.find_sources() if source.id == source_id), None)

    def _from_app(self) -> bool:
        """True while the Jarvis window shows the Jarvis UI, not a page it was sent to."""
        if self._window is None or not self._app_url:
            return False
        try:
            current = str(self._window.get_current_url() or "")
        except Exception:  # noqa: BLE001 - the window is closing
            return False
        return current == self._app_url or current.startswith(self._app_url + "/")


def local_page(url: str) -> bool:
    """True for an http or https address on this machine. The Browser pane opens nothing else."""
    try:
        parsed = urlparse(str(url))
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and parsed.hostname in _LOCAL_PAGE_HOSTS


def _folder_dialog(webview: Any) -> int:
    """The folder dialog type: ``FileDialog.FOLDER`` in pywebview 5 and later, ``FOLDER_DIALOG`` before."""
    kind = getattr(webview, "FileDialog", None)
    return int(kind.FOLDER) if kind is not None else int(webview.FOLDER_DIALOG)


def _save_dialog(webview: Any) -> int | None:
    """The save dialog type, the same way. None when this pywebview has none: saving then downloads."""
    value = getattr(getattr(webview, "FileDialog", None), "SAVE", None) or getattr(webview, "SAVE_DIALOG", None)
    return int(value) if value is not None else None


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _adopt_shell_path() -> None:
    """Give the app the PATH of the user's login shell.

    A double-clicked app on macOS or Linux gets a bare PATH, so tools from Homebrew,
    nvm and the like would be missing from the commands the agent runs.
    """
    if os.name != "posix":
        return
    shell = os.environ.get("SHELL") or "/bin/sh"
    try:
        result = subprocess.run([shell, "-ilc", "printf %s \"$PATH\""], capture_output=True, text=True, timeout=5,
                                stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return
    path = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
    if result.returncode == 0 and "/" in path:
        os.environ["PATH"] = path


def _has_webview2() -> bool:
    """True when the Edge WebView2 Runtime is installed. Microsoft documents these registry keys for the check."""
    import winreg
    keys = ((winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\{_WEBVIEW2}"),
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\{_WEBVIEW2}"),
            (winreg.HKEY_CURRENT_USER, rf"Software\{_WEBVIEW2}"))
    for root, path in keys:
        try:
            with winreg.OpenKey(root, path) as key:
                version = str(winreg.QueryValueEx(key, "pv")[0])
        except OSError:
            continue
        if version and version != "0.0.0.0":
            return True
    return False


def _web_view_help() -> str:
    """What to install so that the window can open on this system."""
    if sys.platform == "win32":
        return ("The desktop window needs the Microsoft Edge WebView2 Runtime. Install it from "
                "https://developer.microsoft.com/microsoft-edge/webview2/ and start Jarvis again. "
                "`jarvis web` works without it.")
    if sys.platform == "darwin":
        return "Install pywebview again with `pip install --force-reinstall pywebview`."
    return ("The desktop window needs a web view, and this system has none. Install one with "
            "`pip install 'pywebview[qt]'` and start Jarvis again. `jarvis web` works without it.")


def _web_view_problem() -> str | None:
    """Why the window cannot open on this system, with the fix. None when nothing is missing."""
    if sys.platform == "darwin":
        return None  # WebKit is part of macOS, and pywebview installs its bindings
    if sys.platform == "win32":
        forced_qt = os.environ.get("PYWEBVIEW_GUI", "").lower() == "qt"
        return None if forced_qt or _has_webview2() else _web_view_help()
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return "The desktop window needs a graphical session, and this one has no display. Use `jarvis web` or `jarvis`."
    if any(importlib.util.find_spec(module) for module in ("gi", "qtpy")):
        return None
    return _web_view_help()


def _download_voice(window: Any, title: str) -> None:
    """On a first launch, download the built-in voice in the background. The window title shows the progress."""
    from .runtime import local_voice
    from .runtime.config import Settings

    def show(info: dict[str, Any]) -> None:
        if info["state"] == "downloading":
            percent = info["download"]["done"] * 100 // max(1, info["download"]["total"])
            window.set_title(f"{title} · Downloading voice {percent}%")
        elif info["state"] == "failed":
            window.set_title(f"{title} · Voice download failed, see Settings")
        else:
            window.set_title(title)

    local_voice.autostart(Settings().section("voice"), show)


def launch(port: int = 0, cwd: str | None = None) -> None:
    try:
        import webview
    except ImportError as exc:
        raise RuntimeError("The desktop window needs pywebview: pip install 'jarvis-ai-assistant[desktop]'") from exc
    problem = _web_view_problem()
    if problem:
        raise RuntimeError(problem)
    import uvicorn

    from . import __version__
    from .server.app import create_app, web_dist

    if web_dist() is None:
        raise RuntimeError("The web UI is not built. Run: cd web && npm install && npm run build")
    _adopt_shell_path()
    port = port or _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(cwd=cwd), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):  # wait for the server before the window asks for the page
        try:  # a plain connection, because an HTTP request could go to a system proxy that cannot reach this machine
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        except OSError:
            time.sleep(0.1)
    else:
        raise RuntimeError("The local server did not start.")
    api = WindowApi(_folder_dialog(webview), webview, url, save_dialog=_save_dialog(webview))
    api._window = webview.create_window(f"Jarvis {__version__}", url, width=1240, height=820, min_size=(720, 520),
                                        text_select=True, js_api=api)
    if sys.platform == "darwin":
        from .browser_view import MacBrowser
        from .runtime.config import data_dir

        api._browser = MacBrowser(api._window)
        api._imported = ImportedSites(data_dir() / "browser" / "imported-sites.json")
    _download_voice(api._window, f"Jarvis {__version__}")
    try:
        webview.start()
    except webview.WebViewException as exc:  # the web view is there but pywebview could not load it
        raise RuntimeError(f"The desktop window could not open: {exc}\n{_web_view_help()}") from exc
    finally:
        server.should_exit = True
        thread.join(timeout=5)
