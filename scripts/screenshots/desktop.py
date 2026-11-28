"""Capture the desktop window on macOS: start `jarvis app`, find its window, save it with screencapture.

    JARVIS_DATA_DIR=<data> python scripts/screenshots/desktop.py /Users/Shared/atlas-notes out.png

The terminal that runs this needs the Screen Recording permission. The window is closed afterwards.
"""
import subprocess
import sys
import time
from pathlib import Path

import Quartz  # comes with pywebview on macOS


def window_id(pid: int) -> int | None:
    """The main window of the process. Matching by title alone could catch a browser tab called Jarvis."""
    windows = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID)
    for window in windows:
        if (window.get("kCGWindowOwnerPID") == pid and window.get("kCGWindowLayer") == 0
                and str(window.get("kCGWindowName") or "").startswith("Jarvis")):
            return int(window["kCGWindowNumber"])
    return None


def main(folder: str, out: str, wait: float = 8) -> None:
    jarvis = Path(sys.executable).with_name("jarvis")
    app = subprocess.Popen([str(jarvis), "-C", folder, "app", "--port", "8995"])
    try:
        found = None
        for _ in range(60):
            time.sleep(0.5)
            if (found := window_id(app.pid)) is not None:
                break
        if found is None:
            raise SystemExit("The Jarvis window did not open.")
        time.sleep(wait)  # let the page load and settle
        subprocess.run(["screencapture", "-x", "-o", "-l", str(found), out], check=True)
    finally:
        app.terminate()
        app.wait(10)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
