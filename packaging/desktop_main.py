"""Entry point of the packaged desktop app."""

import multiprocessing
import shutil
import subprocess
import sys
from pathlib import Path

from jarvis.desktop import launch
from jarvis.llm import tool_bridge
from jarvis.runtime.tools import child_env

TITLE = "Jarvis"


def _qt_dialog(message: str) -> bool:
    """The Linux app carries Qt for its window, so Qt can show the message too."""
    try:
        from qtpy.QtWidgets import QApplication, QMessageBox
    except Exception:  # Qt is not in this build, or it cannot load
        return False
    application = QApplication.instance() or QApplication(sys.argv[:1])  # noqa: F841 (a dialog needs an application)
    QMessageBox.critical(None, TITLE, message)
    return True


def show_error(message: str) -> None:
    """Show a message in a dialog of the system: a double-clicked app has no console to print to."""
    if sys.stderr:  # None in a Windows app without a console
        print(message, file=sys.stderr)
    try:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, TITLE, 0x10)  # 0x10 is the error icon
        elif sys.platform == "darwin":
            # The message goes in as an argument, so its quotes cannot change the script.
            script = ["-e", "on run argv", "-e", f'display alert "{TITLE}" message (item 1 of argv) as critical', "-e", "end run"]
            subprocess.run(["osascript", *script, message], capture_output=True, timeout=600)
        elif not _qt_dialog(message):
            for command in (["zenity", "--error", f"--title={TITLE}", f"--text={message}"],
                            ["kdialog", "--title", TITLE, "--error", message], ["xmessage", "-center", message]):
                if shutil.which(command[0]):
                    subprocess.run(command, capture_output=True, timeout=600, env=child_env())
                    break
    except Exception:  # the dialog is a courtesy: a failure here must not hide the real problem
        pass


def main() -> int:
    if sys.argv[1:] == ["--tool-bridge"]:  # an ACP agent starts the app as its line to Jarvis's shared tools
        tool_bridge.main()
        return 0
    # A double-clicked app starts in "/" (macOS) or the install folder, so chats start in the home folder.
    try:
        launch(cwd=str(Path.home()))
    except RuntimeError as problem:  # launch() raises this with a message for the user
        show_error(str(problem))
        return 1
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
