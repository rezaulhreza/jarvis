"""Open a saved chat in the terminal UI, headless, and save the screen as SVG.

    HOME=/Users/Shared JARVIS_DATA_DIR=<data> python scripts/screenshots/terminal.py <session id> <folder> terminal.svg [rows]

HOME is set to the folder above the demo project, so the header shows the project as ~/atlas-notes.
"""
import asyncio
import sys
from pathlib import Path

from jarvis.tui.app import JarvisApp


async def main(session_id: str, folder: str, out: str, rows: str = "36") -> None:
    app = JarvisApp(cwd=folder, session_id=session_id)
    async with app.run_test(size=(120, int(rows))) as pilot:
        await pilot.pause(2)
        Path(out).write_text(app.export_screenshot(title="Jarvis"))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:5]))
