"""Run the two demo chats for real, in the terminal UI, so the screenshots show what a model wrote.

    JARVIS_DATA_DIR=<empty folder> python scripts/screenshots/generate.py /Users/Shared/atlas-notes

Use a fresh data folder: the chats are saved there, and the web and desktop pictures read them from it.
"""
import asyncio
import os
import sys
from pathlib import Path

from jarvis.tui.app import JarvisApp

PROMPTS = [
    "Read the meeting notes and tell me what we still owe the venue as a table, then update the budget file.",
    "Fix the failing date test and run the tests.",
]


async def run(folder: str, prompt: str) -> None:
    app = JarvisApp(cwd=folder, overrides={"permission_mode": "bypass"})
    async with app.run_test(size=(120, 36)) as pilot:
        app.composer.load_text(prompt)
        await pilot.press("enter")
        await pilot.pause(1)
        for _ in range(600):
            await pilot.pause(0.5)
            if app.turn is None:
                break
        print(app.session_id, (app._last_answer or "")[:2000], sep="\n", end="\n\n")


async def main(folder: str) -> None:
    for prompt in PROMPTS:
        await run(folder, prompt)
    # The subscription's usage limits belong to the account that ran the chats: keep them out of the pictures.
    Path(os.environ["JARVIS_DATA_DIR"], "usage.json").write_text("{}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "/Users/Shared/atlas-notes"))
