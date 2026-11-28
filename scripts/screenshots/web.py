"""Capture the web UI with headless Chrome, at 1440 by 900 and twice the pixel density, in the dark theme.

    python scripts/screenshots/web.py http://127.0.0.1:7795 "<chat title start>" out.png [script]

Start `jarvis web --port 7795 --no-open` against the demo data folder first. Chrome is driven over its
DevTools protocol, so nothing beyond the packages Jarvis already installs is needed.
"""
import asyncio
import base64
import json
import subprocess
import sys
import tempfile
import time

import httpx
import websockets

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PORT = 8995


class Page:
    def __init__(self, socket):
        self.socket, self.next_id = socket, 0

    async def send(self, method: str, **params):
        self.next_id += 1
        await self.socket.send(json.dumps({"id": self.next_id, "method": method, "params": params}))
        while True:
            reply = json.loads(await self.socket.recv())
            if reply.get("id") == self.next_id:
                return reply.get("result", {})

    async def run(self, script: str):
        result = await self.send("Runtime.evaluate", expression=script, awaitPromise=True, returnByValue=True)
        return result.get("result", {}).get("value")


async def capture(url: str, title: str, out: str, script: str = "") -> None:
    profile = tempfile.mkdtemp()
    chrome = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={profile}",
                               "--hide-scrollbars", "--no-first-run", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        targets = []
        for _ in range(50):
            try:
                targets = httpx.get(f"http://127.0.0.1:{PORT}/json").json()
                break
            except httpx.HTTPError:
                time.sleep(0.2)
        target = next(t for t in targets if t["type"] == "page")
        async with websockets.connect(target["webSocketDebuggerUrl"], max_size=None) as socket:
            page = Page(socket)
            await page.send("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=2, mobile=False)
            await page.send("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "dark"}])
            await page.send("Page.navigate", url=url)
            await asyncio.sleep(3)
            # Open the chat whose title starts with the given text, from the chat list.
            await page.run(f"""[...document.querySelectorAll('button')]
                .find(b => b.textContent.trim().startsWith({json.dumps(title)}))?.click()""")
            await asyncio.sleep(3)
            if script:  # for example, scroll the transcript to the part worth showing
                await page.run(script)
                await asyncio.sleep(1)
            shot = await page.send("Page.captureScreenshot", format="png")
            with open(out, "wb") as file:
                file.write(base64.b64decode(shot["data"]))
    finally:
        chrome.terminate()


if __name__ == "__main__":
    asyncio.run(capture(*sys.argv[1:5]))
