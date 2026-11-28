# Install

Jarvis needs Python 3.10 or newer. The web UI and the desktop window also need Node.js with npm. Without npm, the terminal UI still works.

If you have a Jarvis from 0.3 or before, follow [upgrading from 0.3](../CHANGELOG.md#upgrading-from-03) first.

## With the install script

On macOS and Linux:

```bash
git clone https://github.com/rezaulhreza/jarvis.git
cd jarvis
./install.sh
```

On Windows, in PowerShell:

```powershell
git clone https://github.com/rezaulhreza/jarvis.git
cd jarvis
powershell -ExecutionPolicy Bypass -File install.ps1
```

The script makes a virtual environment in the `.venv` folder, installs Jarvis with every extra in `all`, downloads the built-in [voice](voice.md), and builds the web UI. To leave the voice out, set `JARVIS_NO_VOICE_DOWNLOAD=1` first.

## By hand

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
cd web && npm install && npm run build
```

## Extras

The core install (`pip install -e .`) is small. It is enough for local models and for every OpenAI-compatible provider. Add an extra for each other part you want:

| Extra | Adds |
|---|---|
| `anthropic` | The Anthropic API |
| `claude` | The Claude subscription |
| `connectors` | MCP servers |
| `computer` | [Computer use](computer-use.md) (not part of `all`) |
| `desktop` | The desktop window |
| `pdf` | PDF reading |
| `search` | The built-in web search |
| `voice` | The built-in [voice](voice.md) |
| `all` | All of the above except `computer` |

For example, `pip install -e ".[all,computer]"`.

## A desktop app you can double-click

`jarvis app` opens Jarvis in its own window from a terminal. To build an app for macOS, Windows or Linux:

```bash
pip install -e ".[anthropic,connectors,desktop,pdf,search,voice]" pyinstaller pillow
(cd web && npm ci && npm run build)
pyinstaller packaging/jarvis.spec --noconfirm
```

The app is in `dist/Jarvis.app` on macOS and in `dist/Jarvis/` elsewhere. It downloads the voice the first time you open it. The `Desktop app` workflow on GitHub builds all three when you push a version tag. These builds are not signed.
