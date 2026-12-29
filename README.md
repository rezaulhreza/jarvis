<p align="center">
  <img src="assets/banner.png" alt="Jarvis" />
</p>

<p align="center">
  One AI agent on your own computer, for whatever you want done.
</p>

Jarvis does research on the web, works with your files and your own documents, writes code, and remembers what it learns about you. When you turn them on, it can also work in your Chrome, use your screen, and listen and speak. It can work with your Gmail, calendar and files in Google Workspace, and you can talk to it on Telegram from your phone.

The code is small and plain, so you can read it, learn how an agent works, and build your own on top of it.

Use a local model, a Claude or ChatGPT subscription you already have, or an API key. Your chats, notes and settings stay in plain files on your disk.

The pictures below show Jarvis in a small example project. The web app answers a question from meeting notes, the terminal UI fixes a failing test, and the desktop app shows its home screen.

<img src="assets/web.png" alt="The Jarvis web app in the dark theme. A chat answers what a school trip still owes its venue, with a table of amounts and due dates." width="100%" />

<p>
  <img src="assets/terminal.png" alt="The Jarvis terminal UI after it fixed a failing date test. The tool calls are listed above a short report of the cause and the test results." width="49%" />
  <img src="assets/desktop.png" alt="The Jarvis desktop app on its home screen, with the New chat and Open project buttons and one recent project." width="49%" />
</p>

## Install

You need Python 3.10 or newer, and Node.js for the web UI.

```bash
git clone https://github.com/rezaulhreza/jarvis.git
cd jarvis
./install.sh
```

On Windows, run `powershell -ExecutionPolicy Bypass -File install.ps1` in place of `./install.sh`. To install by hand or pick extras, see [docs/install.md](docs/install.md).

## Start

```bash
source .venv/bin/activate
jarvis providers    # see which models are ready
jarvis              # terminal UI
```

On first run, Jarvis uses the first model that is ready.

## Three ways to use it

```bash
jarvis              # terminal UI
jarvis web          # web UI at http://localhost:7777
jarvis app          # desktop window
jarvis -p "Summarise the notes in this folder"   # one answer, then exit
```

All three share your chats and settings. The terminal UI keys are in [docs/using-jarvis.md](docs/using-jarvis.md).

Open a folder as a project to keep its chats together. `jarvis -C <path>` starts Jarvis in that folder, and [docs/projects.md](docs/projects.md) shows how to open one in each interface.

## Models

Local models need no key and no account. Start Ollama, LM Studio or llama.cpp, load a model, and Jarvis finds it. Any other OpenAI-compatible server works too.

To use a subscription, sign in with its own app:

```bash
jarvis login claude
jarvis login chatgpt
```

Jarvis never sees or keeps your sign-in. For an API provider, set its key in the environment or with `jarvis config set <provider> api_key`.

```bash
jarvis models                 # list the models of every ready provider
jarvis use ollama/qwen3       # set the default model
jarvis -m claude/opus         # use another model for one chat
```

[docs/providers.md](docs/providers.md) lists every provider and every way to connect one, including ACP agents such as OpenCode and Gemini CLI.

## Permissions

In `auto` mode, which is the default, Jarvis reads files, edits files in the working folder and runs read-only commands without asking. It asks before any other command and before it writes outside the working folder. It also asks before it changes a file that can control what runs, such as the settings of Claude Code or git, wherever that file is. In `bypass` mode it never asks, so use it only where a mistake costs little. Pick the mode with `/mode` in a chat or `--mode` on the command line.

## More

- [Install](docs/install.md) covers installing by hand, the extras and the desktop app.
- [Using Jarvis](docs/using-jarvis.md) covers what it can do, undo and rewind, goals, workflows and your instruction files.
- [Projects](docs/projects.md) keep the chats of one folder together.
- [Files and commands](docs/tools.md) explains how Jarvis reads, changes and searches files and runs commands.
- [Providers](docs/providers.md) lists every way to connect a model.
- [Skills, knowledge and connectors](docs/skills-and-connectors.md) shows how to add skills, your own documents and MCP servers.
- [Browser](docs/browser.md) lets Jarvis work in web pages in your own Chrome.
- [Computer use](docs/computer-use.md) lets Jarvis see your screen and use the mouse and keyboard.
- [Voice](docs/voice.md) lets you talk to Jarvis and hear its answers, with a free voice that runs on your computer.
- [Telegram](docs/telegram.md) lets you use Jarvis from your phone.
- [Google Workspace](docs/google.md) lets Jarvis work with your mail, calendar, files and documents.
- [Hooks](docs/hooks.md) run your own commands before and after a tool.
- [Settings](docs/settings.md) covers the settings file, your data folder and security.
- [Architecture](docs/architecture.md) shows how the parts fit together.

## How it works and how to extend it

[docs/architecture.md](docs/architecture.md) follows one message from the interface to the model and back, and is the place to start reading the code. [EXTENDING.md](EXTENDING.md) shows how to add a skill, a connector, a provider, a tool or a hook. Skills, connectors and hooks need no code.

To work on Jarvis itself:

```bash
pip install -e ".[all,dev]"
pytest
ruff check jarvis tests
cd web && npm run dev      # web UI with hot reload; run `jarvis web --no-open` beside it
```

## Licence

MIT
