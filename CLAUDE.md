# CLAUDE.md

This file provides guidance for Claude Code when working with this repository.

## Project Overview

Jarvis is a local AI harness: one agent core behind a terminal UI, a web UI and a desktop window. Local AI comes first (Ollama, LM Studio, llama.cpp, any OpenAI-compatible server). Subscriptions (Claude, ChatGPT / Codex) and API providers use the same core.

The project is meant to stay small and need little upkeep. Prefer standard protocols over provider-specific code, and do not add a dependency to the core without a strong reason.

## Tech Stack

- **Backend**: Python 3.10+, FastAPI, Click, httpx
- **Terminal UI**: Textual
- **Frontend**: React 19, TypeScript, Tailwind CSS v4, Vite
- **Storage**: SQLite (sessions, full-text search, knowledge base)
- **Desktop**: pywebview (the web UI in a native window)

## Directory Structure

```
jarvis/
├── llm/              # Providers behind one streaming interface
│   ├── types.py          # Blocks, events, Request, ProviderError
│   ├── base.py           # The Provider interface
│   ├── catalog.py        # The known providers
│   ├── providers.json    # Every AI that can be added in settings
│   ├── pricing.py        # Cost and billing from what a provider reports
│   ├── prices.py         # Public API prices, for the estimates of the Usage tab
│   ├── convert.py        # Shared wire-format helpers, images in tool results
│   ├── openai_compat.py  # Every OpenAI-compatible server, local or cloud
│   ├── anthropic_api.py  # Anthropic API (official SDK)
│   ├── claude_code.py    # Claude subscription (Claude Agent SDK)
│   ├── codex.py          # ChatGPT subscription (codex app-server)
│   ├── acp.py            # Any Agent Client Protocol agent, over stdio
│   ├── tool_host.py      # Jarvis's shared tools for Codex and ACP agents (MCP, for one turn)
│   └── tool_bridge.py    # The same tools for an agent that knows only stdio servers
├── runtime/          # The agent
│   ├── agent.py          # Turn loop, approvals (decide), retries, compaction, goals
│   ├── tools.py          # Tool, core_tools(), shell, background jobs, web tools
│   ├── file_tools.py     # read_file, write_file, edit_file, list_dir
│   ├── search_tools.py   # glob, grep
│   ├── code_tool.py      # Code as a tool
│   ├── computer.py       # Computer use (screen, mouse, keyboard)
│   ├── connectors.py     # MCP servers, Browser Pilot
│   ├── hooks.py          # pre_tool, post_tool and on_stop hooks
│   ├── checkpoints.py    # Undo for file changes
│   ├── memory.py         # Memory files, skills, workflows
│   ├── media.py          # Speech and image generation
│   ├── local_voice.py    # Built-in speech to text and text to speech
│   ├── kokoro_text.py    # Text as Kokoro phonemes for the built-in voice
│   ├── transcript.py     # Transcript clean-up, replacements and vocabulary
│   ├── projects.py       # Projects (folders the user opened)
│   ├── prompts.py        # System prompt
│   ├── store.py          # Sessions and messages
│   ├── usage_report.py   # The numbers of the Usage tab
│   ├── services.py       # Wires everything together
│   └── config.py         # Settings file
├── knowledge/        # Document extraction, chunking, search
├── integrations/     # Other interfaces on the same agent
│   ├── google.py         # Google Workspace tool and sign-in state (gws, gwscli)
│   └── telegram.py       # Telegram bot (Bot API over httpx, long polling)
├── server/app.py     # REST API and WebSocket
├── tui/app.py        # Terminal UI
├── desktop.py        # Desktop window
└── cli.py            # The `jarvis` command

web/                  # React frontend, built to web/dist
config/               # Settings template, personas and bundled skills (config/skills/)
scripts/screenshots/  # Scripts that make the README pictures
docs/                 # User and developer docs
packaging/            # PyInstaller spec for the desktop app
tests/                # pytest
```

## Common Commands

```bash
pip install -e ".[all,dev]"
.venv/bin/python -m pytest -q      # all tests, no network needed
.venv/bin/ruff check jarvis tests

jarvis                          # terminal UI
jarvis web                      # web UI on port 7777
jarvis app                      # desktop window
jarvis -C <path>                # work in another folder
jarvis providers                # which providers are ready
jarvis projects                 # the folders you opened
jarvis connectors               # MCP servers and their tools
jarvis browser-use              # connect Browser Pilot
jarvis computer enable          # turn computer use on (check, disable)
jarvis telegram setup           # Telegram bot (run, status, allow)
jarvis google setup             # Google Workspace through gws or gwscli (status)
jarvis voice setup              # built-in local voice (status, say)

cd web && npm install
npm run dev                     # hot reload; needs `jarvis web --no-open` running
npm run build && npm run lint
```

## Code Patterns

### Events

A provider's `stream()` yields events (`jarvis/llm/types.py`). `runtime/agent.py` turns them into the turn events that both UIs render. Add a new kind of output as an event, not as a special case in a UI.

### Adding a provider

An OpenAI-compatible provider is one line in `jarvis/llm/providers.json`, with its logo in `web/public/ai-icons`. Give it a `Spec` line in `jarvis/llm/catalog.py` too when it also reads a key from the environment. Anything else subclasses `Provider` in `jarvis/llm/base.py` and is built in `jarvis/llm/__init__.py`. An ACP agent needs no code: an entry with `acp: [command, ...]` in settings.

### Adding a tool

A tool is a `Tool` in `jarvis/runtime/tools.py`, `file_tools.py` or `search_tools.py` (or in `services.py` when it needs settings or memory): a JSON schema, a risk (`safe`, `edit`, `exec`; `connector` for the tools of MCP servers) and an async `run`.

### Permissions

Two modes: `auto` and `bypass`. `decide()` in `runtime/agent.py` is the only place that decides whether a tool call asks first.

## Development Notes

- Tests use a scripted provider (`tests/conftest.py`). No test may call a real model or the network.
- Settings live in `~/.jarvis/config/settings.yaml`. `JARVIS_DATA_DIR` moves the data folder.
- The web server listens on 127.0.0.1 and checks the request origin. Keep both.
- This repository is public. Never put personal details, account ids, tokens or machine paths in code, tests, docs or fixtures.

# Version Control

- NEVER expose secrets in vcs.
- NEVER add `Co Authored By Claude` in commit message.
- NEVER AUTO COMMIT. ALWAYS ASK USER TO COMMIT.
- WHEN ASKED TO COMMIT, DO ATOMIC COMMIT UNLESS USER ASKS TO COMMIT ALL.
