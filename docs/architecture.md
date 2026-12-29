# Architecture

This page explains how Jarvis works, for readers who want to learn from the code or build on it. Read it first, then open the files it names. Each section names the file to read next.

Jarvis has one core and three interfaces. An interface holds no agent logic. It sends a message to the core and renders the events that come back.

```
terminal UI ─┐
web UI ──────┼─▶ Agent (runtime/agent.py) ─▶ Provider.stream() ─▶ model
desktop ─────┘        │
                      ├─ tools, connectors, code as a tool, computer use
                      ├─ hooks, undo checkpoints
                      ├─ memory, skills, knowledge base
                      └─ sessions and projects
```

`jarvis/runtime/services.py` builds everything once (settings, sessions, providers, memory, tools) and hands it to the agent and the interfaces. Start there to see how the parts connect.

## A turn

1. The UI calls `Agent.start_turn(session_id, content)`, and the agent saves the user message.
2. The agent builds a `Request` with the system prompt, the history and the tool specs, and calls `Provider.stream()`.
3. The provider yields events. Text and thinking come as they arrive, tool calls come with their arguments as they stream, and the step ends with usage and a stop reason.
4. For each tool call, `decide()` says whether to ask the user. The agent then runs the tool and adds the result. Read-only calls that come next to each other run together.
5. The loop goes on until the model stops. The agent saves the whole turn as one assistant message, with the text, thinking, tool calls and results in order.

A turn is an object that keeps a backlog of its events. A UI that connects late, for example a browser tab after a reload, gets the whole turn from the start. The loop is in `jarvis/runtime/agent.py`, and the system prompt is built in `jarvis/runtime/prompts.py`.

## During a turn

A message that the user sends while a turn runs is stored as a user message, and the model reads it before its next step. Providers that run their own loop cannot take such a message, so the UIs hold it until the turn ends.

The `ask_user` tool emits `question.request` and waits for `Turn.answer()`. The `todo` tool stores a checklist with the chat and emits `todos`.

The `delegate` tool runs a nested loop with a fresh context. Several delegated tasks can run in parallel, and their tool calls go through the same approvals.

When a chat has a goal, the agent checks the goal after the model stops. If the check fails, the agent sends the model back, up to a fixed number of rounds. Messages that the agent sends for a goal carry `origin: goal`, so the UIs can show them apart from the user's own.

## Events

Every interface renders the same events: `turn.start`, `turn.route`, `text.delta`, `thinking.delta`, `tool.start`, `tool.input.delta`, `tool.call`, `tool.output.delta`, `tool.result`, `approval.request`, `approval.resolved`, `question.request`, `question.resolved`, `turn.steer`, `todos`, `goal`, `limits`, `usage`, `notice`, `memory`, `session.title` and `turn.end`. A `memory` event can come after `turn.end`, from the memory review; the event stream ends after it.

A new kind of output is a new event, never a special case in one UI. The stream events of a provider are defined in `jarvis/llm/types.py`.

## Permissions

`decide()` in `jarvis/runtime/agent.py` is the only place that decides whether a tool call asks first. It looks at the permission mode, the tool's risk (`safe`, `edit`, `outside`, `guarded`, `exec`, or `connector` for a tool of an MCP server) and, for `exec`, whether the shell command only reads. `change_risk()` in `jarvis/runtime/tools.py` gives a file change its risk from its path, for Jarvis's own tools and for the agents that run their own: `edit` inside the working folder, `outside` elsewhere, and `guarded` for a file that can decide what runs without a question, such as `.claude/settings.json`, `.git/config`, Jarvis's own settings or a shell profile. Only `edit` runs in auto mode. "Always allow" for a guarded file covers that one file. A connector's tool that can change something always asks in auto mode, whatever its arguments say. Every provider's permission requests come to the same function.

## Tools

A tool is a `Tool` with a JSON schema, a risk and an async `run` that returns a `ToolResult`. `core_tools()` in `jarvis/runtime/tools.py` collects the tools that Jarvis runs itself: the shell and background jobs, web search and fetch, and the file tools. The tools that read and change files are in `jarvis/runtime/file_tools.py`, and the tools that find files are in `jarvis/runtime/search_tools.py`. [Files and commands](tools.md) explains the rules they follow.

Tools that need settings or memory, such as memory, skills and the knowledge base, are built in `jarvis/runtime/services.py`. Tools that need the running turn (`delegate`, `todo` and `ask_user`) are built in `jarvis/runtime/agent.py`. The agent passes the tools marked `hosted` to providers that run their own tools, so those agents can reach Jarvis's memory, knowledge base and connectors.

Claude gets the hosted tools inside the process, through the Claude Agent SDK. Codex and ACP agents are separate programs, so `jarvis/llm/tool_host.py` serves the tools to them as an MCP server for one turn. It listens on 127.0.0.1, wants the turn's own token and refuses requests from web pages. Codex connects over HTTP. An ACP agent that knows only stdio servers starts `jarvis/llm/tool_bridge.py`, which passes the messages on. The host sends each call through `decide()`, so the agents are told not to ask a second time. It sends progress while a call runs to an agent that asks for it. An agent with its own time limit can still give up on a call, and the host then cancels the call, so a late yes does not run it. A call that the agent does not show itself gets its own card in the chat.

`jarvis/runtime/code_tool.py` is code as a tool. The model writes one Python script, and the script calls Jarvis's tools through a local socket, so many small steps become one.

## Images in tool results

A `ToolResult` can carry `images`, as base64 data with a media type. Screenshots and image files come back this way. Each provider converts them to its own format, and `limit_tool_images()` in `jarvis/llm/convert.py` keeps only the newest pictures in what is sent, so old screenshots do not fill the context.

## Connectors

`jarvis/runtime/connectors.py` starts the MCP servers set under `connectors` in the settings file, over stdio or HTTP, and turns each of their tools into a `Tool`. A tool that the server marks as read-only gets the risk `safe`, and every other tool gets `connector`. The Browser Pilot connector for `jarvis browser-use` is set up here too.

## Computer use

`jarvis/runtime/computer.py` is one tool, `computer`, which takes a screenshot or acts with the mouse and keyboard. It exists only when computer use is on in the settings. It runs one action at a time, returns a new screenshot after each action, maps the model's coordinates back to the screen, and refuses dangerous key combinations and secret fields. A small helper process draws Jarvis's own pointer.

## Hooks

`jarvis/runtime/hooks.py` reads the `hooks` section of the user's own settings file. The agent runs `pre_tool` hooks before a tool call and blocks the call when a hook exits with an error, adds what `post_tool` hooks print to the tool result, and runs `on_stop` hooks when a turn ends. Hooks cover only the tools that Jarvis runs itself.

## Undo

`jarvis/runtime/checkpoints.py` saves the old content of a file before `write_file` or `edit_file` changes it. Each turn that changes files leaves one checkpoint in `~/.jarvis/checkpoints/<session id>/`. Undo restores the newest checkpoint and removes it, so the next undo goes one turn further back. Files that the turn created are deleted. A chat keeps its last 50 checkpoints, and files over 2 MB are not saved. Shell commands, `run_code` scripts and the tools of providers that run their own loop are not tracked. The web server has the same action at `POST /api/sessions/<id>/undo`.

## Rewind

`Agent.rewind()` in `jarvis/runtime/agent.py` takes a chat back to just before one of the user's own messages and gives that message back to edit. `Store.rewind()` in `jarvis/runtime/store.py` marks the later messages as rewound instead of deleting them, so the history, the search and the model leave them out while the usage totals still count them. When the user asks for it, the checkpoints of the removed turns are restored as with undo. The chat's remote provider session and its context meter are cleared, so the next turn starts from the shorter conversation. The web server has the same action at `POST /api/sessions/<id>/rewind`.

## Voice

`jarvis/runtime/media.py` routes speech-to-text and text-to-speech either to a speech server named in the `voice` settings or to the built-in voice in `jarvis/runtime/local_voice.py`. The built-in voice runs two models on the CPU with sherpa-onnx: Parakeet for speech-to-text and Kokoro for speech. `jarvis voice setup` downloads the sherpa-onnx versions from Hugging Face into `~/.jarvis/voice/` and checks each file. Each URL names a commit, because a file behind a release or a branch can change and then no longer matches its checksum. `jarvis/runtime/kokoro_text.py` turns text into the phonemes that Kokoro reads, because sherpa-onnx drops each word that is not in Kokoro's word list. They load on first use and stay in memory, and the core does not import any of this until voice is used. The terminal UI, the web server and the Telegram bot all call the same two functions.

## Providers

`Provider.stream()` in `jarvis/llm/base.py` is one model step. With an API provider, Jarvis runs the tools. `jarvis/llm/openai_compat.py` covers every OpenAI-compatible server, local or in the cloud, and `jarvis/llm/anthropic_api.py` covers the Anthropic API. `jarvis/llm/catalog.py` lists the known providers.

The Claude subscription (`jarvis/llm/claude_code.py`, through the Claude Agent SDK), ChatGPT (`jarvis/llm/codex.py`, through `codex app-server`) and ACP agents run their own tools. For these, one `stream()` call is a whole turn. Their tool calls arrive as events with `origin: provider`, and their permission requests go through the same `decide()`.

`jarvis/llm/acp.py` connects any agent that speaks the Agent Client Protocol. It starts the agent as a child process and talks JSON-RPC over its stdin and stdout. The agent keeps its own sign-in and tools. Jarvis reads the models from the session and sets the one the user picked. When the agent can load sessions, a chat continues the agent's own session.

Messages are stored in a neutral form, and each provider converts them to its own wire format with the help of `jarvis/llm/convert.py`. Blocks from the Anthropic API keep their original form and go back unchanged, so signed thinking stays valid.

## Failures

A provider raises `ProviderError` with a `kind` (such as `auth`, `quota`, `rate_limit`, `network` or `context`) and a `hint` for the user. When nothing was produced yet, the agent retries rate limits and network faults, and then tries the `fallbacks` routes. Whatever the model produced before a failure or a stop is saved.

## Context

Usage events carry the context size. Two things keep a small context window useful. Long tool output from older turns is cut to its first lines in what is sent, except for the Anthropic API, where a changed prefix would lose the prompt cache. Near the limit (`chat.compact_at`), the agent replaces older messages with a summary in what it sends. The stored record keeps every message in full.

## Memory, skills and the knowledge base

`jarvis/runtime/memory.py` keeps the two memory files, the skills and the saved workflows as plain files. Every change to a memory file through `Memory` goes into a journal (`memory/changes.jsonl`) with its source (`chat`, `review` or `user`) and its chat, and `Memory.undo()` takes one back. The `memory` tool has the `edit` risk, so `decide()` treats it as a file edit. `Agent.review_memory()` asks the fast model (or the chat model) for changes, every `memory.review_every` user messages after `turn.end` and before a compaction, and `apply_review()` makes only adds and updates. A running turn listens to the journal and emits a `memory` event for each change of its chat; the changes are also stored in the assistant message's `meta.memory`. A chat takes its memory text once (`memory_prompt` in the session state) and keeps it until a compaction, so the system prompt prefix stays the same. See [Memory](memory.md). `jarvis/knowledge/` extracts text from documents, splits it into chunks and searches it in SQLite by keyword, and by meaning when an embedding model is set.

Jarvis comes with skills of its own in `config/skills/`. Google Workspace is one of them (`config/skills/google-workspace/`). The skill tells the model how to use the `gws` command-line tool, or Google's `gwscli`, through the shell. No Python code calls a Google API. `jarvis/integrations/google.py` finds the tool and reads its sign-in state for `jarvis google` and the Connectors page. `is_read_only_command()` in `jarvis/runtime/agent.py` knows which `gws` and `gwscli` commands only read, so those run without a question.

## Sessions and projects

`jarvis/runtime/store.py` keeps chats and messages in SQLite, with full-text search over earlier chats. `jarvis/runtime/projects.py` keeps the folders that the user opened in `projects.json`. A chat's working folder makes it part of a project.

## Interfaces

`jarvis/tui/app.py` is the terminal UI, built with Textual. `jarvis/server/app.py` is the web server, with a small REST API and one WebSocket for live turns. It listens on this computer only and checks the origin of each request. The React web UI is in `web/`. `jarvis/desktop.py` opens the web UI in a native window, and `jarvis/cli.py` is the `jarvis` command.

`jarvis/integrations/telegram.py` is a fourth interface on the same agent. It talks to the Telegram Bot API with httpx and long polling, so it needs no public address and no Telegram library. Only the users on `telegram.allowed_users` can use it. It shows the turn events as a message that it edits while the answer streams, and it shows approvals and questions as buttons. One Telegram chat is one Jarvis chat, and the link between them is kept in `telegram.json` in the data folder.

## Storage

Everything is under the data folder (`~/.jarvis`): `sessions.db`, `projects.json`, `telegram.json`, `memory/USER.md`, `memory/MEMORY.md`, `skills/`, `workflows/`, `checkpoints/`, `voice/`, `knowledge/index.db` and `config/settings.yaml`.
