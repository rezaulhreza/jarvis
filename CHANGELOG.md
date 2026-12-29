# Changelog

## Unreleased

### Security

- With Claude, ChatGPT and ACP agents, Jarvis asks before a file change outside the working folder in auto mode. Before, those changes ran without a question. ([#16](https://github.com/rezaulhreza/jarvis/issues/16))
- Jarvis always asks in auto mode before a change to a file that can control what runs, also inside the working folder: the settings of Jarvis, Claude Code, Codex and other agents, the files of git, and hidden files in your home folder such as `.zshrc`. "Always allow" covers only that one file.
- Jarvis asks before it saves or deletes a skill.

### Fixed

- The built-in voice downloads again. The two models changed at their old address, so every new download failed its check. Jarvis now takes them from fixed versions on Hugging Face. The download is about 825 MB instead of 620 MB. A voice that is already installed stays as it is. ([#15](https://github.com/rezaulhreza/jarvis/issues/15))

## 1.4.0

### New

- Jarvis can search the web with Tavily. Add your API key in Settings, or set `TAVILY_API_KEY`. When Tavily does not answer, Jarvis uses another search and says why.

### Fixed

- A connector's tool that can change something always asks first in auto mode. Before, a call with an extra `command` argument, such as `ls`, ran without a question. Shell commands work as before.
- A question or an approval closes when the AI no longer waits for the answer.
- The built-in web search tries again when the search engines send nothing. Before, many searches failed with "No results found".
- ChatGPT and ACP agents such as OpenCode can use Jarvis's memory, chat history, skills, knowledge base, artifacts, connectors and computer use. Before, only Claude and the models that Jarvis runs itself could.

## 1.3.0

### New

- Settings has a list of 260 AIs with their logos. Search for one, click it, paste its key and pick a model. Jarvis tries the key before it saves it, and tries the model before new chats use it. Your own server goes in the same way, with its address.
- The Usage tab shows what your AIs cost over 7, 30 or 90 days or a year: a chart by day, the cost and tokens of each AI, model and chat, what you paid and what your plans covered. Click an AI to see only that one.

### Changed

- When an AI does not report its cost, the Usage tab estimates it from public API prices and says so. The cost shown in a chat still comes only from the AI.

## 1.2.1

### Fixed

- Claude's sub-agents that run in the background no longer end as errors with "The turn ended before this sub-agent reported." Jarvis now waits for each one to report, and Claude answers again with the results.

## 1.2.0

### Changed

- The built-in voice uses Parakeet TDT 0.6B v3 for speech-to-text and Kokoro v1.0 for speech. Parakeet understands English and 24 other European languages. Kokoro speaks with 28 British and American voices, and Emma is the default. Both download from the sherpa-onnx releases on GitHub. Jarvis reads numbers, money, times, names and short words in capitals aloud, also words that are not in Kokoro's word list. A voice from the old set falls back to Emma. Jarvis downloads the new models when it next starts, or with `jarvis voice setup`, and then deletes the old ones.

### Fixed

- The first message of a new chat with OpenCode no longer fails with "Something is not installed". The chat and its title started OpenCode at the same moment, and one of the two could not open OpenCode's database. Agents now start one after the other.

## 1.1.0

### New

- Claude's own sub-agents show as rows in the chat while they work. A row opens to show the sub-agent's steps and its result, and stays after you reopen the chat.
- A side session shows its state as a dot: grey while it runs, green when it has finished and reported, blue when you mark it unread, and none once you open it.
- Jarvis can start separate sessions that work at the same time. Each session shows as a card in the chat with what it does now, and as a row under its chat in the sidebar. When a session finishes, its report reaches the chat that started it.
- A task list shows Jarvis's plan while it works, and the footer shows how long the turn runs and how many tokens it used.
- The web UI and the desktop app have panes for the project's files, a browser for pages on your computer, a terminal, and an info panel with the folder, branch, context use and connectors. Ctrl+Shift+F, Ctrl+Shift+B and Ctrl+J open them (Cmd on a Mac).
- In the desktop app on macOS, the Browser pane opens any site. It can import the sign-in cookies of the sites you choose from Chrome, Brave, Edge, Arc and other Chromium browsers, Firefox or Safari. In the web UI, other sites open in a new tab.
- Each chat in the sidebar has a menu: pin, mark as unread, rename, fork, move to a section of your own, archive and delete. A chat that links to GitHub pull requests shows how many.
- A new chat gets a short name by itself shortly after your first message. A name you give a chat stays. Set `chat.auto_title: false` to keep the first message as the name.
- Your own messages have a copy button.
- Cmd+N (Ctrl+N) starts a new chat in the desktop app. Cmd+Shift+O still works everywhere.
- Context use shows as a ring next to the message box.
- Files open in a preview: pictures, video, audio, PDF, web pages (in a sandbox, with their source), Markdown, code, CSV and Excel files with their sheets, and Word files. The preview works in the Files pane and for files in a chat.
- Jarvis can make artifacts: a web page or app, an SVG, a diagram, a document, a table or a program, shown in an Artifacts pane beside the chat. An update is a new version, and each artifact can be copied, saved to a file or opened in the browser.
- Jarvis saves and updates what it remembers about you from your chats. Each change shows in the chat and can be undone. Set `memory.auto: false` to save only when you ask.
- Jarvis works with all of Google Workspace (Gmail, Calendar, Drive, Docs, Sheets, Tasks, contacts and more) through the `gws` command-line tool, as well as Google's own `gwscli`. `jarvis google setup` connects it.
- The Connectors page shows Telegram and Google Workspace with their state and the command that sets them up.
- The model picker lists the models of OpenCode, Gemini CLI and the other ACP agents, and of the Gemini API.
- Jarvis shows the full name of the model that answered, such as "Sonnet 5.5", from what the provider reports.
- Deepgram and ElevenLabs can do speech-to-text and speech. Deepgram's Flux and Aura voices both work. Both are for speech only and never show as a chat provider. [docs/voice.md](docs/voice.md) has the set-up steps, also for Groq.
- You decide how speech is written. Replace words that speech-to-text gets wrong ("open code" to "OpenCode"), give speech services a list of names to expect, and remove "um", "uh" and words said twice by mistake. A Try box in the settings shows the result. It works with every speech engine, the built-in voice included.
- The built-in voice downloads by itself when Jarvis first starts, and continues after an interrupted download. Settings and `jarvis voice` can unload it from memory, turn it off and on, and install it again.
- The terminal UI scrolls with PageUp, PageDown, Shift+Up and Shift+Down, and keeps your place while answers arrive. Typing `/` opens a list of commands, and Tab completes a command.
- `/copy` in the terminal UI copies the last answer, the whole chat (`/copy all`), the last code block (`/copy code`) or one message by its number.

### Fixed

- The desktop app on macOS no longer quits when you open the camera. It also asks for permission before it uses speech recognition, screen capture or other apps.
- Closing a project on the new chat screen hides it from the recent list only. The project stays in the sidebar.
- Jarvis stops the programs it starts to read an agent's models, also after an error.
- A side chat opens empty, like a new chat, but it knows the chat it came from. The copy is made when you send the first side message, so opening one and asking nothing leaves nothing behind.
- `jarvis -p` waits for the sessions a chat starts and prints the chat's answer to their reports.
- A question from OpenCode or another ACP agent shows in Jarvis's question card. Before, the agent could not ask and went on with a guess.

## 1.0.0

Jarvis 1.0 is a new program, one agent on your own computer for whatever you want done. It has a new terminal UI, a new web UI and a desktop window, and all three share your chats and settings.

### New

- Ollama, LM Studio, llama.cpp and any OpenAI-compatible server work as local providers, with no key and no account.
- You can use your Claude or ChatGPT subscription, or an API key for Anthropic, OpenAI, OpenRouter, Gemini, Groq, DeepSeek, xAI, Mistral, Together, Fireworks, Cerebras or Ollama Cloud.
- Agents that speak the Agent Client Protocol, such as OpenCode, Gemini CLI and the Google Antigravity CLI, can be providers too.
- With the Claude and ChatGPT subscriptions, you keep your own tools, plugins, skills and MCP servers. Set `lean` to use a small fixed set of tools.
- The terminal UI shows answers and tool calls as they arrive, asks for approval in place, and has a model picker and a list of earlier chats.
- `jarvis app` opens the web UI in a desktop window on macOS, Windows and Linux, and a GitHub workflow builds an app you can double-click.
- Windows has its own install script.
- In `auto` mode Jarvis asks before risky steps, and you can always allow a tool or a program. `bypass` mode never asks.
- You can send a message while Jarvis works, and it reads the message before its next step.
- Jarvis can ask you a multiple-choice question, keep a checklist during long work, and hand work to sub-agents.
- `/side` opens a side chat for a quick question, and several chats can work at the same time.
- `/goal` keeps Jarvis working until a goal is met.
- Workflows are prompts you save and run by name.
- `/undo` puts back the files that Jarvis changed in the last turn.
- You can go back to one of your earlier messages, change it and send it again, and choose whether the files that Jarvis changed after it go back too. In the web UI, use Edit on your message or Try again on an answer. In the terminal UI, type `/rewind` or press Esc twice.
- `/rewind` takes the chat back to one of your earlier messages so you can edit it and send it again, and can put the files back too.
- Hooks run your own commands before a tool, after a tool and when a turn ends.
- `JARVIS.md` files hold your instructions, one for every project and one in each project folder.
- Jarvis keeps notes about you and about its work, can search your earlier chats, and writes skills that it uses again.
- `jarvis skills add` installs a skill, and `jarvis skills search` finds skills in the public registry.
- Connectors add the tools of any MCP server. `jarvis connectors add` and `jarvis connectors remove` manage them.
- Jarvis can work in web pages in your own Chrome through Browser Pilot. `jarvis browser-use` sets it up.
- With computer use turned on, Jarvis sees your screen and uses the mouse and keyboard. `jarvis computer enable` turns it on.
- The Telegram bot is back, rebuilt on the new core, so you can use Jarvis from your phone. Nobody can use it until you allow their Telegram id. Answers appear as Jarvis writes them, approvals and questions come as buttons, and you can send photos, documents and voice messages. `jarvis telegram setup` sets it up.
- A built-in voice runs on your own computer and costs nothing. `jarvis voice setup` installs it. You can then dictate in the terminal UI with Ctrl+T, hear answers with `/voice`, talk in the web UI and the desktop app, and send voice messages to the Telegram bot.
- Jarvis reads and changes your Google Calendar through Google's own `gwscli` tool. It reads without asking, and it asks before it changes an event. `jarvis calendar setup` connects it.
- The web UI and the desktop app have a wake word, which is off until you turn it on in the settings. The word is "Jarvis" unless you choose another one. When you say it, voice mode starts.
- The camera view shows a small preview that you can move. You can add a picture of what the camera sees to your message, and in hands-free voice mode each spoken message takes one.
- You can open a folder as a project, and its chats stay together. `/project` in the terminal UI, `jarvis projects` and `jarvis -C <path>` work with projects.
- The sidebar of the web UI groups your chats by project, and puts the other chats under "This computer".
- Tools can return pictures, such as screenshots, and the model can see them. In the web UI, the pictures show in the chat and open full size, and you can preview the files that a chat works with.
- Pictures that a provider's own tools show or make, such as an image file Claude reads, stay in the chat and show again when you reopen it.
- Jarvis searches the web with your own SearXNG or Firecrawl, or with a built-in search.
- Jarvis can make images, and turn speech into text and text into speech, through any OpenAI-compatible server.
- `jarvis usage` shows the limits that your subscriptions report and the tokens that each model used. In the web UI, click the context meter to see your subscription limits and what is left. A cost shows only when the provider sends one with its answer.
- You can name a fallback model, a model that describes images for a text-only model, and a cheaper model for summaries.
- The context meter shows how full the chat is. Jarvis shortens older parts of a long chat by itself, and `/compact` does it at once.
- Error messages say what went wrong and what to do. Jarvis tries again after a brief network fault or rate limit, and a stopped or failed turn keeps what it made.

### Changed

- The knowledge base no longer needs ChromaDB.
- The core install is small. The Anthropic API, the Claude subscription, connectors, PDF reading, web search and the desktop window are extras.
- The web server listens on this computer only and refuses requests from other websites.
- Settings are still in `~/.jarvis/config/settings.yaml`, with new sections for chat, voice, media, web, knowledge and connectors.
- Jarvis runs on Python 3.10 to 3.13.

### Removed

- Jarvis no longer reads tool calls out of a model's text. Use a model that supports tool calls.
- The old reasoning levels are gone. Set the reasoning effort with `--effort` or `/effort`.
- Accounts for more than one user are gone.
- Video and music generation and the orb are gone.
- Jarvis no longer connects to Apple calendars. Only Google Calendar works.
- The Chutes provider is gone.
- Chats from before 1.0 do not show. Jarvis leaves the old database file where it is.

### Upgrading from 0.3

These steps are for a Jarvis from 0.3 or before. Your data stays in `~/.jarvis`, and 1.0 does not delete any of it.

#### Install 1.0

Jarvis 1.0 runs on Python 3.10, 3.11, 3.12 and 3.13. It also needs Node.js with npm for the web UI.

If you installed Jarvis from a clone of the repository:

1. Go to the folder of your clone.
2. Get the new version:

   ```bash
   git pull
   ```

3. Run the install script again. It makes a new `.venv` folder and builds the web UI.

   ```bash
   ./install.sh
   ```

4. Start Jarvis from that environment:

   ```bash
   source .venv/bin/activate
   jarvis providers
   ```

If you installed Jarvis with the old `curl ... | bash` script, your copy is in `~/.jarvis/src`, and the `jarvis` command in `~/.local/bin` starts the old environment in `~/.jarvis/venv`. That old environment does not have what 1.0 needs.

1. Get the new version and install it:

   ```bash
   cd ~/.jarvis/src
   git pull
   ./install.sh
   ```

2. Remove the old `jarvis` command, so that it does not start the old environment:

   ```bash
   rm ~/.local/bin/jarvis
   ```

3. Start Jarvis from the new environment:

   ```bash
   source ~/.jarvis/src/.venv/bin/activate
   jarvis providers
   ```

You can delete the old `~/.jarvis/venv` folder when 1.0 works.

To install by hand, see [docs/install.md](docs/install.md). Run `cd web && npm install && npm run build` again after each update, so that the web UI matches.

#### Settings

The settings file is still `~/.jarvis/config/settings.yaml`.

An API key or a `base_url` under `providers` still counts for the providers that 1.0 knows by the same id, such as `openai`, `anthropic` and `ollama_cloud`. `jarvis providers` shows which ones are ready.

Jarvis 1.0 does not read the keys that the old `jarvis config set` saved in `~/.jarvis/credentials.json`, and it does not load a `.env` file. Save each key again, or set it in your shell:

```bash
jarvis config set openai api_key
```

Jarvis 1.0 has no Chutes provider. If Chutes was your default, pick another model with `jarvis use`, or with `/model` in a chat. `jarvis providers` shows what is ready.

Jarvis 1.0 ignores the other old sections, such as `models`, `reasoning`, `intent`, `agent`, `context`, `memory`, `integrations`, `safety` and `logging`, and the top-level `persona`. Set your defaults again with `jarvis use`:

```bash
jarvis use ollama/qwen3:4b
jarvis use --persona default
```

The old settings in the `voice` section, such as `stt_model` and `tts_engine`, are not used. The built-in voice replaces them and needs no settings. Install it with `jarvis voice setup`, and see [docs/voice.md](docs/voice.md). Your old `wake_word` still counts. The web UI and the desktop app use it as the wake word, and you can change it in the settings.

[config/settings.yaml](config/settings.yaml) shows every option that 1.0 reads.

#### Commands

| Before 1.0 | In 1.0 |
|---|---|
| `jarvis --dev` | `jarvis web` (add `--port` for another port) |
| `jarvis --fast`, `--deep`, `--level` | `--effort low`, `medium`, `high`, `xhigh` or `max`, for models that take it. Use `-m` to pick another model. |
| `jarvis --voice` | `jarvis voice setup` installs the built-in voice. Then press Ctrl+T in the terminal UI to dictate, and type `/voice` to hear the answers. |
| `jarvis --daemon` | No replacement. |
| `jarvis setup` | `jarvis providers` |
| `jarvis persona <name>` | `jarvis use --persona <name>` |
| `jarvis personas` | `/persona` in the terminal UI |
| `jarvis facts` | `jarvis memory` |
| `jarvis config get` | `jarvis providers` |
| `jarvis config delete <provider> [key]` | `jarvis config unset <provider> [field]` |
| `jarvis config migrate` | No replacement. Jarvis reads keys from the environment by itself. |
| `jarvis knowledge add -r <folder>` | `jarvis knowledge add <folder>` (it includes sub-folders) |
| `jarvis knowledge clear`, `jarvis knowledge sync` | No replacement. Use `jarvis knowledge remove <source>` for each source. |
| `jarvis user ...` | No replacement. |
| `jarvis telegram setup`, `run`, `status` | The same commands. Run `jarvis telegram setup` again. |
| `jarvis telegram set-chat <id>` | No replacement. `jarvis telegram allow <id>` lets a person use the bot. |
| `jarvis telegram start`, `stop`, `logs` | No replacement. To keep the bot running, start `jarvis telegram run` as a service, as [docs/telegram.md](docs/telegram.md) shows. |
| `jarvis telegram webhook`, `send` | No replacement. |
| The calendar connection in the old web UI | `jarvis calendar setup` |

`jarvis chat`, `jarvis models`, `jarvis config set`, and `jarvis knowledge list`, `search` and `remove` still exist.

#### Telegram and the calendar

Set the bot up again with `jarvis telegram setup`. The old bot token is not read from a `.env` file. You can also set `TELEGRAM_BOT_TOKEN` in your shell.

The old bot answered anyone when you had not named the allowed users. The new bot answers nobody until you allow a Telegram id, in `jarvis telegram setup` or with `jarvis telegram allow <id>`.

Jarvis 1.0 does not use the old Google or Apple calendar sign-in. Connect Google Calendar again with `jarvis calendar setup`, which signs you in through `gwscli`. See [docs/calendar.md](docs/calendar.md).

#### Your data

Chats from before 1.0 do not show. The old database file, `~/.jarvis/memory/jarvis.db`, stays where it is.

On the first start, Jarvis copies your old facts from `~/.jarvis/memory/facts.md` into `~/.jarvis/memory/USER.md`, the notes that it keeps about you. If the old file is long, only its start is copied. The old file stays. Run `jarvis memory` to see the result.

Your own personas in `~/.jarvis/config/personas/` still work.

Project instructions in `.jarvis/soul.md` or `.jarvis/instructions.md` are no longer read. Move them into `JARVIS.md` in the project folder.

The old knowledge base index is not read. Add your documents again:

```bash
jarvis knowledge add ~/.jarvis/knowledge/documents
jarvis knowledge add ~/.jarvis/knowledge/notes
```

#### What is gone

These features have no replacement in 1.0:

- accounts for more than one user
- video and music generation
- Apple calendars
- the orb in the web UI

The old code stays in the git history, in the tags `v0.1` to `v0.3`.

#### What behaves differently

The web UI listens on this computer only. Before 1.0 it listened on every network address. To listen on another address, use `jarvis web --host <address>`, and only inside a network that you trust.

Jarvis 1.0 needs a model that supports tool calls. A model that can only write tool calls as text cannot use Jarvis's tools, so check this before you pick a local model.
