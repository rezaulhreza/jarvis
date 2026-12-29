# Providers

A provider is one way to reach a model. `jarvis providers` lists every provider and says which ones are ready. Provider settings are under `providers` in `~/.jarvis/config/settings.yaml`, and `jarvis config set <provider> <field> <value>` changes one field.

With local runtimes, OpenAI-compatible servers and API keys, Jarvis runs every tool itself, so your permissions, hooks and undo cover each call. The Claude and ChatGPT subscriptions and ACP agents run their own tools. Jarvis shows their tool calls and answers their permission requests, but its hooks and undo do not cover those tools. They also get [Jarvis's shared tools](#shared-tools).

### Shared tools

Every provider can use Jarvis's memory, chat history, skills, knowledge base, artifacts, connectors, image generation and computer use, when you have set them up. The Claude and ChatGPT subscriptions and ACP agents get these next to their own tools. A shared tool that needs approval asks you in Jarvis, once. Web search, files and commands are not shared, because these agents bring their own.

Jarvis serves the shared tools on this computer only, for the length of one turn, and each turn has its own secret token.

## Local runtimes

Ollama (`ollama`), LM Studio (`lmstudio`) and llama.cpp (`llamacpp`) need no key and no account. Start the runtime and load a model. To use another address, set `OLLAMA_HOST`, `LMSTUDIO_HOST` or `LLAMACPP_HOST`, or run:

```bash
jarvis config set ollama base_url http://192.168.1.20:11434/v1
```

## Any OpenAI-compatible server

Give the server an id of your own and its `/v1` address:

```bash
jarvis config set myserver base_url http://localhost:8000/v1
jarvis config set myserver api_key        # only if the server needs one; read without echo
```

## API keys

Jarvis knows Anthropic, OpenAI, OpenRouter, Gemini, Groq, DeepSeek, xAI, Mistral, Together, Fireworks, Cerebras and Ollama Cloud. Put the key in your environment (`jarvis providers` shows the variable name) or store it in settings:

```bash
jarvis config set openai api_key
```

Deepgram and ElevenLabs are for speech only, not chat. See [Voice](voice.md#use-another-speech-service).

In the web UI, Settings, AIs lists every provider Jarvis knows, with its key page. Only the ones in this file's tables also read a key from the environment. The others use the key you save in settings, so a key from your environment never goes to a company you did not choose. Before Jarvis saves a key, it reads the list of models and asks for a model that does not exist, which costs nothing and shows a wrong key.

The list is `jarvis/llm/providers.json`. To add a provider, add a line there and its logo to `web/public/ai-icons`.

## Cost

In a chat, Jarvis shows a cost only when the provider returns one with its answer. OpenRouter and xAI do. Local runtimes cost nothing. The Claude and ChatGPT subscriptions show as included in your plan.

The Usage tab in Settings also estimates. When a provider returned no cost, Jarvis multiplies the tokens by the public API price of the model from [models.dev](https://models.dev), and the page says that the number is an estimate. For a subscription, the estimate is what the same answers would cost with an API key: you did not pay it. A model with no public price shows its tokens and no cost. A cost that a provider returned always wins over an estimate.

Jarvis reads the price list at most once a day, when you open the Usage tab, and keeps a copy in its data folder. The request carries nothing about you or your chats.

A server of your own counts as a paid API. If it runs on your machine, add `kind: local` to its entry in settings and Jarvis shows it as free.

## Subscriptions

| Provider | Id | Sign in |
|---|---|---|
| Claude subscription | `claude` | `jarvis login claude` (through Claude Code) |
| ChatGPT / Codex | `chatgpt` | `jarvis login chatgpt` (through Codex) |

Jarvis never sees or stores a token.

### Full or lean

By default, Claude and Codex keep everything they have outside Jarvis. Claude keeps Claude Code's own tools and instructions, with Jarvis's instructions added, and loads your Claude Code settings, plugins, skills, MCP servers, hooks and `CLAUDE.md` files. Codex keeps its plugins, apps and computer use. Jarvis's [shared tools](#shared-tools) are there in both modes.

Full mode uses more context on every turn, and much more when you have many plugins installed. Set `lean` to keep a small fixed set of tools and none of your own configuration:

```bash
jarvis config set claude lean true
jarvis config set chatgpt lean true
jarvis config unset claude lean       # back to full
```

The web API takes the same field: `PUT /api/providers/claude` with `{"lean": true}`.

### Permissions in full mode

Claude asks Jarvis before any call that needs permission, in both modes. In `auto` mode Claude edits files in the working folder without a question. Jarvis asks before a change outside it, and before a change to a file that can control what runs, such as `.claude/settings.json`. A tool that Jarvis does not know, for example a plugin's tool, asks first in `auto` mode. Jarvis asks its own questions, so Claude Code's question tool is off.

Your Claude Code settings still apply in full mode. A `permissions.allow` rule there lets a matching call run without Jarvis asking, and so does a `PreToolUse` hook that allows the call. A `deny` rule still blocks the call. Lean mode loads none of your settings, so Jarvis decides every call that needs permission.

Codex works in its own sandbox and sends the commands and file changes that need more to Jarvis for approval. Jarvis checks the files of a change in the same way. Some actions of its plugins, apps and computer use run without Jarvis being asked. Use `lean` if that matters to you.

## ACP agents

Any agent that speaks the [Agent Client Protocol](https://agentclientprotocol.com) can be a provider. Give it an id and the command that starts it:

```yaml
providers:
  opencode:
    acp: ["opencode", "acp"]
```

You can also set the command from the terminal:

```bash
jarvis config set opencode acp "opencode acp"
```

The web API takes `PUT /api/providers/<id>` with `{"acp": ["opencode", "acp"]}`.

The agent uses its own sign-in and tools, and gets Jarvis's [shared tools](#shared-tools) as an MCP server named `jarvis`. Its replies, thinking, tool calls and plan show in every Jarvis interface. When the agent can continue an earlier session, a chat picks up where it left off. A stopped turn stops the agent too.

The model list of an agent starts with its own choice, which leaves the model to the agent's settings. After it come the models the agent reports over the protocol. For OpenCode, Jarvis also reads `opencode models` when the session reports none. An agent that needs a sign-in or reports no models shows only its own choice. `jarvis models <id>` prints the list. A chat that changes its model starts a new session with the agent and sends the earlier messages as text.

In `auto` mode the agent reads, searches and edits files in the working folder without a question. Jarvis asks before it changes a file outside that folder or a file that can control what runs, and before it deletes a file, runs a command or does anything it does not describe. "Always allow" is remembered by Jarvis.

Jarvis never picks an agent by itself. Choose one with `jarvis use <id>`. If the agent needs a sign-in, Jarvis names the sign-in methods the agent offers. Sign in with the agent's own command, then try again.

### Presets

Jarvis knows these agents by id. Each start command comes from the agent's own documentation. A preset shows as ready when its command is installed. You still sign in with the agent itself.

| Agent | Id | Command | Source |
|---|---|---|---|
| OpenCode | `opencode` | `opencode acp` | [opencode.ai/docs/acp](https://opencode.ai/docs/acp/) |
| Gemini CLI | `gemini_cli` | `gemini --acp` | [ACP mode](https://github.com/google-gemini/gemini-cli/blob/main/docs/cli/acp-mode.md) |
| Google Antigravity CLI | `antigravity` | `agy acp` | [antigravity.google/docs/cli/acp](https://antigravity.google/docs/cli/acp/) |

Older versions of Gemini CLI know only `--experimental-acp`. If you have one of those, change the command:

```bash
jarvis config set gemini_cli acp "gemini --experimental-acp"
```

These agents also document an ACP command. Add one with `acp` in settings:

| Agent | Command | Source |
|---|---|---|
| Codex (ACP adapter) | `npx -y @agentclientprotocol/codex-acp` | [codex-acp](https://github.com/agentclientprotocol/codex-acp) |
| Goose | `goose acp` | [Goose with Zed](https://github.com/block/goose/blob/main/documentation/docs/guides/zed.md) |
| Qwen Code | `qwen --acp` | [Qwen Code with Zed](https://github.com/QwenLM/qwen-code/blob/main/docs/users/integration-zed.md) |
| Kimi Code | `kimi acp` | [Kimi Code in IDEs](https://github.com/MoonshotAI/kimi-code/blob/main/docs/en/guides/ides.md) |
| GitHub Copilot CLI (public preview) | `copilot --acp` | [ACP server reference](https://docs.github.com/en/copilot/reference/copilot-cli-reference/acp-server) |

The protocol site keeps a [list of agents](https://agentclientprotocol.com/get-started/agents).

## Sources

Jarvis follows version 1 of the Agent Client Protocol:

- [Overview](https://agentclientprotocol.com/protocol/v1/overview) and [transports](https://agentclientprotocol.com/protocol/v1/transports)
- [Initialization](https://agentclientprotocol.com/protocol/v1/initialization) and [authentication](https://agentclientprotocol.com/protocol/v1/authentication)
- [Session setup](https://agentclientprotocol.com/protocol/v1/session-setup) and [prompt turn](https://agentclientprotocol.com/protocol/v1/prompt-turn)
- [Tool calls](https://agentclientprotocol.com/protocol/v1/tool-calls), [agent plan](https://agentclientprotocol.com/protocol/v1/agent-plan) and [cancellation](https://agentclientprotocol.com/protocol/v1/cancellation)
- [Errors](https://agentclientprotocol.com/protocol/v1/error)
- [JSON schema](https://github.com/agentclientprotocol/agent-client-protocol/blob/main/schema/v1/schema.json)
