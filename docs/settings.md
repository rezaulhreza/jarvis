# Settings

All settings are in one file, `~/.jarvis/config/settings.yaml`. `jarvis config path` prints where it is. [config/settings.yaml](../config/settings.yaml) shows every option with a short note.

## Defaults

```bash
jarvis use ollama/qwen3                  # default model
jarvis use claude/opus --effort medium   # default model and reasoning effort
jarvis use --mode bypass                 # default permission mode
jarvis use --persona coder               # default persona
```

## Provider fields

`jarvis config set <provider> <field> <value>` changes one field of a provider, and `jarvis config unset <provider> <field>` removes it. The fields are `api_key`, `base_url`, `model`, `label`, `context_window`, `lean` and `acp`. See [providers](providers.md).

To store an API key without it showing on screen, leave out the value:

```bash
jarvis config set openai api_key
```

## Extra models for one job

Under `chat` in the settings file, you can name other models for some jobs, each as `provider/model`. The `vision` model describes images for a chat model that cannot see them. The `fast` model writes summaries and chat titles. `fallbacks` is a list of models to try in order when the main model fails.

## Personas

A persona is a Markdown file that sets how Jarvis talks. Jarvis comes with `default`, `coder`, `creative`, `planner` and `researcher`. Put your own in `~/.jarvis/config/personas/`, and pick one with `/persona` or `jarvis use --persona <name>`.

## Your data

Your data is in `~/.jarvis`. Set `JARVIS_DATA_DIR` to move it.

| Path | What it holds |
|---|---|
| `sessions.db` | Your chats |
| `projects.json` | The folders you opened as projects |
| `memory/` | What Jarvis remembers about you, its own notes, and the list of recent changes. See [Memory](memory.md) |
| `skills/` | Skills |
| `workflows/` | Saved prompts |
| `knowledge/` | The knowledge base index |
| `config/personas/` | Your own personas |
| `JARVIS.md` | Your instructions for every project |

## Security

Jarvis can run commands on your computer. The web server listens on this computer only, and it refuses requests from other websites. Do not open it to a network that you do not trust.
