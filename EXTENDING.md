# Extending Jarvis

Jarvis is meant to be taken further. You can add to it in five ways, and skills, connectors and hooks need no code. To learn how the parts fit together first, read [docs/architecture.md](docs/architecture.md).

## 1. A skill (no code)

A skill is a folder with a `SKILL.md`:

```markdown
---
name: release-notes
description: Write release notes from the git log. Use when the user asks for a changelog entry.
---

1. Run `git log --oneline <last tag>..HEAD`.
2. Group the commits under Added, Changed and Fixed.
3. Write one line for each change, in plain words.
```

Put the folder in `~/.jarvis/skills/`, or install it:

```bash
jarvis skills add ./release-notes
jarvis skills add https://github.com/you/your-skill.git
```

Only the name and the description go into every prompt. Jarvis loads the body when a task needs it. Jarvis also writes skills itself, with the `skill_manage` tool.

## 2. A connector (no code)

Jarvis can use the tools of any MCP server. Add the server under `connectors` in the settings file, or with `jarvis connectors add`:

```yaml
connectors:
  files:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "."]
  remote:
    url: https://example.com/mcp
    headers: {Authorization: "Bearer ..."}
```

Check it with `jarvis connectors`. A tool that the server marks as read-only runs without a question. In `auto` mode, every other tool asks first.

## 3. A provider

A server that speaks the OpenAI chat API needs no code:

```bash
jarvis config set myserver base_url http://localhost:8000/v1
jarvis use myserver
```

An agent that speaks the Agent Client Protocol needs no code either:

```bash
jarvis config set myagent acp "opencode acp"
jarvis use myagent
```

To ship a provider for everyone, add a `Spec` line to `jarvis/llm/catalog.py`.

A provider with its own protocol subclasses `Provider` (`jarvis/llm/base.py`):

```python
class MyProvider(Provider):
    async def status(self) -> Status: ...
    async def list_models(self) -> list[ModelInfo]: ...
    async def stream(self, request: Request) -> AsyncIterator[Event]:
        yield ev.text_delta("Hello")
        yield ev.block({"type": "text", "text": "Hello"})
        yield ev.stop("end")
```

Yield the events in `jarvis/llm/types.py`. When something fails, raise `ProviderError` with a `kind` and a `hint`, so the user sees what to do. Register the class in `_build` in `jarvis/llm/__init__.py`.

## 4. A tool

```python
from jarvis.runtime.tools import Tool, ToolContext, ToolResult, resolve, schema

async def _word_count(arguments: dict, context: ToolContext) -> ToolResult:
    path = resolve(arguments["path"], context)
    return ToolResult(str(len(path.read_text().split())))

Tool("word_count", "Count the words in a text file.",
     schema({"path": {"type": "string"}}, ["path"]), "safe", _word_count)
```

Add it to `core_tools()` in `jarvis/runtime/tools.py`. The tools that read and change files are in `jarvis/runtime/file_tools.py`, and the tools that find files are in `jarvis/runtime/search_tools.py`. A tool that needs settings or memory goes in `jarvis/runtime/services.py` instead. [docs/tools.md](docs/tools.md) explains how the file tools are built.

The risk decides when Jarvis asks first, so pick it with care:

| Risk | Meaning | In `auto` mode |
|---|---|---|
| `safe` | Only reads | Runs |
| `edit` | Changes files in the working folder | Runs |
| `outside` | Changes something outside the working folder | Asks first |
| `exec` | Anything else | Asks first |

Return errors as `ToolResult(message, True)`. The model reads the message and can correct itself. The tests in `tests/test_file_tools.py` show how to test a tool without a model or the network.

## 5. A hook (no code)

A hook is a shell command in your settings file that runs before or after a tool. This hook shows the model the lint findings after each edit of a Python file:

```yaml
hooks:
  post_tool:
    - match: "*_file"
      command: python3 ~/.jarvis/hooks/lint.py
```

```python
# ~/.jarvis/hooks/lint.py
import json
import subprocess
import sys

call = json.load(sys.stdin)  # event, tool, input, cwd, session_id, output, is_error
path = call["input"].get("path", "")
if call["tool"] in ("write_file", "edit_file") and path.endswith(".py"):
    found = subprocess.run(["ruff", "check", "--quiet", path], capture_output=True, text=True)
    print(found.stdout.strip())
```

What the hook prints is added to the tool result under a `[hook]` line. A `pre_tool` hook that exits with a code other than zero blocks the call, and the model reads its message. Hooks cover only the tools that Jarvis runs itself. The tools of the Claude and ChatGPT subscriptions and of ACP agents do not pass through them. [docs/hooks.md](docs/hooks.md) lists every hook event and field.
