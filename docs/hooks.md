# Hooks

A hook is a shell command that runs before a tool, after a tool, or when a turn ends. Set hooks under `hooks` in your settings file:

```yaml
hooks:
  pre_tool:
    - match: bash                       # a tool name or a pattern such as write_*; default *
      command: ~/bin/check-command.sh
  post_tool:
    - match: "edit_file"
      command: ruff check --quiet .
      timeout: 60                       # seconds; default 30, at most 300
  on_stop:
    - command: say "Jarvis is done"
```

A `pre_tool` hook can stop a tool call. When it exits with a code other than zero, the call does not run, and the model reads what the hook printed.

A `post_tool` hook runs after the call. The model reads what the hook prints, for example lint findings after an edit. The exit code changes nothing.

An `on_stop` hook runs once when a turn ends, for any reason. Jarvis shows what it prints as a note.

## What a hook receives

Each hook reads one JSON object on stdin, with the keys `event`, `tool`, `input`, `cwd` and `session_id`. A `post_tool` hook also gets `output` and `is_error`. The hook runs in the chat's working folder.

## What to know

When a hook does not start or runs too long, Jarvis shows a warning and the turn goes on. For a `pre_tool` hook, the tool then runs.

Hooks cover the tools that Jarvis runs itself. They do not cover the tools of the Claude and ChatGPT subscriptions or of ACP agents, or a shared Jarvis tool that one of these agents calls.

Jarvis reads hooks only from your own settings file, never from a project folder. A hook runs with your permissions.

[EXTENDING.md](../EXTENDING.md) has a full example.
