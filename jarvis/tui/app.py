"""The terminal UI.

One scrolling transcript and a composer. It reads the same turn events as the
web UI, so streaming, tool calls, approvals and errors behave the same way.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

from rich.markup import escape
from rich.syntax import Syntax
from rich.text import Text
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import Input, Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option

from .. import __version__
from ..llm import ProviderError
from ..runtime.agent import Agent, Turn
from ..runtime.config import EFFORTS, PERMISSION_MODES
from ..runtime.projects import ProjectError, describe
from ..runtime.services import Services
from . import copying
from .complete import match_commands

DARK = Theme(name="jarvis", primary="#e0a458", secondary="#8a8a8a", accent="#e0a458", foreground="#dcdcdc",
             background="#0f0f0f", surface="#161616", panel="#1d1d1d", success="#7fb069", warning="#e0a458",
             error="#e06c5c", dark=True)
LIGHT = Theme(name="jarvis-light", primary="#9a5b13", secondary="#6b6b6b", accent="#9a5b13", foreground="#1c1c1c",
              background="#fbfaf8", surface="#f1efeb", panel="#e8e5df", success="#3f7a2e", warning="#9a5b13",
              error="#b23a2a", dark=False)

PALETTE = {"primary": "#e0a458", "success": "#7fb069", "warning": "#e0a458", "error": "#e06c5c"}


def markup(text: str) -> Text:
    """Rich markup, with $primary, $success, $warning and $error taken from the active theme."""
    for name, colour in PALETTE.items():
        text = text.replace(f"${name}", colour)
    return Text.from_markup(text)


def colour(name: str) -> str:
    return PALETTE[name]


COMMANDS = {
    "/help": "Show commands and keys",
    "/new": "Start a new chat",
    "/resume": "Open an earlier chat",
    "/model": "Pick a provider and model",
    "/mode": "Set the permission mode",
    "/effort": "Set the reasoning effort",
    "/persona": "Pick a persona",
    "/compact": "Summarise older messages to free context",
    "/undo": "Put back the last file changes Jarvis made",
    "/rewind": "Go back to one of your earlier messages and edit it (or press Esc twice)",
    "/context": "Show context and token use",
    "/providers": "Show which providers are ready",
    "/usage": "Show subscription limits and tokens used",
    "/memory": "Show what Jarvis remembers. /memory undo takes back the last change this chat made",
    "/goal": "Keep working until a goal is met: /goal <condition>, /goal clear",
    "/remember": "Save a fact to memory: /remember <text>",
    "/side": "Open this chat's side chat (a copy of it), or go back from it",
    "/cwd": "Change the working folder: /cwd <path>",
    "/project": "Open a project and start a new chat in it: /project, or /project <path>",
    "/copy": "Copy the last reply, or: all, code, list, <number>",
    "/theme": "Switch between dark and light",
    "/voice": "Speak answers aloud, or stop speaking them (Ctrl+T dictates a message)",
    "/quit": "Leave Jarvis",
}
MODE_HELP = {"auto": "Edits and read-only commands run. Other commands ask first.",
             "bypass": "Never asks. Use it only where a mistake is cheap."}
_SUMMARY_KEYS = ("command", "path", "file_path", "pattern", "query", "url", "name", "prompt", "code")


def summarise(arguments: dict[str, Any], cwd: str = "") -> str:
    """One line that says what a tool call does. Paths inside the working folder are shown relative to it."""
    for key in _SUMMARY_KEYS:
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            if key in ("path", "file_path") and cwd:
                base = cwd.rstrip("/\\")
                head, separator = value[:len(base)], value[len(base):len(base) + 1]
                # A path with a drive letter is a Windows path: there the case of the letters does not count.
                inside = head.lower() == base.lower() if base[1:2] == ":" else head == base
                if inside and separator in ("/", "\\"):
                    value = value[len(base) + 1:]
            return " ".join(value.split())[:160]
    return " ".join(json.dumps(arguments, ensure_ascii=False).split())[:160] if arguments else ""


def partial_summary(raw: str) -> str:
    """The same line from arguments that are still streaming and not yet valid JSON."""
    try:
        return summarise(json.loads(raw))
    except ValueError:
        pass
    for key in _SUMMARY_KEYS:
        marker = f'"{key}":'
        index = raw.find(marker)
        if index >= 0:
            rest = raw[index + len(marker):].lstrip().lstrip('"')
            return rest.replace("\\n", " ").replace('\\"', '"')[:160]
    return ""


def short_path(path: str) -> str:
    home = str(Path.home())
    return "~" + path[len(home):] if path.startswith(home) else path


def tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:g}M"
    return f"{count / 1000:.0f}k" if count >= 10_000 else f"{count / 1000:.1f}k" if count >= 1000 else str(count)


# --- transcript widgets --------------------------------------------------------

class UserMessage(Static):
    def __init__(self, content: list[dict[str, Any]]):
        text = "\n".join(b["text"] for b in content if b["type"] == "text")
        extras = [f"[{b.get('name') or b['type']}]" for b in content if b["type"] in ("image", "document")]
        body = Text("❯ ", style="bold") + Text(text)
        if extras:
            body.append("  " + " ".join(extras), style="dim")
        super().__init__(body, classes="user")


class Thinking(Static):
    """Reasoning, shown while it streams, then folded to one line. Click to open."""

    def __init__(self, text: str = "", done: bool = False):
        super().__init__(classes="thinking")
        self.text, self.done, self.open = text, done, False

    def on_mount(self) -> None:
        self.refresh_body()

    def add(self, text: str) -> None:
        self.text += text
        self.refresh_body()

    def finish(self) -> None:
        if not self.done:
            self.done = True
            self.refresh_body()

    def on_click(self) -> None:
        if self.done:
            self.open = not self.open
            self.refresh_body()

    def refresh_body(self) -> None:
        words = len(self.text.split())
        if self.done and not self.open:
            self.update(Text(f"∴ Thought · {words} words", style="dim"))
        elif self.done:
            self.update(Text(self.text.strip(), style="dim italic"))
        else:
            tail = "\n".join(self.text.strip().splitlines()[-4:])
            self.update(Text("∴ Thinking\n", style="dim") + Text(tail, style="dim italic"))


class ToolCard(Static):
    """One tool call: a header line, then output that can be opened."""

    can_focus = True
    BINDINGS = [Binding("y", "decide('once')", "Allow", show=False), Binding("a", "decide('always')", "Always", show=False),
                Binding("n", "decide('deny')", "Deny", show=False), Binding("escape", "decide('deny')", "Deny", show=False),
                Binding("enter", "open", "Open", show=False)]

    def __init__(self, tool_id: str, name: str, origin: str = "client"):
        super().__init__(classes="tool")
        self.tool_id, self.tool_name, self.origin = tool_id, name, origin
        self.raw_input = ""
        self.arguments: dict[str, Any] | None = None
        self.output, self.is_error, self.meta = "", False, {}
        self.images = 0  # pictures the result carries, such as a screenshot
        self.runs: dict[int, dict[str, Any]] = {}  # sub-agent runs while they happen; a result carries them in meta
        self.state = "running"  # running | waiting | ok | error
        self.approval: dict[str, Any] | None = None
        self.open = False

    def on_mount(self) -> None:
        self.refresh_body()

    def action_decide(self, decision: str) -> None:
        if self.state == "waiting":
            self.app.decide(self, decision)  # type: ignore[attr-defined]

    def action_open(self) -> None:
        self.open = not self.open
        self.refresh_body()

    def on_click(self) -> None:
        if self.state != "waiting":
            self.action_open()

    def apply_run(self, event: dict[str, Any]) -> None:
        """One ``run.*`` event of a sub-agent."""
        run = self.runs.setdefault(event["run"], {"label": "", "status": "running", "steps": []})
        if event["type"] == "run.start":
            run["label"] = event["label"]
        elif event["type"] == "run.step":
            run["steps"].append(event["step"])
        elif event["type"] == "run.end":
            run["status"] = event["status"]

    def run_lines(self) -> list[Text]:
        """One short line for each sub-agent run: its state, its task and how many tool calls it made."""
        # What arrived as events is newer than the result's copy: a background run ends after its result.
        runs = list(self.runs.values()) or self.meta.get("runs") or []
        lines = []
        for run in runs:
            glyph, style = {"ok": ("✓", "$success"), "error": ("✕", "$error")}.get(run["status"], ("◌", "dim"))
            line = markup(f"  [{style}]{glyph}[/] {escape(run['label'] or 'Sub-agent')}")
            if count := len(run["steps"]):
                line.append(f" · {count} step{'s' if count != 1 else ''}", style="dim")
            lines.append(line)
        return lines

    def refresh_body(self) -> None:
        glyph, style = {"running": ("◌", "dim"), "waiting": ("?", "bold $warning"), "ok": ("●", "$success"),
                        "error": ("✕", "$error")}[self.state]
        cwd = getattr(self.app, "cwd", "")
        summary = summarise(self.arguments, cwd) if self.arguments is not None else partial_summary(self.raw_input)
        header = markup(f"[{style}]{glyph}[/] [bold]{escape(self.tool_name)}[/] ")
        header.append(summary, style="dim" if self.state != "waiting" else "")
        duration = self.meta.get("duration_ms")
        if duration and duration >= 1000:
            header.append(f"  {duration / 1000:.1f}s", style="dim")
        if self.images:
            header.append("  [image]" if self.images == 1 else f"  [{self.images} images]", style="dim")
        parts: list[Any] = [header, *self.run_lines()]
        if self.state == "waiting" and self.approval:
            command = self.arguments.get("command") if self.arguments else None
            if isinstance(command, str) and "\n" in command:
                parts.append(Text(command, style=""))
            parts.append(markup(
                f"  [bold]y[/] allow once   [bold]a[/] always allow {escape(self.approval['always'])}   [bold]n[/] deny"))
        elif self.meta.get("diff") and (self.open or self.state == "ok"):
            diff = self.meta["diff"]
            lines = diff.splitlines()
            shown = diff if self.open or len(lines) <= 24 else "\n".join(lines[:24])
            parts.append(Syntax(shown, "diff", theme="ansi_dark", background_color="default", word_wrap=True))
            if shown != diff:
                parts.append(Text(f"  … {len(lines) - 24} more lines, enter to open", style="dim"))
        elif self.output and (self.open or self.state == "error" or self.state == "running"):
            lines = self.output.rstrip().splitlines()
            limit = 200 if self.open else 8
            shown = lines[-limit:] if self.state == "running" else lines[:limit]
            parts.append(Text("\n".join("  " + line for line in shown), style=colour("error") if self.is_error else "dim"))
            if len(lines) > limit:
                parts.append(Text(f"  … {len(lines) - limit} more lines", style="dim"))
        elif self.output and self.state == "ok":
            count = len(self.output.rstrip().splitlines())
            header.append(f"  {count} line{'s' if count != 1 else ''}", style="dim")
        self.update(Text("\n").join(p for p in parts if isinstance(p, Text)) if all(isinstance(p, Text) for p in parts)
                    else _group(parts))


def _group(parts: list[Any]) -> Any:
    from rich.console import Group
    return Group(*parts)


class Note(Static):
    def __init__(self, text: str, level: str = "info"):
        style = {"warning": "$warning", "error": "$error"}.get(level, "dim")
        super().__init__(markup(f"[{style}]· {escape(text)}[/]"), classes="note")


def memory_note(change: dict[str, Any]) -> Note:
    """A memory change, shown as a quiet line. /memory undo takes it back."""
    from ..runtime.memory import describe
    return Note(describe(change))


def goal_note(content: list[dict[str, Any]]) -> Note:
    """The message that sends the model back to a goal, shown as a quiet line."""
    text = "\n".join(b["text"] for b in content if b["type"] == "text")
    missing = next((line for line in text.splitlines() if line.startswith("Still missing:")), "")
    return Note(f"Back to work on the goal. {missing}".strip())


class ErrorCard(Static):
    def __init__(self, error: dict[str, Any]):
        body = markup(f"[bold $error]✕ {escape(error.get('message') or 'Something failed.')}[/]")
        if error.get("hint"):
            body.append("\n  " + error["hint"], style="dim")
        super().__init__(body, classes="error")


# --- composer -------------------------------------------------------------------

class Composer(TextArea):
    """Enter sends. Ctrl+J or Shift+Enter adds a line. Up and Down walk the history when the box is empty."""

    BINDINGS = [Binding("ctrl+j", "newline", "New line", show=False)]

    def __init__(self) -> None:
        super().__init__(soft_wrap=True, show_line_numbers=False, compact=True, highlight_cursor_line=False,
                         placeholder="Message Jarvis   / for commands", id="composer")
        self.sent: list[str] = []
        self._cursor = 0

    def action_newline(self) -> None:
        self.insert("\n")

    async def _on_key(self, event: events.Key) -> None:
        app: Any = self.app
        if app.menu_key(event.key) or app.scroll_key(event.key, self.text):
            event.prevent_default()
            event.stop()
            return
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            text = self.text.strip()
            if text:
                self.sent.append(text)
                self._cursor = len(self.sent)
                self.clear()
                self.app.submit(text)  # type: ignore[attr-defined]
            return
        if event.key == "shift+enter":
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return
        if event.key == "up" and not self.text and self.app.queued:  # type: ignore[attr-defined]
            event.prevent_default()
            event.stop()
            self.load_text(self.app.take_queued())  # type: ignore[attr-defined]
            self.move_cursor(self.document.end)
            return
        if event.key in ("up", "down") and self.sent and (not self.text or self.text == self._recalled()):
            event.prevent_default()
            event.stop()
            self._cursor = max(0, min(len(self.sent), self._cursor + (-1 if event.key == "up" else 1)))
            self.load_text(self._recalled())
            self.move_cursor(self.document.end)
            return
        await super()._on_key(event)

    def recalling(self) -> bool:
        """The box holds an earlier message, unchanged, so Up and Down go on through the history."""
        return bool(self.text) and self.text == self._recalled()

    def _recalled(self) -> str:
        return self.sent[self._cursor] if self._cursor < len(self.sent) else ""


class CommandMenu(OptionList):
    """The commands that fit what is typed. The message box keeps the keyboard."""

    can_focus = False


# --- pickers --------------------------------------------------------------------

class Picker(ModalScreen[Any]):
    """A filterable list. Returns the picked value, or None."""

    BINDINGS = [Binding("escape", "dismiss(None)", "Close"), Binding("down", "move(1)", show=False),
                Binding("up", "move(-1)", show=False)]

    def __init__(self, title: str, rows: list[tuple[str, Any, str]], allow_custom: bool = False):
        super().__init__()
        self.title_text, self.rows, self.allow_custom = title, rows, allow_custom

    def compose(self) -> ComposeResult:
        with Vertical(id="picker"):
            yield Static(self.title_text, id="picker-title")
            yield Input(placeholder="Type your own answer, or pick one" if self.allow_custom else "Type to filter",
                        id="picker-filter")
            yield OptionList(id="picker-list")

    def on_mount(self) -> None:
        self._fill("")
        self.query_one(Input).focus()

    def _fill(self, needle: str) -> None:
        options = self.query_one(OptionList)
        options.clear_options()
        words = needle.lower().split()
        self._shown = [row for row in self.rows if all(word in f"{row[0]} {row[2]}".lower() for word in words)]
        if self.allow_custom and not self._shown:
            self._shown = []
        for label, _, hint in self._shown:
            line = Text(label)
            if hint:
                line.append(f"  {hint}", style="dim")
            options.add_option(Option(line))
        if self._shown:
            options.highlighted = 0

    @on(Input.Changed)
    def _filter(self, event: Input.Changed) -> None:
        self._fill(event.value)

    def action_move(self, step: int) -> None:
        options = self.query_one(OptionList)
        if self._shown:
            options.highlighted = ((options.highlighted or 0) + step) % len(self._shown)

    @on(Input.Submitted)
    def _submit(self, event: Input.Submitted) -> None:
        index = self.query_one(OptionList).highlighted
        typed = event.value.strip()
        if self.allow_custom and typed and typed.lower() not in (row[0].lower() for row in self._shown):
            self.dismiss(typed)  # an answer of the user's own
        else:
            self.dismiss(self._shown[index][1] if self._shown and index is not None else None)

    @on(OptionList.OptionSelected)
    def _select(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(self._shown[event.option_index][1])


# --- the app --------------------------------------------------------------------

class JarvisApp(App[None]):
    CSS = """
    Screen { background: $background; }
    #transcript { padding: 1 2 0 2; scrollbar-size-vertical: 1; scrollbar-color: $panel; scrollbar-color-hover: $secondary;
                  scrollbar-color-active: $secondary; scrollbar-background: $background;
                  scrollbar-background-hover: $background; scrollbar-background-active: $background; }
    #transcript > * { margin-bottom: 1; }
    .user { color: $foreground; background: $surface; padding: 0 1; }
    .thinking, .note { padding: 0 1; margin-bottom: 0; }
    .tool { padding: 0 1; margin-bottom: 0; }
    .tool:focus { background: $surface; }
    .error { padding: 0 1; border-left: thick $error; }
    Markdown { padding: 0 1; margin: 0; background: transparent; }
    #composer { height: auto; min-height: 1; max-height: 10; margin: 0 2; padding: 0 1; border: round $panel;
                background: $background; }
    #composer:focus { border: round $primary; }
    #hint { height: auto; margin: 0 3; color: $text-muted; }
    #commands { height: auto; max-height: 10; margin: 0 2; padding: 0 1; border: round $panel;
                background: $background; scrollbar-size-vertical: 1; text-wrap: nowrap; text-overflow: ellipsis; }
    #status { height: 1; margin: 0 3 0 3; color: $text-muted; }
    Picker { align: center middle; }
    #picker { width: 78; max-width: 95%; height: auto; max-height: 80%; background: $surface; border: round $primary;
              padding: 0 1; }
    #picker-title { text-style: bold; padding: 0 1; }
    #picker-filter { border: none; height: 1; padding: 0 1; background: $panel; }
    #picker-list { border: none; background: $surface; max-height: 20; padding: 0; }
    """
    BINDINGS = [Binding("escape", "stop", "Stop", show=False), Binding("ctrl+c", "interrupt", "Quit", show=False, priority=True),
                Binding("ctrl+n", "new_chat", "New chat", show=False), Binding("ctrl+o", "pick_model", "Model", show=False),
                Binding("ctrl+r", "resume", "Chats", show=False),
                Binding("ctrl+t", "dictate", "Dictate", show=False, priority=True),
                Binding("shift+up", "scroll_transcript('line_up')", show=False),
                Binding("shift+down", "scroll_transcript('line_down')", show=False)]
    ENABLE_COMMAND_PALETTE = False
    TITLE = "Jarvis"

    def __init__(self, services: Services | None = None, cwd: str | None = None, session_id: str | None = None,
                 overrides: dict[str, Any] | None = None):
        super().__init__()
        self._owns_services = services is None
        self.services = services or Services()
        self.agent = Agent(self.services)
        self.cwd = cwd or os.getcwd()
        self.session_id = session_id
        self.overrides = {k: v for k, v in (overrides or {}).items() if v}
        self.turn: Turn | None = None
        self.queued: list[str] = []  # messages to send after the running turn
        self.steering: list[str] = []  # messages sent into the running turn, not yet read by the model
        self.tools: dict[str, ToolCard] = {}
        self.asking: dict[str, Picker] = {}  # the questions on the screen
        self._answer: Markdown | None = None
        self._stream: Any = None
        self._thinking: Thinking | None = None
        self._ctx: dict[str, Any] = {}
        self._usage: dict[str, Any] = {}
        self._started = 0.0
        self._last_answer = ""
        self._live: list[str] = []  # the reply that is streaming and not yet saved, for /copy
        self._unseen_approval: ToolCard | None = None  # waits until the user is at the bottom again
        self.system_copy = copying.system_copy  # tests replace the clipboard program
        self._last_interrupt = 0.0
        self._last_escape = 0.0  # Esc twice on an empty message box opens /rewind
        self._route: tuple[str, str] | None = None
        self._reported = ""  # the name of the model the provider said is answering
        self._dictation = ""  # "listening" or "transcribing" while Ctrl+T dictation runs
        self._recorder: Any = None
        self._spoken: Any = None  # speaks the answer sentence by sentence while /voice is on
        self.recorder_factory: Any = None  # tests replace the microphone and the speakers
        self.player_factory: Any = None

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="transcript")
        yield Static("", id="hint")
        menu = CommandMenu(id="commands")
        menu.display = False
        yield menu
        yield Composer()
        yield Static("", id="status")

    async def on_mount(self) -> None:
        self.register_theme(DARK)
        self.register_theme(LIGHT)
        self.theme = "jarvis"
        self.transcript = self.query_one("#transcript", VerticalScroll)
        self.transcript.anchor()
        self.composer = self.query_one(Composer)
        self.menu = self.query_one(CommandMenu)
        self.composer.focus()
        self.set_interval(0.25, self.refresh_status)
        if self.session_id:
            await self.open_session(self.session_id)
        else:
            await self.welcome()
        self.services.projects.touch(self.cwd)  # the folder Jarvis starts in is a project in use
        self.run_worker(self.find_route(), exclusive=False)

    # --- transcript ----------------------------------------------------

    async def add(self, widget: Any) -> Any:
        await self.transcript.mount(widget)
        return widget

    async def welcome(self) -> None:
        project = describe(self.cwd)
        branch = f" on {escape(project['git_branch'])}" if project["git_branch"] else ""
        await self.add(Static(markup(
            f"[bold]Jarvis[/] [dim]{__version__} ·[/] [bold]{escape(project['name'])}[/]"
            f"[dim]{branch} · {escape(short_path(self.cwd))}[/]\n"
            "[dim]Enter sends · Ctrl+J new line · / commands · Esc stops · PgUp/PgDn scroll\n"
            "Ctrl+O model · Ctrl+R chats · Ctrl+T dictates[/]")))

    async def find_route(self) -> None:
        try:
            self._route = await self.services.registry.resolve(self.overrides.get("provider"), self.overrides.get("model"))
        except ProviderError as exc:
            await self.add(ErrorCard(exc.to_dict()))

    async def open_session(self, session_id: str) -> None:
        session = self.services.store.session(session_id)
        if session is None:
            await self.add(Note(f"There is no chat {session_id}.", "error"))
            self.session_id = None
            return
        await self.clear_transcript()
        self.session_id, self.cwd = session_id, session.get("cwd") or self.cwd
        self._ctx = session["state"].get("context") or {}
        if session.get("provider") and session.get("model"):
            self._route, self._reported = (session["provider"], session["model"]), ""
        await self.add(Static(markup(f"[bold]{escape(session['title'] or 'Chat')}[/] "
                                               f"[dim]{escape(short_path(self.cwd))}[/]")))
        for message in self.services.store.messages(session_id):
            await self.render_message(message)

    async def render_message(self, message: dict[str, Any]) -> None:
        if message["role"] == "user":
            if message.get("meta", {}).get("origin") == "goal":
                await self.add(goal_note(message["content"]))
            elif message.get("meta", {}).get("origin") == "session":
                for ref in message["meta"].get("reports") or [{}]:
                    await self.add(Note(f"Report from the session {ref.get('title', '')}".strip() + "."))
            else:
                await self.add(UserMessage(message["content"]))
            return
        cards: dict[str, ToolCard] = {}
        for item in message["content"]:
            if item["type"] == "text" and item["text"].strip():
                await self.add(Markdown(item["text"]))
                self._last_answer = item["text"]
            elif item["type"] == "thinking" and item.get("text", "").strip():
                await self.add(Thinking(item["text"], done=True))
            elif item["type"] == "tool_use":
                card = cards[item["id"]] = ToolCard(item["id"], item["name"], item.get("origin", "client"))
                card.arguments, card.state = item.get("input") or {}, "ok"
                await self.add(card)
            elif item["type"] == "tool_result" and item["tool_use_id"] in cards:
                card = cards[item["tool_use_id"]]
                card.output, card.is_error, card.meta = item.get("output", ""), bool(item.get("is_error")), item.get("meta") or {}
                card.images = len(item.get("images") or [])
                card.state = "error" if card.is_error else "ok"
                card.refresh_body()
        for change in message.get("meta", {}).get("memory") or []:
            await self.add(memory_note(change))
        error = message.get("meta", {}).get("error")
        if error:
            await self.add(ErrorCard(error))
        elif message.get("meta", {}).get("stop") == "cancelled":
            await self.add(Note("Stopped."))

    async def clear_transcript(self) -> None:
        await self.transcript.remove_children()
        self.transcript.anchor()  # a new view starts at the bottom and follows it
        self.tools.clear()
        self._unseen_approval, self._live, self._last_answer = None, [], ""
        self._answer = self._stream = self._thinking = None

    # --- input ---------------------------------------------------------

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        text = event.text_area.text
        rows: list[tuple[str, str]] = []
        if text.startswith("/") and not self.composer.recalling():
            workflows = [(f"/{w['name']}", w["description"]) for w in self.services.workflows.list()]
            rows = match_commands(text, [*COMMANDS.items(), *workflows])
        self.show_menu(rows)

    def show_menu(self, rows: list[tuple[str, str]]) -> None:
        """List the commands that fit above the message box. With no rows, the list closes."""
        self.menu.clear_options()
        options = []
        for name, about in rows:
            line = Text(f"{name:<11}", style="bold", no_wrap=True, overflow="ellipsis")
            line.append(f"  {about}", style="not bold dim")
            options.append(Option(line, id=name))
        self.menu.add_options(options)
        self.menu.display = bool(rows)
        if rows:
            self.menu.highlighted = 0
            self.query_one("#hint", Static).update("")
        else:
            self.show_queue()

    def menu_key(self, key: str) -> bool:
        """Keys the command list takes while it is open. True when the key is used up."""
        if not self.menu.display or self.menu.highlighted is None:
            return False
        name = self.menu.get_option_at_index(self.menu.highlighted).id or ""
        if key in ("up", "down"):
            self.menu.action_cursor_up() if key == "up" else self.menu.action_cursor_down()
        elif key == "escape":
            self.show_menu([])
        elif key == "tab" or (key == "enter" and self.composer.text not in {*COMMANDS, name}):
            self.complete_command(name)
        else:
            if key == "enter":
                self.show_menu([])
            return False
        return True

    def complete_command(self, name: str) -> None:
        self.composer.load_text(f"{name} ")
        self.composer.move_cursor(self.composer.document.end)
        self.composer.focus()
        self.show_menu([])

    @on(OptionList.OptionSelected, "#commands")
    def _command_clicked(self, event: OptionList.OptionSelected) -> None:
        self.complete_command(event.option.id or "")

    # --- scrolling -----------------------------------------------------

    def scroll_key(self, key: str, draft: str) -> bool:
        """Scroll the transcript from the message box. Keys that edit a draft keep doing that."""
        moves = {"pageup": "page_up", "pagedown": "page_down", "ctrl+home": "home", "ctrl+end": "end"}
        if "\n" not in draft:  # in a longer draft, Shift+Up and Shift+Down select text
            moves.update({"shift+up": "line_up", "shift+down": "line_down"})
        if not draft:
            moves.update({"home": "home", "end": "end"})
        if key not in moves:
            return False
        self.action_scroll_transcript(moves[key])
        return True

    def action_scroll_transcript(self, move: str) -> None:
        view = self.transcript
        {"page_up": view.scroll_page_up, "page_down": view.scroll_page_down, "line_up": view.scroll_up,
         "line_down": view.scroll_down, "home": view.scroll_home, "end": view.scroll_end}[move](animate=False)

    def following(self) -> bool:
        """The view stays with the newest output: the user has not scrolled up, or is back at the bottom."""
        # Textual's own flag. Comparing scroll_y with max_scroll_y is wrong for a frame after new output arrives.
        view = self.transcript
        return not view._anchor_released or view.scroll_y >= view.max_scroll_y

    def attend_approval(self) -> None:
        """Give the keyboard to a waiting tool call once the user is back at the bottom, where it shows."""
        card = self._unseen_approval
        if card is None or card.state != "waiting":
            self._unseen_approval = None
        elif self.following() and len(self.screen_stack) == 1:
            self._unseen_approval = None
            card.focus()

    def show_queue(self) -> None:
        """Messages waiting for the model, above the composer."""
        lines = [markup(f"[$primary]↳[/] [dim]steering:[/] {escape(text[:100])}") for text in self.steering]
        lines += [markup(f"[dim]queued:[/] {escape(text[:100])}") for text in self.queued]
        if self.queued:
            lines.append(Text("↑ edits the last queued message", style="dim"))
        self.query_one("#hint", Static).update(Text("\n").join(lines) if lines else "")

    def take_queued(self) -> str:
        text = self.queued.pop()
        self.show_queue()
        return text

    def submit(self, text: str) -> None:
        self.show_menu([])
        if text.split(" ")[0] != "/copy":
            self.transcript.scroll_end(animate=False)  # what the user sends is shown, and followed
        if text.startswith("/"):
            self.query_one("#hint", Static).update("")
            self.run_worker(self.command(text), exclusive=False)
        elif self.turn and not self.turn.done:
            # Steer the running turn when the provider can take it, else send after the turn.
            if self.turn.steer([{"type": "text", "text": text}]):
                self.steering.append(text)
            else:
                self.queued.append(text)
            self.show_queue()
        else:
            self.run_worker(self.send(text), exclusive=False)

    async def send(self, text: str) -> None:
        if self.session_id is None:
            self.session_id = self.services.store.create_session(cwd=self.cwd)["id"]
        content = [{"type": "text", "text": text}]
        await self.add(UserMessage(content))
        try:
            self.turn = self.agent.start_turn(self.session_id, content, **self.overrides)
        except RuntimeError as exc:
            await self.add(Note(str(exc), "error"))
            return
        self._started = time.monotonic()
        self._answer = self._stream = self._thinking = None
        self._live = []
        turn, seen = self.turn, 0
        async for event in turn.events():
            seen += 1
            await self.handle(event)
            if event["type"] == "turn.end":
                break  # a memory review may still run; its changes follow on their own
        self.run_worker(self.late_events(turn, seen), exclusive=False)
        if self.queued:
            text = self.queued.pop(0)
            self.show_queue()
            await self.send(text)

    async def late_events(self, turn: Any, seen: int) -> None:
        """Memory changes from the review that runs after the answer, shown while the chat stays open."""
        index = 0
        async for event in turn.events():
            index += 1
            if index > seen and event["type"] == "memory" and self.session_id == turn.session_id:
                await self.add(memory_note(event["change"]))

    async def handle(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "turn.start" or kind == "turn.route":
            self._route, self._reported = (event["provider"], event["model"]), ""
        elif kind == "turn.model":
            self._reported = event["model_name"]
        elif kind == "text.delta":
            await self.end_thinking()
            if self._answer is None:
                self._answer = await self.add(Markdown(""))
                self._stream = Markdown.get_stream(self._answer)
                self._last_answer = ""
                self._live.append("")
            self._last_answer += event["text"]
            self._live[-1] += event["text"]
            if self._spoken is not None:
                self._spoken.feed(event["text"])
            await self._stream.write(event["text"])
        elif kind == "thinking.delta":
            await self.end_answer()
            if self._thinking is None:
                self._thinking = await self.add(Thinking())
            self._thinking.add(event["text"])
        elif kind in ("tool.start", "tool.call", "approval.request"):
            await self.end_answer()
            await self.end_thinking()
            card = self.tools.get(event["id"])
            if card is None:
                card = self.tools[event["id"]] = await self.add(
                    ToolCard(event["id"], event.get("name", "tool"), event.get("origin", "client")))
            if "input" in event:
                card.arguments = event["input"]
            if kind == "approval.request":
                card.state, card.approval = "waiting", event
                if self.following():
                    card.focus()
                    card.scroll_visible()
                else:  # the user is reading further up: do not move the view, or take y and n unseen
                    self._unseen_approval = card
                self.bell()
            card.refresh_body()
        elif kind == "tool.input.delta" and event["id"] in self.tools:
            card = self.tools[event["id"]]
            card.raw_input += event["delta"]
            card.refresh_body()
        elif kind == "tool.output.delta" and event["id"] in self.tools:
            card = self.tools[event["id"]]
            card.output += event["text"]
            card.refresh_body()
        elif kind.startswith("run.") and event["id"] in self.tools:
            card = self.tools[event["id"]]
            card.apply_run(event)
            card.refresh_body()
        elif kind == "approval.resolved" and event["id"] in self.tools:
            card = self.tools[event["id"]]
            card.state, card.approval = "running", None
            card.refresh_body()
            self.composer.focus()
        elif kind == "tool.result" and event["id"] in self.tools:
            card = self.tools[event["id"]]
            card.output, card.is_error, card.meta = event["output"], event["is_error"], event.get("meta") or {}
            card.images = len(event.get("images") or [])
            card.state, card.approval = ("error" if card.is_error else "ok"), None
            card.refresh_body()
        elif kind == "turn.steer":
            await self.end_answer()
            await self.end_thinking()
            self._live = []  # the reply up to here is saved now
            if event.get("origin") == "goal":
                await self.add(goal_note(event["content"]))  # written by Jarvis, not by the user
                return
            if event.get("origin") == "session":
                return  # a session's report: the child_report event shows it
            if self.steering:
                self.steering.pop(0)
            self.show_queue()
            await self.add(UserMessage(event["content"]))
        elif kind == "question.request":
            rows = [(option, option, "") for option in event["options"]]
            self.bell()
            picker = self.asking[event["id"]] = Picker(event["question"], rows, allow_custom=True)
            self.push_screen(picker, lambda answer, question_id=event["id"]: self.answer(question_id, answer))
        elif kind == "question.resolved":
            if self.asking.pop(event["id"], None) is self.screen:  # no answer came: the agent stopped waiting
                self.screen.dismiss(None)
        elif kind == "usage":
            self._usage, self._ctx = event["usage"], event["context"]
        elif kind == "notice":
            await self.add(Note(event["text"], event["level"]))
        elif kind == "memory":
            await self.add(memory_note(event["change"]))
        elif kind == "child_report":
            first = (event.get("report") or "").strip().splitlines()[:1]
            await self.add(Note(f"Report from the session {event.get('title', '')}: " + (first[0][:200] if first else "no answer.")))
        elif kind == "turn.end":
            await self.end_answer()
            self._live = []
            if self._spoken is not None:
                self._spoken.stop() if event["reason"] == "cancelled" else self._spoken.finish()
            await self.end_thinking()
            for card in self.tools.values():
                if card.state == "waiting":
                    card.state, card.approval = "error", None
                    card.refresh_body()
            if event["reason"] == "error" and event.get("error"):
                await self.add(ErrorCard(event["error"]))
            elif event["reason"] == "cancelled":
                await self.add(Note("Stopped."))
            if event["reason"] != "cancelled":
                self.queued = self.steering + self.queued  # not read by the model: send them next
            self.steering = []
            self.show_queue()
            self.turn = None
            self.composer.focus()

    async def end_answer(self) -> None:
        if self._stream is not None:
            await self._stream.stop()
        self._answer = self._stream = None

    async def end_thinking(self) -> None:
        if self._thinking is not None:
            self._thinking.finish()
        self._thinking = None

    def answer(self, question_id: str, answer: Any) -> None:
        if self.turn:
            self.turn.answer(question_id, str(answer or ""))

    def decide(self, card: ToolCard, decision: str) -> None:
        if self.turn:
            self.turn.approve(card.tool_id, decision)

    # --- status --------------------------------------------------------

    def refresh_status(self) -> None:
        self.attend_approval()
        chat = self.services.settings.chat
        route = "no model"
        if self._route:
            route = f"{self._route[0]} · {self._reported or self.services.registry.known_name(*self._route)}"
        parts = [route, self.overrides.get("permission_mode") or chat["permission_mode"]]
        effort = self.overrides.get("effort") or chat["effort"]
        if effort:
            parts.append(effort)
        used, window = self._ctx.get("used"), self._ctx.get("window")
        if used:
            parts.append(f"ctx {used * 100 // window}% of {tokens(window)}" if window else f"ctx {tokens(used)}")
        parts.append(short_path(self.cwd))
        left = " · ".join(parts)
        if self.turn and not self.turn.done:
            spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(time.monotonic() * 10) % 10]
            waiting = any(card.state == "waiting" for card in self.tools.values())
            busy = "waiting for you" if waiting else f"working {time.monotonic() - self._started:.0f}s · esc to stop"
            left = f"[$primary]{spinner}[/] {busy} · {escape(left)}"
        else:
            left = escape(left)
        if not self.following():
            left = f"[$primary]↓[/] scrolled up · ctrl+end returns · {left}"
        if self._dictation:
            doing = "listening · ctrl+t stops" if self._dictation == "listening" else "transcribing"
            left = f"[$primary]●[/] {doing} · {left}"
        status = self.query("#status")
        if status:  # the timer can fire once more while the app closes
            status.first(Static).update(markup(left))

    # --- commands ------------------------------------------------------

    async def command(self, text: str) -> None:
        name, _, argument = text.partition(" ")
        argument = argument.strip()
        handlers = {"/help": self.cmd_help, "/new": self.action_new_chat, "/resume": self.action_resume,
                    "/model": self.action_pick_model, "/mode": self.cmd_mode, "/effort": self.cmd_effort,
                    "/persona": self.cmd_persona, "/compact": self.cmd_compact, "/undo": self.cmd_undo, "/rewind": self.cmd_rewind,
                    "/context": self.cmd_context,
                    "/providers": self.cmd_providers,
                    "/theme": self.cmd_theme, "/quit": self.cmd_quit, "/exit": self.cmd_quit, "/usage": self.cmd_usage,
                    "/side": self.cmd_side, "/voice": self.cmd_voice}
        if name == "/cwd":
            await self.cmd_cwd(argument)
        elif name == "/project":
            await self.cmd_project(argument)
        elif name == "/remember":
            await self.cmd_remember(argument)
        elif name == "/memory":
            await self.cmd_memory(argument)
        elif name == "/goal":
            await self.cmd_goal(argument)
        elif name == "/copy":
            await self.cmd_copy(argument)
        elif name in handlers:
            result = handlers[name]()
            if asyncio.iscoroutine(result):
                await result
        elif (expanded := self.services.workflows.expand(name[1:], argument)) is not None:
            self.submit(expanded)  # a saved workflow: send its text as a message
        else:
            await self.add(Note(f"There is no command {name}. Type /help.", "warning"))

    async def cmd_help(self) -> None:
        lines = "\n".join(f"[bold]{name:<11}[/] [dim]{about}[/]" for name, about in COMMANDS.items())
        keys = ("[dim]Enter sends · Ctrl+J new line · Tab completes a command · Up recalls · Esc stops a turn\n"
                "PgUp/PgDn scroll a page · Shift+Up/Down scroll a line · Ctrl+Home/End jump to the top or bottom\n"
                "With an empty message box, Home/End jump too\n"
                "Ctrl+T dictates a message: speak, then pause or press Ctrl+T again\n"
                "On a tool call: y allow · a always · n deny · Enter opens the output[/]")
        await self.add(Static(markup(f"{lines}\n\n{keys}")))

    async def action_new_chat(self) -> None:
        if self.busy():
            return
        self.session_id, self._ctx, self._usage = None, {}, {}
        await self.clear_transcript()
        await self.welcome()

    def action_resume(self) -> None:
        if self.busy():
            return
        rows = [(s["title"] or "Untitled", s["id"], f"{time.strftime('%d %b %H:%M', time.localtime(s['updated_at']))} · "
                 f"{self.services.registry.known_name(s.get('provider'), s.get('model'))}") for s in self.services.store.sessions()
                if s.get("message_count") and not s["state"].get("side_of")]
        if not rows:
            self.run_worker(self.add(Note("There are no earlier chats.")), exclusive=False)
            return
        self.push_screen(Picker("Open a chat", rows), self._opened)

    def _opened(self, session_id: str | None) -> None:
        if session_id:
            self.run_worker(self.open_session(session_id), exclusive=False)

    def action_pick_model(self) -> None:
        if not self.busy():
            self.run_worker(self._pick_model(), exclusive=False)

    async def _pick_model(self) -> None:
        note = await self.add(Note("Loading models…"))
        ready = [row for row in await self.services.registry.overview() if row["ready"]]

        async def load(row: dict[str, Any]) -> list[tuple[str, Any, str]]:
            try:
                models = await asyncio.wait_for(self.services.registry.models(row["id"]), 25)
            except (ProviderError, asyncio.TimeoutError):
                return []
            return [(f"{row['label']} / {model.name}", (row["id"], model.id), model.id) for model in models]

        rows = [item for group in await asyncio.gather(*(load(row) for row in ready)) for item in group]
        await note.remove()
        if not rows:
            await self.add(Note("No provider is ready. See /providers.", "warning"))
            return
        self.push_screen(Picker("Pick a model", rows), self._picked_model)

    def _picked_model(self, route: tuple[str, str] | None) -> None:
        if route:
            self._route, self._reported = route, ""
            self.overrides.pop("provider", None)
            self.overrides.pop("model", None)
            self.services.settings.set_chat(provider=route[0], model=route[1])
            if self.session_id:
                self.services.store.update_session(self.session_id, provider=route[0], model=route[1])

    def cmd_mode(self) -> None:
        rows = [(mode, mode, MODE_HELP[mode]) for mode in PERMISSION_MODES]
        self.push_screen(Picker("Permission mode", rows), lambda mode: self._set("permission_mode", mode))

    def cmd_effort(self) -> None:
        rows = [("default", "", "Let the model decide")] + [(effort, effort, "") for effort in EFFORTS]
        self.push_screen(Picker("Reasoning effort", rows), lambda effort: self._set("effort", effort or None, effort is not None))

    def cmd_persona(self) -> None:
        rows = [(name, name, "") for name in self.services.personas()]
        self.push_screen(Picker("Persona", rows), lambda name: self._set("persona", name))

    def _set(self, key: str, value: Any, chosen: bool | None = None) -> None:
        if value is None and not chosen:
            return
        self.overrides.pop(key, None)
        self.services.settings.set_chat(**{key: value})

    async def cmd_compact(self) -> None:
        if self.busy() or not self.session_id:
            return
        note = await self.add(Note("Compacting…"))
        try:
            message = await self.agent.compact(self.session_id)
        except ProviderError as exc:
            message = f"Could not compact: {exc.message}"
        await note.remove()
        await self.add(Note(message))

    async def cmd_undo(self) -> None:
        if not self.session_id:
            await self.add(Note("There is no file change to undo in this chat."))
            return
        try:
            result = self.agent.undo(self.session_id)
        except RuntimeError as exc:
            await self.add(Note(str(exc), "warning"))
            return
        lines = [f"restored {short_path(path)}" for path in result["restored"]]
        lines += [f"deleted {short_path(path)}" for path in result["deleted"]]
        lines += [f"skipped {short_path(row['path'])}: {row['reason']}" for row in result["skipped"]]
        await self.add(Note(result["message"]))
        for line in lines:
            await self.add(Note(line))

    async def cmd_rewind(self) -> None:
        """Pick one of your earlier messages, go back to just before it, and get its text back to edit."""
        if self.busy():
            return
        messages = [m for m in self.services.store.messages(self.session_id) if m["role"] == "user"
                    and not m["meta"].get("origin")] if self.session_id else []
        if not messages:
            await self.add(Note("There is no earlier message of yours to go back to."))
            return
        rows = []
        for message in reversed(messages):
            text = " ".join(" ".join(b["text"] for b in message["content"] if b["type"] == "text").split())
            rows.append((text[:80] or "[attachment]", message["id"], time.strftime("%H:%M", time.localtime(message["created_at"]))))
        self.push_screen(Picker("Go back to before this message", rows), self._rewind_picked)

    def _rewind_picked(self, message_id: int | None) -> None:
        if message_id is None or not self.session_id:
            return
        if not self.agent.rewind_has_files(self.session_id, message_id):
            self.run_worker(self._rewind(message_id, False), exclusive=False)
            return
        rows = [("Put the files back as well", True, "undo the file changes of those turns"),
                ("Keep the files as they are", False, "")]

        def chosen(choice: bool | None) -> None:
            if choice is not None:
                self.run_worker(self._rewind(message_id, choice), exclusive=False)

        self.push_screen(Picker("Those turns changed files", rows), chosen)

    async def _rewind(self, message_id: int, restore_files: bool) -> None:
        assert self.session_id
        try:
            result = self.agent.rewind(self.session_id, message_id, restore_files)
        except (RuntimeError, LookupError) as exc:
            await self.add(Note(str(exc), "warning"))
            return
        await self.open_session(self.session_id)
        await self.add(Note(result["message"]))
        if result["files"] and (result["files"]["skipped"] or "changed again" in result["files"]["message"]):
            await self.add(Note(result["files"]["message"], "warning"))
        self.composer.load_text(result["text"])
        self.composer.move_cursor(self.composer.document.end)
        self.composer.focus()

    async def cmd_context(self) -> None:
        used, window = self._ctx.get("used"), self._ctx.get("window")
        usage = self._usage
        lines = [f"Context: {tokens(used)} of {tokens(window)}" if used and window else f"Context: {tokens(used or 0)} used"]
        if usage:
            lines.append(f"Last turn: {tokens(usage.get('input', 0))} in · {tokens(usage.get('output', 0))} out · "
                         f"{tokens(usage.get('cache_read', 0))} cached")
        await self.add(Note(" · ".join(lines)))

    async def cmd_providers(self) -> None:
        note = await self.add(Note("Checking providers…"))
        rows = await self.services.registry.overview()
        await note.remove()
        lines = []
        for row in rows:
            mark = "[$success]●[/]" if row["ready"] else "[dim]○[/]"
            hint = f"  [dim]{escape(row['hint'])}[/]" if row["hint"] and not row["ready"] else ""
            lines.append(f"{mark} [bold]{escape(row['label']):<20}[/] [dim]{row['kind']:<12}[/] {escape(row['detail'])}{hint}")
        await self.add(Static(markup("\n".join(lines))))

    async def cmd_usage(self) -> None:
        note = await self.add(Note("Reading usage…"))
        report = await self.agent.usage(refresh=True)
        await note.remove()
        lines = []
        for row in report["limits"]:
            lines.append(f"[bold]{escape(row['label'])}[/]")
            for window in row["windows"]:
                reset = time.strftime("%d %b %H:%M", time.localtime(window["resets_at"])) if window.get("resets_at") else "unknown"
                bar = "█" * round(window["used"] * 20) + "░" * (20 - round(window["used"] * 20))
                lines.append(f"  {window['name']:<14} [$primary]{bar}[/] {window['used'] * 100:>3.0f}%  [dim]resets {reset}[/]")
        if not report["limits"]:
            lines.append("[dim]No subscription has reported its limits yet. They appear after the first turn.[/]")
        for row in report["totals"][:8]:
            lines.append(f"[dim]{escape(row['provider'])} · {escape(row['model_name'])}  {row['turns']} turns · "
                         f"{tokens(row['input'] + row['cache_read'] + row['cache_write'])} in · {tokens(row['output'])} out[/]")
        await self.add(Static(markup("\n".join(lines))))

    async def cmd_memory(self, argument: str = "") -> None:
        from ..runtime.memory import MemoryError_, describe
        if argument != "undo":
            await self.add(Markdown(self.services.memory.prompt() or "Nothing saved yet."))
            return
        changes = [row for row in self.services.memory.changes(session_id=self.session_id) if not row.get("undone")]
        if not self.session_id or not changes:
            await self.add(Note("This chat made no memory change to undo."))
            return
        try:
            await self.add(Note(f"Undone. {describe(self.services.memory.undo(changes[0]['id']))}"))
        except MemoryError_ as exc:
            await self.add(Note(str(exc), "error"))

    async def cmd_goal(self, argument: str) -> None:
        if self.session_id is None:
            self.session_id = self.services.store.create_session(cwd=self.cwd)["id"]
        session = self.services.store.session(self.session_id) or {"state": {}}
        if not argument:
            goal = session["state"].get("goal")
            await self.add(Note(f"Goal: {goal}" if goal else "No goal is set. Set one with /goal <condition>."))
            return
        goal = None if argument.lower() in ("clear", "off", "none") else argument
        self.services.store.update_session(self.session_id, state={**session["state"], "goal": goal})
        await self.add(Note(f"Goal set: {goal}. Jarvis keeps working until it is met." if goal else "Goal cleared."))

    async def cmd_remember(self, argument: str) -> None:
        from ..runtime.memory import MemoryError_
        if not argument:
            await self.add(Note("Say what to remember: /remember <text>", "warning"))
            return
        try:
            await self.add(Note(f"Memory: {self.services.memory.add('memory', argument)}"))
        except MemoryError_ as exc:
            await self.add(Note(str(exc), "error"))

    async def cmd_side(self) -> None:
        if self.busy() or not self.session_id:
            return
        current = self.services.store.session(self.session_id) or {}
        parent = current.get("state", {}).get("side_of")
        if parent:  # in a side chat, /side goes back to the chat it belongs to
            await self.open_session(parent)
            return
        side = self.agent.side_chat(self.session_id)
        if side:
            await self.open_session(side["id"])
            await self.add(Note("This is a side chat, a copy of this chat. The original stays as it was. Type /side to go back."))

    async def cmd_cwd(self, argument: str) -> None:
        target = Path(argument).expanduser() if argument else None
        if target is None or not target.is_dir():
            await self.add(Note(f"Working folder: {short_path(self.cwd)}. Change it with /cwd <path>.",
                                "info" if not argument else "error"))
            return
        self.cwd = str(target.resolve())
        if self.session_id:
            self.services.store.update_session(self.session_id, cwd=self.cwd)
        await self.add(Note(f"Working folder: {short_path(self.cwd)}"))

    async def cmd_project(self, argument: str) -> None:
        if self.busy():
            return
        if argument:
            await self.enter_project(argument)
            return
        rows = []
        for project in self.services.projects.list():
            if project["exists"]:
                chats = f"{project['chats']} chat{'' if project['chats'] == 1 else 's'}"
                details = [short_path(project["path"]), project["git_branch"] or "", chats]
                rows.append((project["name"], project["path"], " · ".join(part for part in details if part)))
        if not rows:
            await self.add(Note("There are no projects yet. Open a folder with /project <path>."))
            return
        self.push_screen(Picker("Open a project", rows), self._picked_project)

    def _picked_project(self, path: str | None) -> None:
        if path:
            self.run_worker(self.enter_project(path), exclusive=False)

    async def enter_project(self, path: str) -> None:
        """Work in the project's folder from now on, in a new chat."""
        try:
            project = self.services.projects.open(path)
        except ProjectError:
            await self.add(Note(f"There is no folder at {path}.", "error"))
            return
        self.cwd = project["path"]
        await self.action_new_chat()

    async def cmd_copy(self, argument: str) -> None:
        entries = copying.conversation(self.services.store.messages(self.session_id)) if self.session_id else []
        live = "\n\n".join(self._live).strip("\n")
        if live:
            copying.add(entries, "assistant", live)
        if argument.lower() == "list":
            lines = [f"[bold]{number:>3}[/]  {speaker:<7}[dim]{escape(preview)}[/]"
                     for number, speaker, preview in copying.listing(entries)]
            self.transcript.scroll_end(animate=False)
            await self.add(Static(markup("\n".join(lines))) if lines else Note("There is nothing to copy yet."))
            return
        try:
            chosen = copying.select(entries, argument)
        except copying.CopyError as exc:
            self.notify(str(exc), severity="warning", markup=False)
            await self.add(Note(str(exc), "warning"))
            return
        # Both ways: OSC 52 reaches your own machine over SSH, and a system program covers terminals without it.
        self.copy_to_clipboard(chosen.text)
        copied = await asyncio.to_thread(self.system_copy, chosen.text)
        size = f"{len(chosen.text):,} character{'' if len(chosen.text) == 1 else 's'}"
        message = f"Copied {chosen.label} ({size})."
        if not copied:
            message = f"Sent {chosen.label} ({size}) to the terminal. If paste is empty, the terminal blocks copying."
        self.notify(message, markup=False)  # a toast shows even when the view is scrolled up

    def cmd_theme(self) -> None:
        theme = LIGHT if self.theme == "jarvis" else DARK
        PALETTE.update(primary=theme.primary, success=theme.success or "", warning=theme.warning or "",
                       error=theme.error or "")
        self.theme = theme.name

    def cmd_quit(self) -> None:
        self.exit()

    # --- keys ----------------------------------------------------------

    def busy(self) -> bool:
        if self.turn and not self.turn.done:
            self.run_worker(self.add(Note("Wait for the turn to finish, or press Esc to stop it.", "warning")), exclusive=False)
            return True
        return False

    # --- voice ---------------------------------------------------------

    def _voice_problem(self, what: str) -> str:
        from ..runtime import local_voice, media
        engine = media.voice_engine(self.services.registry, what)
        if engine == "local":
            return local_voice.not_ready_message(what)
        if engine is None:
            return media.NO_STT if what == "stt" else media.NO_TTS
        return f"Jarvis does not know the provider in voice.{what}. Run `jarvis voice status` to see what is set."

    def action_dictate(self) -> None:
        """Ctrl+T starts dictation. Pressed again while Jarvis listens, it stops and transcribes."""
        if self._dictation == "listening" and self._recorder is not None:
            self._recorder.stop()
        elif not self._dictation:
            self.run_worker(self.dictate(), exclusive=False)

    async def dictate(self) -> None:
        """Record until the speaker pauses, transcribe, and put the words in the message box to edit or send."""
        from ..runtime import local_voice, media
        if not media.capabilities(self.services.registry)["stt"]:
            await self.add(Note(self._voice_problem("stt"), "warning"))
            return
        if self._spoken is not None:
            self._spoken.stop()  # do not record Jarvis's own voice
        self._recorder = (self.recorder_factory or local_voice.Recorder)()
        self._dictation = "listening"
        self.refresh_status()
        try:
            pcm = await self._recorder.record()
            if not pcm:
                await self.add(Note("Jarvis heard nothing. Press Ctrl+T and speak."))
                return
            self._dictation = "transcribing"
            self.refresh_status()
            text = await media.transcribe(self.services.registry, local_voice.wav_bytes(pcm, self._recorder.rate),
                                          "speech.wav", "audio/wav")
        except (local_voice.VoiceError, media.MediaError) as exc:
            await self.add(Note(str(exc), "error"))
            return
        finally:
            self._dictation, self._recorder = "", None
            self.refresh_status()
        if not text.strip():
            await self.add(Note("Jarvis could not make out any words. Try again closer to the microphone."))
            return
        before = self.composer.text.rstrip()
        self.composer.load_text(f"{before} {text.strip()}" if before else text.strip())
        self.composer.move_cursor(self.composer.document.end)
        self.composer.focus()

    async def cmd_voice(self) -> None:
        """Turn spoken answers on or off."""
        from ..runtime import local_voice, media
        if self._spoken is not None:
            self._spoken.close()
            self._spoken = None
            await self.add(Note("Jarvis no longer speaks its answers."))
            return
        if not media.capabilities(self.services.registry)["tts"]:
            await self.add(Note(self._voice_problem("tts"), "warning"))
            return
        registry = self.services.registry

        async def synthesize(text: str) -> bytes:
            try:
                return local_voice.to_pcm(b"".join([chunk async for chunk in media.speak(registry, text)]))
            except media.MediaError as exc:
                raise local_voice.VoiceError(str(exc)) from exc

        def failed(message: str) -> None:
            self.run_worker(self.add(Note(message, "error")), exclusive=False)

        player = self.player_factory() if self.player_factory else None
        self._spoken = local_voice.SpokenAnswers(synthesize, player, failed)
        await self.add(Note("Jarvis speaks its answers now. Esc silences it, and /voice turns it off."))

    def action_stop(self) -> None:
        if self._spoken is not None and self._spoken.player.playing:
            self._spoken.stop()
            if not (self.turn and not self.turn.done):
                return
        if self.turn and not self.turn.done:
            self.queued.clear()
            self.steering.clear()
            self.turn.cancel()
            return
        if self.composer.text.strip():
            return
        now = time.monotonic()
        if now - self._last_escape < 0.8:
            self._last_escape = 0.0
            self.run_worker(self.cmd_rewind(), exclusive=False)
        else:
            self._last_escape = now

    def action_interrupt(self) -> None:
        """Ctrl+C stops a running turn; pressed twice within two seconds it quits."""
        now = time.monotonic()
        selected = self.screen.get_selected_text()
        if selected:
            self.copy_to_clipboard(selected)
            self.screen.clear_selection()
            return
        if self.turn and not self.turn.done:
            self.action_stop()
        elif now - self._last_interrupt < 2:
            self.exit()
        else:
            self.run_worker(self.add(Note("Press Ctrl+C again to quit.")), exclusive=False)
        self._last_interrupt = now

    async def on_unmount(self) -> None:
        if self._recorder is not None:
            self._recorder.stop()
        if self._spoken is not None:
            self._spoken.close()
        if self.turn and not self.turn.done:
            self.turn.cancel()
            await self.turn.wait()
        if self._owns_services:
            await self.services.aclose()


def run(cwd: str | None = None, session_id: str | None = None, overrides: dict[str, Any] | None = None) -> None:
    JarvisApp(cwd=cwd, session_id=session_id, overrides=overrides).run()
