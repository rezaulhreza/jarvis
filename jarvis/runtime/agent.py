"""The agent loop.

A ``Turn`` takes one user message to a finished answer: it streams the model,
runs tool calls with approval, retries what can be retried, and saves what was
produced even when the turn is stopped or fails. Both UIs read the same events.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import re
import shlex
import time
from collections.abc import AsyncIterator
from typing import Any

from ..llm import ProviderError, Request, complete
from ..llm import types as ev
from ..llm.base import Provider
from ..llm.convert import fit_images, one_line, transcript
from ..llm.names import model_name
from ..llm.prices import Prices
from ..llm.pricing import Meter, combine, shown_cost
from ..llm.types import Approval, Block, ToolSpec
from .checkpoints import TRACKED
from .hooks import Hooks
from .prompts import system_prompt
from .services import Services
from .titles import Titles
from .tools import Tool, ToolContext, ToolResult, changed_paths, clip, resolve, schema, validate
from .usage_report import report as usage_page

log = logging.getLogger("jarvis.agent")

MAX_RETRIES = 3
KEEP_TURNS = 2  # user turns kept word for word when a conversation is compacted
KEEP_TOOL_OUTPUT_TURNS = 3  # user turns whose tool output is always sent in full
PRUNE_OVER, PRUNE_KEEP = 1500, 400  # older tool output longer than this is cut to its first characters
# Failures where another provider may still work.
_FALLBACK_KINDS = {"quota", "auth", "signed_out", "not_installed", "network", "overloaded", "rate_limit", "not_found"}
_DESCRIBE = ("Describe this image for a model that cannot see it. Give every detail that could matter, "
             "and copy any text in the image word for word.")
_SUBAGENT = ("You are a sub-agent. Do the task you are given and nothing else. You see none of the main conversation, "
             "so use your tools to find what you need. End with a short, complete report of what you found or did: "
             "the main agent reads only that report.")
GOAL_ROUNDS = 8  # extra rounds a goal may ask for in one turn
_GOAL_CHECK = ("Decide whether a goal has been met. Answer with MET or NOT MET on the first line. On the second line "
               "say in one sentence what is still missing, or what shows that it is met. Judge only from the record.")
SUBAGENT_STEPS = 30
SWARM_WIDTH = 4  # sub-agents that run at the same time
MAX_CHILDREN = 4  # sessions one chat may have running at the same time
REPORT_GATHER = 1.5  # seconds an idle chat waits for more reports, so reports that arrive together share one turn
REPORT_LIMIT = 2000  # characters of a session's last answer that go back to the chat that started it
RUN_OUTPUT_LIMIT = 2000  # characters of a sub-agent step's output kept for the run view
_SUMMARISE = ("Summarise the conversation below so the work can continue without it. Keep: what the user wants, "
              "decisions made, facts found, files and commands that matter, and what is still open. "
              "Write plain notes, no preamble.")

_REVIEW = """You keep the long-term memory of a personal assistant. Read the saved entries and the conversation, \
then decide what to change so that later conversations go better.

Save only what stays true and will matter again: who the user is, their preferences and projects, corrections \
they made, facts about their machine and tools. Do not save the task of the moment, passing details, guesses, \
passwords, keys or other secrets. Each entry is one short sentence.

Answer with one change per line, in exactly these forms:
ADD user: <a fact about the user>
ADD memory: <a note of your own, such as a lesson or an environment fact>
UPDATE user 2: <the corrected entry>
The number is the number of a saved entry below. When a saved entry is wrong or out of date, update it \
instead of adding a second one. Answer NONE when nothing should change. Most conversations need no change."""
REVIEW_CHANGES = 5  # the most changes one review makes
REVIEW_TEXT = 24_000  # characters of conversation a review reads, the newest kept
_REVIEW_LINE = re.compile(r"^[\s*\-\d.)]*(ADD|UPDATE)\s+(user|memory)\b\s*#?(\d+)?\s*[:\-]\s*(.+)$", re.IGNORECASE)


# Programs that only read. In auto mode a command made of these runs without a question.
_READ_ONLY = {"ls", "pwd", "cat", "head", "tail", "wc", "grep", "rg", "find", "which", "echo", "date", "whoami",
              "uname", "file", "stat", "du", "df", "sort", "uniq", "cut", "diff", "basename", "dirname"}
# On Windows only commands built into cmd.exe: a POSIX name can be another program there, and cmd.exe
# runs a program file of that name from the working folder before it looks in PATH.
_READ_ONLY_CMD = {"echo", "dir", "type", "ver"}
_READ_ONLY_GIT = {"status", "diff", "log", "show", "blame", "describe", "rev-parse", "ls-files", "shortlog"}
# gwscli calendar actions that only read (developers.google.com/workspace/guides/workspace-cli).
_READ_ONLY_GWSCLI = {"list_calendars", "list_events", "get_event", "search_events", "suggest_time"}
# gws (github.com/googleworkspace/cli): the API methods that only read, and the options Jarvis knows are harmless
# with them. Any other option asks, which covers --output, --upload, --sanitize and --api-version.
_GWS_READ_METHODS = {"list", "get"}
_GWS_FLAGS = {"--page-all", "--dry-run"}
_GWS_VALUE_FLAGS = {"--params", "--json", "--format", "--page-limit", "--page-delay"}
_GWS_AGENDA_FLAGS = {"--today", "--tomorrow", "--week", "--dry-run"}
_GWS_AGENDA_VALUE_FLAGS = {"--days", "--calendar", "--timezone", "--format"}
# Words after `gws` that are not Google APIs. Some of their commands write and take no notice of --dry-run.
_GWS_NOT_APIS = {"auth", "schema", "generate-skills", "workflow", "wf"}
_GWS_DRY_RUN_HELPERS = (["calendar", "+insert"], ["gmail", "+send"])  # other helpers may ignore --dry-run
_QUOTED = re.compile(r'''\\.|'[^']*'|"(?:\\.|[^"\\])*"''')  # an escaped character or a quoted piece
_EXPANDS = ("{", "*", "?", "[")  # unquoted, the shell can turn these into more words
_GWS_WORD = re.compile(r"\+?[A-Za-z][\w.:+-]*")
_UNSAFE_SHELL = (";", ">", "<", "`", "$(", "\n")
_UNSAFE_CMD = ("%", "^", "(", ")", "!")  # cmd.exe expands, escapes and groups with these
_FIND_ACTIONS = {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"}


def _short(word: str, letter: str) -> bool:
    """True when a word is a group of one-letter options that holds this letter, such as -uo for o."""
    return word.startswith("-") and not word.startswith("--") and letter in word


def _can_write(program: str, arguments: list[str]) -> bool:
    """True when these arguments make a read-only program write a file, change the system or run a program."""
    if program == "find":
        return any(word in _FIND_ACTIONS for word in arguments)
    if program == "sort":  # -o FILE and --output=FILE; /O FILE in the Windows sort
        return any(_short(word, "o") or word.startswith("--o") or word.lower() in ("/o", "/output") for word in arguments)
    if program == "uniq":  # a second file is the output file
        return sum(1 for word in arguments if not word.startswith("-")) > 1
    if program == "date":  # a plain argument or -s sets the clock
        return any(not word.startswith(("+", "-")) or _short(word, "s") or word.startswith("--s") for word in arguments)
    if program == "rg":  # these options name a program that rg then runs
        return any(word.startswith(("--pre", "--hostname-bin")) for word in arguments)
    if program == "file":  # -C writes a compiled magic file
        return any(_short(word, "C") or word.startswith("--c") for word in arguments)
    if program == "git":
        return any(word.startswith("--output") for word in arguments)
    if program == "gwscli":  # these name a local file to write or to upload
        return any(word.startswith(("--destination", "--filePath")) for word in arguments)
    return False


def _gwscli_reads(arguments: list[str]) -> bool:
    """True for a gwscli calendar action that only reads, or for the help or schema of any calendar action."""
    if arguments[:1] != ["calendar"] or len(arguments) < 2:
        return False
    rest = arguments[1:]
    return rest[0] in _READ_ONLY_GWSCLI or rest == ["--help"] or (len(rest) == 2 and rest[1] in ("--help", "--schema"))


def _gws_options(options: list[str], flags: set[str], value_flags: set[str]) -> dict[str, str] | None:
    """The options of a gws command with their values, or None when one of them is not in these sets."""
    found: dict[str, str] = {}
    words = iter(options)
    for word in words:
        name, equals, value = word.partition("=")
        if word in flags:
            found[word] = ""
        elif name in value_flags:
            if not equals:
                value = next(words, "-")
                if value.startswith("-"):
                    return None
            if name in found:
                return None
            found[name] = value
        else:
            return None
    return found


def _gws_saves_a_file(params: str) -> bool:
    """True when --params asks for a file's content. gws then writes it to disk, even without --output."""
    try:
        data = json.loads(params)
    except ValueError:
        return True
    return not isinstance(data, dict) or "alt" in data


def _gws_reads(arguments: list[str]) -> bool:
    """True for a gws command that only reads: list, get, freebusy query, +agenda, schema, help, auth status.

    --dry-run counts for API methods and a few helpers. The check is strict, because gws drops `--api-version`
    together with the word after it, so a --help or --dry-run in the text may never reach the command.
    """
    if any("$" in word for word in arguments):
        return False  # the shell can turn a variable into more options
    count = next((i for i, word in enumerate(arguments) if word.startswith("-")), len(arguments))
    words, options = arguments[:count], arguments[count:]
    if not words:
        return options in (["--help"], ["-h"], ["--version"])
    if not all(_GWS_WORD.fullmatch(word) for word in words) or words[0] == "generate-skills":
        return False
    if options in (["--help"], ["-h"]):
        return True
    if words[0] == "schema":
        return len(words) == 2 and options in ([], ["--resolve-refs"])
    if words == ["auth", "status"]:
        return not options
    if words == ["calendar", "+agenda"]:
        return _gws_options(options, _GWS_AGENDA_FLAGS, _GWS_AGENDA_VALUE_FLAGS) is not None
    if words[0] in _GWS_NOT_APIS or words[0].startswith("+"):
        return False
    helper = any(word.startswith("+") for word in words)
    if "--dry-run" in options and words in _GWS_DRY_RUN_HELPERS:
        # A helper has options of its own. gws takes --dry-run as an option or stops with an error, as long as
        # nothing removes the word first.
        return not any(word.startswith(("--api-version", "--upload", "--output", "--sanitize", "-o")) or word == "--"
                       for word in options)
    if helper:
        return False
    found = _gws_options(options, _GWS_FLAGS, _GWS_VALUE_FLAGS)
    if found is None:
        return False
    if "--dry-run" in found:
        return len(words) >= 3
    reads = len(words) >= 3 and words[-1] in _GWS_READ_METHODS or words == ["calendar", "freebusy", "query"]
    return reads and not ("--params" in found and _gws_saves_a_file(found["--params"]))


def is_read_only_command(command: str) -> bool:
    """True when a shell command can only read: known programs, joined by pipes at most."""
    if not command.strip() or any(token in command for token in _UNSAFE_SHELL):
        return False
    if "&" in command.replace("&&", ""):
        return False  # a single & runs something in the background
    for part in re.split(r"&&|\|\||\|", command):
        try:
            words = shlex.split(part)
        except ValueError:
            return False
        if not words:
            return False
        program = words[0]
        if os.name == "nt":
            # Check the word as typed, because cmd.exe runs a quoted name as a program file.
            if part.split()[0].lower() not in _READ_ONLY_CMD or any(token in part for token in _UNSAFE_CMD):
                return False
        elif program == "git":
            if len(words) < 2 or words[1] not in _READ_ONLY_GIT:
                return False
        elif program == "gwscli":
            if not _gwscli_reads(words[1:]):
                return False
        elif program == "gws":
            if any(token in _QUOTED.sub("", part) for token in _EXPANDS) or not _gws_reads(words[1:]):
                return False
        elif program not in _READ_ONLY:
            return False
        if _can_write(program, words[1:]):
            return False
    return True


def decide(mode: str, risk: str, arguments: dict[str, Any] | None = None) -> str:
    """allow | ask for a tool call in this permission mode.

    auto: reading, edits inside the working folder and read-only commands run; the rest asks. That includes a change
    outside the folder ("outside") and one to a file that can decide what runs ("guarded"): see ``change_risk``.
    bypass: nothing asks.
    Only "exec" is judged by its command. A connector's tool can take any argument, also one named `command`.
    """
    if mode == "bypass" or risk in ("safe", "edit"):
        return "allow"
    if risk != "exec":
        return "ask"
    command = (arguments or {}).get("command")
    if isinstance(command, str) and is_read_only_command(command):
        return "allow"
    return "ask"


def grant_key(name: str, arguments: dict[str, Any], risk: str = "") -> str:
    """What "always allow" covers: the tool, for shell commands the program, for a guarded file only that file."""
    if risk == "guarded":
        return f"{name}:{', '.join(changed_paths(arguments))}"
    command = arguments.get("command")
    if isinstance(command, str) and command.strip():
        if any(token in command for token in ("&&", "||", ";", "|", ">", "<", "`", "$(", "\n", "&")):
            return f"{name}:{command.strip()}"  # a compound command is allowed as a whole, never by its first word
        return f"{name}:{command.split()[0]}"
    return name


class Agent:
    def __init__(self, services: Services):
        self.services = services
        self.turns: dict[str, Turn] = {}
        self.grants: dict[str, set[str]] = {}  # session id -> keys allowed for the rest of the session
        self.reads: dict[str, dict[str, Any]] = {}  # session id -> files read in it, for the read-before-change rule
        self.on_session_change = None  # callback(session dict), set by a UI
        self.titles = Titles(self)
        self.inbox: dict[str, list[tuple[list[Block], dict[str, Any] | None]]] = {}  # session id -> reports that wait for its turn
        self.gathering: dict[str, asyncio.TimerHandle] = {}  # session id -> the timer that hands it its reports
        self._limits_path = services.root / "usage.json"
        self.prices = Prices(services.root / "prices.json")

    def limits(self) -> dict[str, Any]:
        """The last usage limits each subscription reported, kept between runs."""
        try:
            data = json.loads(self._limits_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def record_limits(self, provider_id: str, windows: list[dict[str, Any]], plan: str | None = None) -> None:
        data = self.limits()
        data[provider_id] = {"windows": windows, "plan": plan, "at": time.time()}
        try:
            self._limits_path.write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            log.warning("could not save usage limits")

    async def usage(self, refresh: bool = False) -> dict[str, Any]:
        """Token totals from saved chats, and the usage limits the subscriptions report."""
        if refresh:
            provider = self.services.registry.get("chatgpt")
            reader = getattr(provider, "read_limits", None)
            if reader and (await provider.status()).ready:
                try:
                    found = await reader()
                    if found["windows"]:
                        self.record_limits("chatgpt", found["windows"], found["plan"])
                except ProviderError:
                    pass  # the last known numbers stay
        labels = {spec.id: spec.label for spec in self.services.registry.specs()}
        return {"limits": [{"provider": key, "label": labels.get(key, key), **value} for key, value in self.limits().items()],
                "totals": [{**row, "label": labels.get(row["provider"], row["provider"]),
                            "model_name": self.services.registry.known_name(row["provider"], row["model"])}
                           for row in self.services.store.usage_totals()]}

    async def usage_report(self, days: int, only: str | None = None) -> dict[str, Any]:
        """What each AI used over some days, with its cost: see usage_report.py."""
        await self.prices.refresh()
        registry = self.services.registry
        rows = await asyncio.to_thread(self.services.store.usage_rows)
        return usage_page(rows, self.prices, days, only, {spec.id: (spec.label, spec.kind) for spec in registry.specs()},
                      registry.known_name)

    def start_turn(self, session_id: str, content: list[Block], **overrides: Any) -> Turn:
        current = self.turns.get(session_id)
        if current and not current.done:
            raise RuntimeError("This chat already has a turn in progress.")
        turn = Turn(self, session_id, content, overrides)
        self.turns[session_id] = turn
        turn.start()
        return turn

    def active(self, session_id: str) -> Turn | None:
        turn = self.turns.get(session_id)
        return turn if turn and not turn.done else None

    # --- sessions started by a session -------------------------------------

    def run_state(self, session: dict[str, Any]) -> str | None:
        """running | waiting | done | error | stopped for a session another session started, else None.

        waiting: its turn waits for the user to approve a tool call or to answer a question.
        """
        if not session.get("state", {}).get("parent"):
            return None
        turn = self.active(session["id"])
        if turn:
            return "waiting" if turn.waiting else "running"
        return session["state"].get("run") or "done"

    def start_child(self, parent_id: str, title: str, prompt: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Start a separate session for a piece of work. It runs at the same time as the chat that started it.

        The new session works in the parent's folder and is listed under it. When the turn ends, a short
        report goes back to the parent (see ``_report``). Raises LookupError or RuntimeError with a reason.
        """
        store = self.services.store
        parent = store.session(parent_id)
        if parent is None:
            raise LookupError("No such chat.")
        if parent["state"].get("parent"):
            raise RuntimeError("A session that another session started cannot start sessions of its own.")
        children = [child for child in parent["state"].get("children") or [] if store.session(child)]
        if sum(1 for child in children if self.active(child)) >= MAX_CHILDREN:
            raise RuntimeError(f"This chat already has {MAX_CHILDREN} sessions running. Wait for one to finish.")
        child = store.create_session(cwd=parent.get("cwd") or "")
        store.update_session(child["id"], state={"parent": parent_id, "run": "running"},
                             **({"title": title} if title else {}))  # the tool's answer and the card name it at once
        store.update_session(parent_id, state={**store.session(parent_id)["state"], "children": children + [child["id"]]})
        self.start_turn(child["id"], [{"type": "text", "text": prompt}], **(overrides or {}),
                        title=title or None, report=True)
        self.changed(parent_id)
        self.changed(child["id"])
        return store.session(child["id"]) or child

    def changed(self, session_id: str) -> None:
        """Tell the UIs that a session's row changed."""
        session = self.services.store.session(session_id)
        if session and self.on_session_change:
            self.on_session_change(session)

    def deliver(self, session_id: str, content: list[Block], report: dict[str, Any] | None = None) -> None:
        """Give a chat a message from Jarvis: in its running turn, after that turn, or in a new turn.

        ``report`` describes a session's report: the turn that takes the message emits it as ``child_report``.
        """
        turn = self.active(session_id)
        if turn and turn.inject(content, "session", report):
            return
        self.inbox.setdefault(session_id, []).append((content, report))
        if not turn and session_id not in self.gathering:  # wait a moment: other sessions may finish too
            self.gathering[session_id] = asyncio.get_running_loop().call_later(REPORT_GATHER, self._hand_over, session_id)

    def _hand_over(self, session_id: str) -> None:
        """Give a chat the reports that waited for it: in its running turn, or in one new turn for all of them."""
        self.gathering.pop(session_id, None)
        waiting = self.inbox.pop(session_id, [])
        if not waiting or self.services.store.session(session_id) is None:
            return
        turn = self.active(session_id)
        if turn:
            kept = [(content, report) for content, report in waiting if not turn.inject(content, "session", report)]
            if kept:
                self.inbox.setdefault(session_id, []).extend(kept)  # the turn hands them on when it ends
            return
        self.start_turn(session_id, [block for content, _ in waiting for block in content], origin="session",
                        reports=[report for _, report in waiting if report])
        self.changed(session_id)

    def _turn_ended(self, turn: Turn, reason: str) -> None:
        """After a turn: report a session's result to its parent, and hand on messages that wait for this chat."""
        store = self.services.store
        session = store.session(turn.session_id)
        if session is None:
            return
        store.turn_finished(turn.session_id, reason)  # the chat list shows news the user has not seen yet
        parent_id = session["state"].get("parent")
        if not parent_id:
            self.changed(turn.session_id)
        else:
            run = {"end": "done", "cancelled": "stopped"}.get(reason, "error")
            store.update_session(turn.session_id, state={**session["state"], "run": run})
            self.changed(turn.session_id)
            if turn.overrides.get("report") and store.session(parent_id):
                self._report(parent_id, session, run, turn)
        if timer := self.gathering.pop(turn.session_id, None):
            timer.cancel()  # the reports go now, with this chat's leftovers
        waiting = self.inbox.pop(turn.session_id, [])
        waiting += [(content, report) for content, origin, report in turn.leftover if origin == "session"]
        if waiting and reason != "cancelled":  # the user stopped this chat; do not start it again
            joined = [block for content, _ in waiting for block in content]
            self.start_turn(turn.session_id, joined, origin="session", reports=[r for _, r in waiting if r])
            self.changed(turn.session_id)

    def _report(self, parent_id: str, session: dict[str, Any], run: str, turn: Turn) -> None:
        answer = "\n\n".join(b["text"] for b in turn.final if b.get("type") == "text" and b.get("text")).strip()
        if len(answer) > REPORT_LIMIT:
            answer = answer[:REPORT_LIMIT].rstrip() + "\n[... the rest is in the session]"
        outcome = {"done": "finished", "stopped": "was stopped by the user", "error": "ended with an error"}[run]
        text = (f"<session_report id=\"{session['id']}\" title=\"{session['title']}\">\n"
                f"The session \"{session['title']}\" {outcome}.\n\n{answer or 'It gave no answer.'}\n</session_report>")
        report = {"child_id": session["id"], "title": session["title"], "status": run, "report": answer}
        self.deliver(parent_id, [{"type": "text", "text": text}], report)

    def undo(self, session_id: str) -> dict[str, Any]:
        """Put back the files the most recent turn with a checkpoint changed, and remove that checkpoint."""
        if self.active(session_id):
            raise RuntimeError("Wait for the current turn to finish.")
        message_id = self.services.checkpoints.newest_message(session_id)
        result = self.services.checkpoints.undo(session_id)
        if message_id is not None:
            self.unmark_checkpoint(session_id, message_id)
        return result

    def rewind_point(self, session_id: str, message_id: int) -> dict[str, Any]:
        """The user message a rewind goes back to. Raises LookupError when it is not one of the user's messages."""
        target = next((m for m in self.services.store.messages(session_id) if m["id"] == message_id), None)
        if target is None or target["role"] != "user" or target["meta"].get("origin"):
            raise LookupError("That is not one of your messages in this chat.")
        return target

    def rewind_has_files(self, session_id: str, message_id: int) -> bool:
        """True when the turns a rewind to this message removes changed files that undo can put back."""
        target = self.rewind_point(session_id, message_id)
        return bool(self.services.checkpoints.since(session_id, target["created_at"]))

    def rewind(self, session_id: str, message_id: int, restore_files: bool = True) -> dict[str, Any]:
        """Go back to just before one of the user's messages: it and every later message leave the conversation.

        The messages stay in the database, marked ``rewound``. With ``restore_files`` the checkpoints of the
        removed turns are undone, newest first; without it they are dropped and the files stay as they are.
        """
        if self.active(session_id):
            raise RuntimeError("Wait for the current turn to finish.")
        store = self.services.store
        session = store.session(session_id)
        if session is None:
            raise LookupError("No such chat.")
        target = self.rewind_point(session_id, message_id)
        files = None
        if restore_files:
            files = self.services.checkpoints.undo_since(session_id, target["created_at"])
        else:
            self.services.checkpoints.discard_since(session_id, target["created_at"])
        removed = store.rewind(session_id, message_id)
        state = {key: value for key, value in session["state"].items()
                 if not key.startswith("provider:") and key != "context"}  # remote sessions hold the removed turns
        compact = state.get("compact")
        if compact and compact.get("upto", 0) >= message_id:
            del state["compact"]  # the summary covers messages that are gone; the kept ones are sent in full
        store.update_session(session_id, state=state)
        text = "\n".join(b["text"] for b in target["content"] if b.get("type") == "text" and b.get("text"))
        message = (f"Jarvis took {removed} message{'s' if removed != 1 else ''} out of this chat "
                   "and put your message back to edit.")
        if files is not None:
            changed = len(files["restored"]) + len(files["deleted"])
            message += (f" The files those turns changed are back as they were ({changed} file{'s' if changed != 1 else ''})."
                        if changed else " No file needed putting back.")
        return {"text": text, "content": target["content"], "removed": removed, "files": files, "message": message}

    def unmark_checkpoint(self, session_id: str, message_id: int) -> None:
        """Remove ``checkpoint`` from an assistant message whose checkpoint is gone."""
        store = self.services.store
        message = next((m for m in store.messages(session_id) if m["id"] == message_id), None)
        if message and message["meta"].get("checkpoint"):
            store.update_message(message_id, message["content"],
                                 {k: v for k, v in message["meta"].items() if k != "checkpoint"})

    def side_chat(self, session_id: str) -> dict[str, Any] | None:
        """The side chat of a chat: a copy for a side question. A chat has at most one, so asking again opens it again.

        A side chat is marked with ``side_of`` and is left out of the chat list. From a side chat, this returns
        the same side chat. ``fork_after`` is the last copied message: the model gets the whole copy, the UIs show
        only the side chat's own messages after it.
        """
        store = self.services.store
        source = store.session(session_id)
        if source is None:
            return None
        if source["state"].get("side_of"):
            return source
        existing = source["state"].get("side")
        if existing and (side := store.session(existing)):
            return side
        copy = store.fork_session(session_id)
        if copy is None:
            return None
        store.update_session(copy["id"], state={**copy["state"], "side_of": session_id,
                                                "fork_after": store.last_message_id(copy["id"])})
        store.update_session(session_id, state={**source["state"], "side": copy["id"]})
        return store.session(copy["id"])

    def forget(self, session_id: str) -> None:
        """Drop what the agent keeps for a chat that is deleted."""
        self.grants.pop(session_id, None)
        self.reads.pop(session_id, None)
        self.turns.pop(session_id, None)
        self.services.checkpoints.drop(session_id)

    def history(self, session_id: str, prune: bool = False) -> list[dict[str, Any]]:
        """Messages to send to a model: the stored ones, with compacted history as a summary.

        With ``prune``, long tool output from older turns is cut to its first lines. Old output
        is rarely read again and it is what fills a small context window first.
        """
        session = self.services.store.session(session_id) or {}
        messages = self.services.store.messages(session_id)
        compact = session.get("state", {}).get("compact")
        if compact:
            messages = [m for m in messages if m["id"] > compact["upto"]]
            summary = {"role": "user", "content": [{"type": "text", "text":
                       f"<summary_of_earlier_conversation>\n{compact['summary']}\n</summary_of_earlier_conversation>"}]}
            out = [summary] + [{"role": m["role"], "content": _without_signed(m["content"])} for m in messages]
        else:
            out = [{"role": m["role"], "content": m["content"]} for m in messages]
        if prune:
            recent = [index for index, m in enumerate(out) if m["role"] == "user"][-KEEP_TOOL_OUTPUT_TURNS:]
            cutoff = recent[0] if len(recent) == KEEP_TOOL_OUTPUT_TURNS else 0
            out = [{**m, "content": _pruned(m["content"])} if index < cutoff and m["role"] == "assistant" else m
                   for index, m in enumerate(out)]
        return out

    async def compact(self, session_id: str) -> str:
        """Replace older messages with a summary. Returns a line for the user."""
        store = self.services.store
        session = store.session(session_id)
        if session is None:
            return "No such chat."
        messages = store.messages(session_id)
        already = session["state"].get("compact", {}).get("upto", 0)
        user_ids = [m["id"] for m in messages if m["role"] == "user" and m["id"] > already]
        if len(user_ids) <= KEEP_TURNS:
            return "The conversation is too short to compact."
        cut = user_ids[-KEEP_TURNS]
        old = [m for m in messages if already < m["id"] < cut]
        saved = await self.review_memory(session_id, force=True)  # the last full look at these messages
        session = store.session(session_id) or session
        earlier = session["state"].get("compact", {}).get("summary", "")
        body = (f"Summary so far:\n{earlier}\n\n" if earlier else "") + transcript(old, limit=200_000)
        provider_id, model = await self._summary_route(session)
        provider = self.services.registry.get(provider_id)
        summary = await complete(provider, model, f"{_SUMMARISE}\n\n<conversation>\n{body}\n</conversation>")
        if not summary:
            return "The model returned no summary. Nothing changed."
        session = store.session(session_id) or session  # it can change while the model writes the summary
        state = dict(session["state"])
        state["compact"] = {"upto": cut - 1, "summary": summary}
        for key in [k for k in state if k.startswith("provider:")]:
            del state[key]  # remote sessions hold the old history; start them again from the summary
        state.pop("context", None)
        state.pop("memory_prompt", None)  # the prefix changes anyway, so the next turn reads memory again
        store.update_session(session_id, state=state)
        note = f" Memory: {len(saved)} change{'s' if len(saved) != 1 else ''} saved." if saved else ""
        return f"Compacted {len(old)} messages into a summary.{note}"

    async def review_memory(self, session_id: str, force: bool = False) -> list[dict[str, Any]]:
        """Read the chat since the last review and save what is worth keeping. Returns the changes made.

        It runs every ``memory.review_every`` user messages, and with ``force`` before a compaction.
        A failed model call changes nothing, and the next review reads the same messages again.
        """
        settings = self.services.settings.memory
        if not settings["auto"] or (not force and not settings["review_every"]):
            return []
        if decide(self.services.settings.chat["permission_mode"], "edit") != "allow":
            return []
        store = self.services.store
        session = store.session(session_id)
        if session is None:
            return []
        since = session["state"].get("memory_reviewed", 0)
        messages = [m for m in store.messages(session_id) if m["id"] > since]
        typed = [m for m in messages if m["role"] == "user" and not m["meta"].get("origin")]
        if not typed or (not force and len(typed) < settings["review_every"]):
            return []
        memory = self.services.memory
        saved = "\n".join(f"{target} {number}: {entry}" for target in ("user", "memory")
                          for number, entry in enumerate(memory.entries(target), 1)) or "(nothing saved yet)"
        prompt = (f"{_REVIEW}\n\n<saved_entries>\n{saved}\n</saved_entries>\n\n"
                  f"<conversation>\n{transcript(messages, limit=REVIEW_TEXT)}\n</conversation>")
        provider_id, model = await self._summary_route(session)
        answer = await complete(self.services.registry.get(provider_id), model, prompt)
        current = store.session(session_id) or session
        store.update_session(session_id, state={**current["state"], "memory_reviewed": messages[-1]["id"]})
        return apply_review(memory, answer, session_id)

    async def _summary_route(self, session: dict[str, Any]) -> tuple[str, str]:
        """The model for summaries and titles: the `fast` route when set, else the chat model."""
        fast = self.services.registry.split_route(self.services.settings.chat["fast"])
        if fast and fast[1]:
            return fast[0], fast[1]
        return await self.services.registry.resolve(session.get("provider"), session.get("model"))


def _pruned(content: list[Block]) -> list[Block]:
    out = []
    for item in content:
        text = item.get("output") if item.get("type") == "tool_result" else None
        if isinstance(text, str) and len(text) > PRUNE_OVER:
            item = {**item, "output": f"{text[:PRUNE_KEEP]}\n[... {len(text) - PRUNE_KEEP} characters of old tool output "
                                      "left out to save context. Run the tool again if you need them.]"}
        out.append(item)
    return out


def _without_signed(content: list[Block]) -> list[Block]:
    """Drop provider-signed forms after a compaction: signed thinking is only valid in an unedited history."""
    cleaned = []
    for item in content:
        if item.get("type") in ("thinking", "opaque"):
            continue
        cleaned.append({k: v for k, v in item.items() if k not in ("raw", "src")})
    return cleaned


def apply_review(memory: Any, answer: str, session_id: str | None) -> list[dict[str, Any]]:
    """Make the changes a memory review asked for. A review only adds and corrects; it never removes.

    Lines that do not parse, and changes the memory refuses (a duplicate, too long, a full file), are skipped.
    """
    from .memory import MemoryError_
    origin = {"source": "review", "session_id": session_id}
    numbered = {target: memory.entries(target) for target in ("user", "memory")}
    made: list[dict[str, Any]] = []
    listener = made.append
    memory.listeners.append(listener)
    try:
        for line in answer.splitlines():
            match = _REVIEW_LINE.match(line.strip())
            if not match or len(made) >= REVIEW_CHANGES:
                continue
            action, target, number, text = match.group(1).upper(), match.group(2).lower(), match.group(3), match.group(4)
            try:
                if action == "ADD":
                    memory.add(target, text, origin)
                elif number and 0 < int(number) <= len(numbered[target]):
                    memory.update(target, numbered[target][int(number) - 1], text, origin)
            except MemoryError_:
                continue
    finally:
        memory.listeners.remove(listener)
    return made


class Turn:
    def __init__(self, agent: Agent, session_id: str, content: list[Block], overrides: dict[str, Any]):
        self.agent = agent
        self.services = agent.services
        self.session_id = session_id
        self.content = content
        self.overrides = overrides
        self.buffer: list[dict[str, Any]] = []
        self.done = False
        self._subscribers: list[asyncio.Queue] = []
        self._approvals: dict[str, asyncio.Future] = {}
        self._asked: set[str] = set()  # the ids of the calls the user was asked about
        self._runs: dict[str, dict[int, dict[str, Any]]] = {}  # a provider's sub-agent runs, by tool call
        self._task: asyncio.Task | None = None
        self._blocks: list[Block] = []
        self._text = ""
        self._thinking = ""
        # cost_usd and billing follow llm/pricing.py: a number only when every step had a known cost.
        self._usage: dict[str, Any] = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0,
                                       "cost_usd": None, "billing": None}
        self._cost = 0.0
        self._meter: Meter | None = None
        self._metered: str | None = None  # the provider the meter bills
        self._context: dict[str, Any] = {}
        self._dirty = False
        self._streamed: list[int] = []  # blocks of this step that were built from the stream
        # (content, origin, report): origin "user", "goal" or "session"; report: a session's report, else None
        self._steering: list[tuple[list[Block], str, dict[str, Any] | None]] = []
        self._questions: dict[str, asyncio.Future] = {}
        self._runs_tools = True
        self._hooks = Hooks(self.services.settings.section("hooks"))
        self._checkpoint = self.services.checkpoints.start(session_id)
        self._saved_id: int | None = None  # the last assistant message saved during the turn
        self._memory_changes: list[dict[str, Any]] = []  # memory changes this chat made during the turn
        self._reviewing = False  # True while this turn runs a memory review; a review's changes belong to it
        self._parent: str | None = None  # the chat that started this session, when one did
        self.final: list[Block] = []  # the blocks of the turn's last answer, kept after the turn is saved
        self.leftover: list[tuple[list[Block], str, dict[str, Any] | None]] = []  # steering the turn ended before it took
        self.activity = ""  # what a started session does now, for the card in its parent: "Reading app.py"
        self.started_at = 0.0
        self.provider_id, self.model, self.mode, self.effort = "", "", "auto", None
        self._reported = ""  # the name of the model the provider says is answering

    # --- public --------------------------------------------------------

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    def cancel(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()

    def approve(self, tool_id: str, decision: str) -> bool:
        """decision: once | always | deny"""
        future = self._approvals.get(tool_id)
        if future is None or future.done():
            return False
        future.set_result(decision)
        return True

    def steer(self, content: list[Block]) -> bool:
        """Add a user message to the running turn. The model reads it before its next step.

        False when the turn cannot take it (it has ended, or the provider runs its own loop);
        the caller then queues the message for after the turn.
        """
        return self.inject(content, "user")

    def inject(self, content: list[Block], origin: str, report: dict[str, Any] | None = None) -> bool:
        """Add a message to the running turn, for the model's next step. origin: user, or session for a report."""
        if self.done or self._runs_tools:
            return False
        self._steering.append((content, origin, report))
        if report:
            self._emit("child_report", **report)
        return True

    @property
    def waiting(self) -> bool:
        """True while the turn waits for the user: an approval or a question."""
        return any(not future.done() for future in [*self._approvals.values(), *self._questions.values()])

    def answer(self, question_id: str, answer: str) -> bool:
        future = self._questions.get(question_id)
        if future is None or future.done():
            return False
        future.set_result(answer)
        return True

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        """Every event of this turn, from the start. A late subscriber gets the backlog first."""
        queue: asyncio.Queue = asyncio.Queue()
        for item in self.buffer:
            queue.put_nowait(item)
        if self.done:
            queue.put_nowait(None)
        else:
            self._subscribers.append(queue)
        try:
            while (item := await queue.get()) is not None:
                yield item
        finally:
            if queue in self._subscribers:
                self._subscribers.remove(queue)

    async def wait(self) -> None:
        if self._task:
            await asyncio.gather(self._task, return_exceptions=True)

    # --- events --------------------------------------------------------

    def _emit(self, kind: str, **data: Any) -> None:
        item = {"type": kind, "session_id": self.session_id, **data}
        self.buffer.append(item)
        for queue in self._subscribers:
            queue.put_nowait(item)

    def _finish(self) -> None:
        self.done = True
        for queue in self._subscribers:
            queue.put_nowait(None)

    # --- the turn ------------------------------------------------------

    async def _run(self) -> None:
        store = self.services.store
        reason, error = "end", None
        assistant_id: int | None = None
        self.services.memory.listeners.append(self._on_memory)
        try:
            session = store.session(self.session_id)
            if session is None:
                raise ProviderError("not_found", "This chat no longer exists.")
            chat = self.services.settings.chat
            provider_id, model = await self.services.registry.resolve(
                self.overrides.get("provider") or session.get("provider"),
                self.overrides.get("model") or (session.get("model") if not self.overrides.get("provider") else None))
            self.provider_id, self.model = provider_id, model
            self._runs_tools = self.services.registry.get(provider_id).runs_tools
            self.mode = self.overrides.get("permission_mode") or chat["permission_mode"]
            self.effort = self.overrides.get("effort", chat["effort"])
            self._parent = session["state"].get("parent")
            first = not store.messages(self.session_id)
            origin = self.overrides.get("origin")  # a message Jarvis wrote, such as a session's report
            reports = [report for report in self.overrides.get("reports") or [] if report]
            meta = {"origin": origin, **({"reports": [_report_meta(r) for r in reports]} if reports else {})} if origin else None
            user_id = store.add_message(self.session_id, "user", self.content, meta)
            store.update_session(self.session_id, provider=provider_id, model=model)
            self.started_at = time.time()
            self._emit("turn.start", provider=provider_id, model=model, message_id=user_id, mode=self.mode,
                       model_name=self.services.registry.known_name(provider_id, model), started_at=self.started_at,
                       **({"origin": origin, "content": self.content} if origin else {}))
            for report in reports:
                self._emit("child_report", **report)
            if first:
                self._name_chat(session)
            if self._parent:
                self.agent.changed(self.session_id)  # a started session shows "running" again in the chat list

            await self._maybe_compact(session)
            await self._loop()
            await self._pursue_goal()
        except asyncio.CancelledError:
            reason = "cancelled"
        except ProviderError as exc:
            reason, error = "error", exc.to_dict()
        except Exception as exc:  # a bug must end the turn with a message, never hang the UI
            log.exception("turn failed")
            reason, error = "error", {"kind": "unknown", "message": f"Jarvis hit an internal error: {exc}", "hint": ""}
        finally:
            self._flush_partial()
            self._settle_runs()
            self._close_open_calls("Stopped by the user." if reason == "cancelled" else "The turn ended before this ran.")
            for future in [*self._approvals.values(), *self._questions.values()]:
                if not future.done():
                    future.cancel()
            if self._usage["billing"] is None:  # an API step that reported no usage, or no step at all
                self._bill("unknown", None)
            try:
                if self._blocks:
                    meta = {"provider": self.provider_id, "model": self.model, "model_name": self._model_name(),
                            "usage": self._usage, "stop": reason}
                    if error:
                        meta["error"] = error
                    if self._memory_changes:
                        meta["memory"] = list(self._memory_changes)
                    assistant_id = store.add_message(self.session_id, "assistant", self._blocks, meta)
                self._mark_checkpoint(assistant_id)
                current = store.session(self.session_id)
                if current:
                    # The chat's totals so far, so a reopened chat shows its running cost.
                    extra = {"context": self._context} if self._context else {}
                    store.update_session(self.session_id, state={**current["state"], **extra,
                                                                 "totals": store.session_totals(self.session_id)})
            except Exception:
                log.exception("could not save the turn")
            try:
                await self._on_stop(reason)
            except asyncio.CancelledError:
                pass  # a second stop while the hook runs must still end the turn
            except Exception:
                log.exception("on_stop hook failed")
            self.final = list(self._blocks)
            self.leftover = list(self._steering)
            self._emit("turn.end", reason=reason, error=error, message_id=assistant_id, usage=self._usage,
                       context=self._context, checkpoint=self._checkpoint.path is not None)
            # The memory review runs after the answer, so a slow local model never holds up the chat.
            # The chat can take its next message now; the review's changes still reach the open event streams.
            self.done = True
            if reason == "end":
                try:
                    await self._review_memory(assistant_id)
                except asyncio.CancelledError:
                    pass
                except Exception:
                    log.exception("memory review failed")
            self.services.memory.listeners.remove(self._on_memory)
            self._finish()
            try:
                self.agent._turn_ended(self, reason)
            except Exception:
                log.exception("could not hand on the end of the turn")

    async def _loop(self) -> None:
        services = self.services
        max_steps = int(services.settings.chat["max_steps"])
        await services.connectors.ensure_started()
        for row in services.connectors.status():
            if row["error"]:
                self._emit("notice", level="warning", text=f"Connector {row['name']} is not available: {row['error']}")
        tools = services.tools(self.session_id)
        if not services.registry.get(self.provider_id).runs_tools:
            tools.append(self._delegate_tool(list(tools)))  # a copy: a sub-agent cannot delegate again
        tools.append(self._ask_tool())
        tools.append(self._todo_tool())
        if not (services.store.session(self.session_id) or {}).get("state", {}).get("parent"):
            tools.append(self._session_tool())  # one level only: a started session cannot start more
        tool_map = {tool.name: tool for tool in tools}
        fallbacks = [route for route in services.settings.chat["fallbacks"] if isinstance(route, str)]
        prune = self.provider_id != "anthropic"  # Anthropic caches the prefix, and a changed prefix loses the cache
        history = self.agent.history(self.session_id, prune)  # includes the user message just saved
        steps = 0
        while True:
            steps += 1
            if self._take_steering():
                history = self.agent.history(self.session_id, prune)
            provider = services.registry.get(self.provider_id)
            self._runs_tools = provider.runs_tools
            self._load_meter()
            session = services.store.session(self.session_id) or {}
            cwd = session.get("cwd") or ""
            messages = await self._with_vision(provider, history)
            if self._blocks:
                messages = messages + [{"role": "assistant", "content": list(self._blocks)}]
            request = Request(
                model=self.model, messages=messages,
                system=system_prompt(services, self.overrides.get("persona") or services.settings.chat["persona"], cwd,
                                     memory=self._memory_snapshot()),
                tools=[] if provider.runs_tools else [ToolSpec(t.name, t.description, t.parameters) for t in tools],
                effort=self.effort, cwd=cwd, permission_mode=self.mode,
                state=dict(session.get("state", {}).get(f"provider:{self.provider_id}", {})),
                approve=self._approve, ask=self._ask, extra_tools=[t for t in tools if t.hosted] if provider.runs_tools else [],
            )
            try:
                stop = await self._step(provider, request)
            except ProviderError as exc:
                if self._learn_text_only(exc, history):
                    steps -= 1
                    continue
                route = services.registry.split_route(fallbacks.pop(0)) if fallbacks and exc.kind in _FALLBACK_KINDS else None
                if route is None or self._dirty:
                    raise
                self._emit("notice", level="warning", text=f"{exc.message} Switching to {route[0]}.")
                self.provider_id = route[0]
                self.model = route[1] or await services.registry.get(route[0]).default_model() or self.model
                self._reported = ""
                self._emit("turn.route", provider=self.provider_id, model=self.model,
                           model_name=services.registry.known_name(self.provider_id, self.model))
                steps -= 1
                continue

            if stop == "pause":
                continue
            pending = [] if provider.runs_tools else self._open_calls()
            if pending:
                await self._run_tools(pending, tool_map, cwd)
            elif stop == "max_tokens":
                self._emit("notice", level="warning", text="The reply hit the output limit and was cut short.")
            if not pending and not self._steering:
                return  # the model is done and the user sent nothing more
            if steps >= max_steps:
                self._emit("notice", level="warning", text=f"Stopped after {max_steps} steps. Send 'continue' to go on.")
                return

    async def _pursue_goal(self) -> None:
        """When the chat has a goal, check it after the model stops and send the model back until it is met."""
        for _round in range(GOAL_ROUNDS):
            session = self.services.store.session(self.session_id) or {}
            goal = session.get("state", {}).get("goal")
            if not goal:
                return
            record = transcript([{"role": "assistant", "content": self._blocks}], limit=12_000)
            provider_id, model = await self.agent._summary_route(session)
            verdict = await complete(self.services.registry.get(provider_id), model,
                                     f"{_GOAL_CHECK}\n\nGoal: {goal}\n\n<record>\n{record}\n</record>")
            first, _, rest = verdict.strip().partition("\n")
            reason = " ".join(rest.split()) or "no reason given"
            if first.strip().upper().startswith("MET"):
                session = self.services.store.session(self.session_id) or session  # it can change during the check
                self.services.store.update_session(self.session_id, state={**session["state"], "goal": None})
                self._emit("goal", goal=None, met=True, reason=reason)
                self._emit("notice", level="info", text=f"Goal met: {reason}")
                return
            self._emit("notice", level="info", text=f"Goal not met yet. {reason}")
            self._steering.append(([{"type": "text", "text": f"The goal is not met yet.\nGoal: {goal}\nStill missing: {reason}\n"
                                                              "Keep working until the goal is met."}], "goal", None))
            await self._loop()
        self._emit("notice", level="warning", text="Jarvis stopped before the goal was met. The goal is still set. Send a message to go on.")

    # --- memory --------------------------------------------------------

    def _on_memory(self, change: dict[str, Any]) -> None:
        """Show a memory change this chat made, as it happens, so the user can see it and undo it."""
        if change.get("session_id") != self.session_id or (change.get("source") == "review" and not self._reviewing):
            return  # another chat's change, or the review of the turn before this one
        self._memory_changes.append(change)
        self._emit("memory", change=change)

    async def _review_memory(self, assistant_id: int | None) -> None:
        """The periodic memory review, after the turn is saved. Its changes go on the turn's message."""
        before = len(self._memory_changes)
        self._reviewing = True
        try:
            await self.agent.review_memory(self.session_id)
        except ProviderError as exc:
            self._emit("notice", level="info", text=f"Jarvis could not review its memory this time: {exc.message}")
            return
        finally:
            self._reviewing = False
        made = self._memory_changes[before:]
        store = self.services.store
        message = next((m for m in store.messages(self.session_id) if m["id"] == assistant_id), None) if made else None
        if message:
            store.update_message(assistant_id, message["content"],
                                 {**message["meta"], "memory": [*message["meta"].get("memory", []), *made]})

    def _memory_snapshot(self) -> str:
        """The memory text for this chat's system prompt, taken once and kept.

        A prompt that stays the same keeps the provider's prompt cache, and a local server's processed prefix,
        valid. What the chat saves is in its own history already. A new chat, or a compaction, reads memory again.
        """
        session = self.services.store.session(self.session_id) or {}
        state = session.get("state", {})
        if "memory_prompt" not in state:
            state = {**state, "memory_prompt": self.services.memory.prompt()}
            self.services.store.update_session(self.session_id, state=state)
        return str(state["memory_prompt"])

    def _mark_checkpoint(self, assistant_id: int | None) -> None:
        """Mark the turn's last assistant message as undoable, and unmark messages whose record was dropped."""
        for message_id in self._checkpoint.dropped:
            self.agent.unmark_checkpoint(self.session_id, message_id)
        target = assistant_id or self._saved_id
        if self._checkpoint.path is None or target is None:
            return
        store = self.services.store
        message = next((m for m in store.messages(self.session_id) if m["id"] == target), None)
        if message:
            store.update_message(target, message["content"], {**message["meta"], "checkpoint": True})
        self._checkpoint.attach(target)

    def _take_steering(self) -> bool:
        """Put messages the user sent during the turn into the conversation, before the next model step."""
        if not self._steering:
            return False
        self._flush_partial()
        store = self.services.store
        if self._blocks:
            self._saved_id = store.add_message(self.session_id, "assistant", self._blocks,
                                               {"provider": self.provider_id, "model": self.model,
                                                "model_name": self._model_name(), "stop": "steered"})
            self._blocks = []
            self._streamed = []
        for content, origin, report in self._steering:
            # A message the harness wrote is marked, so the UIs do not show it as if the user typed it.
            meta = None if origin == "user" else {"origin": origin, **({"reports": [_report_meta(report)]} if report else {})}
            message_id = store.add_message(self.session_id, "user", content, meta)
            self._emit("turn.steer", content=content, message_id=message_id, origin=origin)
        self._steering.clear()
        return True

    async def _step(self, provider: Provider, request: Request) -> str:
        """One model call, with retries. Returns the stop reason."""
        attempt = 0
        while True:
            self._dirty = False
            self._streamed = []
            stop = "end"
            try:
                async for event in provider.stream(request):
                    stop = self._handle(event) or stop
                return stop
            except ProviderError as exc:
                if exc.retryable and not self._dirty and attempt < MAX_RETRIES:
                    attempt += 1
                    delay = min(exc.retry_after or 2 ** attempt, 30)
                    self._emit("notice", level="warning", text=f"{exc.message} Trying again in {delay:.0f} s.")
                    await asyncio.sleep(delay)
                    continue
                raise

    def _handle(self, event: Any) -> str | None:
        kind = event.type
        if kind == "text.delta":
            self._dirty = True
            self._flush_thinking()
            self._text += event["text"]
            self._emit("text.delta", text=event["text"])
        elif kind == "thinking.delta":
            self._dirty = True
            self._flush_text()
            self._thinking += event["text"]
            self._emit("thinking.delta", text=event["text"])
        elif kind == "block":
            self._dirty = True
            self._store_block(event["block"])
        elif kind == "tool.start":
            self._dirty = True
            self._flush_partial()
            self._emit("tool.start", id=event["id"], name=event["name"], origin=event["origin"])
        elif kind == "tool.input.delta":
            self._emit("tool.input.delta", id=event["id"], delta=event["delta"])
        elif kind == "tool.call":
            self._dirty = True
            self._flush_partial()
            data = dict(event.data)
            self._blocks.append({"type": "tool_use", **data})
            self._emit("tool.call", id=data["id"], name=data["name"], input=data["input"], origin=data["origin"])
            if self._parent:  # the card in the parent chat says what this session does now
                self.activity = activity(data["name"], data["input"])
                self.agent.changed(self.session_id)
        elif kind == "tool.output.delta":
            self._emit("tool.output.delta", id=event["id"], text=event["text"])
        elif kind == "tool.result":
            data = dict(event.data)
            self._add_result(data.pop("id"), ToolResult(clip(data.pop("output")), data.pop("is_error"), data.pop("meta"),
                                                        data.pop("images", None) or []),
                             origin=data.pop("origin"), **data)
        elif kind.startswith("run."):
            self._keep_run(event)
        elif kind == "usage":
            self._count(event.data)
        elif kind == "model":
            # The route (self.model) stays as picked. This is only the name of the model that answers.
            self._reported = model_name(event["id"], event["name"])
            self._emit("turn.model", provider=self.provider_id, model=event["id"], model_name=self._reported)
        elif kind == "notice":
            self._emit("notice", level=event["level"], text=event["text"])
        elif kind == "limits":
            self.agent.record_limits(self.provider_id, event["windows"], event["plan"])
            self._emit("limits", provider=self.provider_id, windows=event["windows"], plan=event["plan"])
        elif kind == "state":
            session = self.services.store.session(self.session_id)
            if session:
                key = f"provider:{self.provider_id}"
                state = {**session["state"], key: {**session["state"].get(key, {}), **event["state"]}}
                self.services.store.update_session(self.session_id, state=state)
        elif kind == "stop":
            return event["reason"]
        return None

    def _model_name(self) -> str:
        return self._reported or self.services.registry.known_name(self.provider_id, self.model)

    # --- blocks --------------------------------------------------------

    def _store_block(self, value: Block) -> None:
        """Store a finished block. It is the final form of text or thinking that was streamed before.

        A provider may send the finished blocks only at the end of a step, after text and
        thinking were streamed in turns. So the block replaces what was built from the stream,
        in place, and is shown again only when nothing was streamed for it.
        """
        kind = value["type"]
        if kind not in ("text", "thinking"):
            self._flush_partial()
            self._blocks.append(value)
            return
        keep = bool(value.get("text") or value.get("raw"))
        if (self._text if kind == "text" else self._thinking):
            if kind == "text":
                self._text = ""
            else:
                self._thinking = ""
            if keep:
                self._blocks.append(value)
            return
        for position, index in enumerate(self._streamed):
            if self._blocks[index]["type"] == kind:
                self._streamed.pop(position)
                if keep:
                    self._blocks[index] = value
                return
        if value.get("text"):
            self._flush_partial()
            self._emit(f"{kind}.delta", text=value["text"])  # the provider sent it whole
        if keep:
            self._blocks.append(value)

    def _flush_text(self) -> None:
        if self._text:
            self._streamed.append(len(self._blocks))
            self._blocks.append({"type": "text", "text": self._text})
            self._text = ""

    def _flush_thinking(self) -> None:
        if self._thinking:
            self._streamed.append(len(self._blocks))
            self._blocks.append({"type": "thinking", "text": self._thinking})
            self._thinking = ""

    def _flush_partial(self) -> None:
        self._flush_thinking()
        self._flush_text()

    def _open_calls(self) -> list[Block]:
        answered = {b["tool_use_id"] for b in self._blocks if b["type"] == "tool_result"}
        return [b for b in self._blocks if b["type"] == "tool_use" and b["id"] not in answered
                and b.get("origin", "client") == "client"]

    def _close_open_calls(self, message: str) -> None:
        answered = {b["tool_use_id"] for b in self._blocks if b["type"] == "tool_result"}
        for item in [b for b in self._blocks if b["type"] == "tool_use" and b["id"] not in answered]:
            self._add_result(item["id"], ToolResult(message, True), origin=item.get("origin", "client"))

    def _add_result(self, tool_id: str, result: ToolResult, origin: str = "client", **extra: Any) -> None:
        kept, note = fit_images(result.images) if result.images else ([], "")
        if note:  # the size rule for every picture, before it is stored or shown
            result.output = f"{result.output}\n{note}" if result.output else note
        pictures = {"images": kept} if kept else {}
        if tool_id in self._runs:  # the block keeps the live records, so a run that ends later is saved as ended
            result.meta = {**result.meta, "runs": list(self._runs[tool_id].values())}
        self._blocks.append({"type": "tool_result", "tool_use_id": tool_id, "output": result.output,
                             "is_error": result.is_error, "origin": origin, "meta": result.meta, **pictures, **extra})
        # A copy: a replay of this event must not hold what happens to a run later.
        self._emit("tool.result", id=tool_id, output=result.output, is_error=result.is_error,
                   meta=copy.deepcopy(result.meta), **pictures)

    def _keep_run(self, event: Any) -> None:
        """A sub-agent run that a provider reports: show it, and keep it to save with its tool call."""
        data = dict(event.data)
        records = self._runs.setdefault(data["id"], {})
        record = records.setdefault(data["run"], {"run": data["run"], "label": "", "status": "running",
                                                  "report": "", "steps": []})
        if event.type == "run.start":
            record["label"] = data["label"]
        elif event.type == "run.step":
            record["steps"].append({"id": data["step"], "name": data["name"], "summary": data["summary"],
                                    "status": "running", "output": ""})
        elif event.type == "run.step.result":
            data["output"] = clip(data["output"], RUN_OUTPUT_LIMIT)
            for step in record["steps"]:
                if step["id"] == data["step"]:
                    step.update(status="error" if data["is_error"] else "ok", output=data["output"])
        elif event.type == "run.end":
            data["report"] = clip(data["report"], RUN_OUTPUT_LIMIT * 2)
            record.update(status=data["status"], report=data["report"])
        self._dirty = True
        self._emit(event.type, **data)
        if event.type == "run.step.result" and data["step"] in self._asked:
            # The approval made a card of its own for this call. It gets the result too, or it would not end.
            self._emit("tool.result", id=data["step"], output=data["output"], is_error=data["is_error"], meta={})

    def _settle_runs(self) -> None:
        """Runs a provider left open when the turn ended did not finish."""
        for tool_id, records in self._runs.items():
            for record in records.values():
                if record["status"] != "running":
                    continue
                for step in [s for s in record["steps"] if s["status"] == "running"]:
                    self._keep_run(ev.run_step_result(tool_id, record["run"], step["id"], step["output"], True))
                self._keep_run(ev.run_end(tool_id, record["run"], "error", record["report"]))

    def _load_meter(self) -> None:
        """How this step's provider bills. A fallback route to another provider gets its own."""
        if self._metered == self.provider_id:
            return
        meter = self.services.registry.meter(self.provider_id)
        self._meter, self._metered = meter, self.provider_id
        self._bill(meter.billing, 0.0)

    def _bill(self, billing: str | None, cost: float | None) -> None:
        self._usage["billing"] = combine(self._usage["billing"], billing)
        self._cost += cost or 0.0
        self._usage["cost_usd"] = shown_cost(self._usage["billing"], self._cost)

    def _charge(self, data: dict[str, Any]) -> None:
        """Add one usage event: its tokens and, through the meter, its cost."""
        for key in ("input", "output", "cache_read", "cache_write"):
            self._usage[key] += data.get(key) or 0
        if self._meter is not None:
            cost, billing = self._meter.charge(data)
            self._bill(billing, cost)

    def _count(self, data: dict[str, Any]) -> None:
        self._charge(data)
        used = sum(data.get(key) or 0 for key in ("input", "output", "cache_read", "cache_write"))
        window = data.get("context_window") or self._context.get("window") or self._window_setting()
        self._context = {"used": used, "window": window}
        self._emit("usage", usage=self._usage, context=self._context)

    def _window_setting(self) -> int | None:
        value = self.services.settings.provider(self.provider_id).get("context_window")
        return int(value) if isinstance(value, int) else None

    # --- tools ---------------------------------------------------------

    async def _run_tools(self, calls: list[Block], tool_map: dict[str, Tool], cwd: str) -> None:
        reads = self.agent.reads.setdefault(self.session_id, {})
        context_for = lambda call: ToolContext(  # noqa: E731
            cwd=cwd, emit=lambda text, call=call: self._emit("tool.output.delta", id=call["id"], text=text), reads=reads,
            call_id=call["id"])
        batch: list[Block] = []

        async def flush_batch() -> None:
            # Read-only calls next to each other run together; the results keep their order.
            results = await asyncio.gather(*(self._execute(tool_map[c["name"]], c, context_for(c)) for c in batch))
            for call, result in zip(batch, results, strict=True):
                self._add_result(call["id"], result)
            batch.clear()

        for call in calls:
            tool = tool_map.get(call["name"])
            problem = call.get("invalid")
            if tool is None:
                problem = f"There is no tool called {call['name']}."
            elif not problem:
                problem = validate(tool, call["input"])
            if problem:
                await flush_batch()
                self._add_result(call["id"], ToolResult(problem, True))
                continue
            context = context_for(call)
            risk = tool.risk_of(call["input"], context)
            if risk == "safe":
                batch.append(call)
                continue
            await flush_batch()
            if not await self._approve(Approval(call["id"], call["name"], call["input"], risk)):
                self._add_result(call["id"], ToolResult("The user declined this tool call.", True))
                continue
            self._add_result(call["id"], await self._execute(tool, call, context))
        await flush_batch()

    async def _execute(self, tool: Tool, call: Block, context: ToolContext) -> ToolResult:
        started = time.monotonic()
        blocked = await self._pre_tool(tool.name, call["input"], context.cwd)
        if blocked is not None:
            result = ToolResult(blocked, True)
        else:
            path = resolve(call["input"]["path"], context) if tool.name in TRACKED else None
            if path is not None:
                self._checkpoint.before(path)
            try:
                result = await tool.run(call["input"], context)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # a tool bug is a tool error for the model, not a crash
                log.exception("tool %s failed", tool.name)
                result = ToolResult(f"{tool.name} failed: {exc}", True)
            if path is not None:
                try:
                    self._checkpoint.after(path, not result.is_error)
                except OSError as exc:
                    self._emit("notice", level="warning", text=f"Jarvis could not keep this change for undo: {exc}")
            await self._post_tool(tool.name, call["input"], context.cwd, result)
            result.output = clip(result.output)
        result.meta = {**result.meta, "duration_ms": int((time.monotonic() - started) * 1000)}
        return result

    # --- hooks ---------------------------------------------------------

    def _hook_payload(self, tool: str, arguments: dict[str, Any], cwd: str) -> dict[str, Any]:
        return {"tool": tool, "input": arguments, "cwd": cwd, "session_id": self.session_id}

    def _hook_problem(self, event: str, outcome: Any) -> None:
        self._emit("notice", level="warning", text=f"The {event} hook `{outcome.command}` {outcome.problem}. Jarvis carried on.")

    async def _pre_tool(self, tool: str, arguments: dict[str, Any], cwd: str) -> str | None:
        """The error text when a pre_tool hook blocks the call, else None. A hook that fails to run blocks nothing."""
        for outcome in await self._hooks.run("pre_tool", self._hook_payload(tool, arguments, cwd), cwd, tool):
            if outcome.problem:
                self._hook_problem("pre_tool", outcome)
            elif outcome.code != 0:
                return "Blocked by a hook: " + (outcome.stderr or outcome.stdout or f"it exited with code {outcome.code}.")
        return None

    async def _post_tool(self, tool: str, arguments: dict[str, Any], cwd: str, result: ToolResult) -> None:
        """Add what post_tool hooks print to the result, so the model reads it. Their exit code changes nothing."""
        payload = {**self._hook_payload(tool, arguments, cwd), "output": result.output, "is_error": result.is_error}
        printed = []
        for outcome in await self._hooks.run("post_tool", payload, cwd, tool):
            if outcome.problem:
                self._hook_problem("post_tool", outcome)
            elif text := "\n".join(part for part in (outcome.stdout, outcome.stderr) if part):
                printed.append(text)
        if printed:
            result.output = f"{result.output}\n\n[hook]\n" + "\n".join(printed)

    async def _on_stop(self, reason: str) -> None:
        if not self._hooks.matching("on_stop"):
            return
        session = self.services.store.session(self.session_id) or {}
        cwd = session.get("cwd") or ""
        payload = {**self._hook_payload("", {}, cwd), "reason": reason}
        for outcome in await self._hooks.run("on_stop", payload, cwd):
            if outcome.problem:
                self._hook_problem("on_stop", outcome)
            elif text := outcome.stdout or outcome.stderr:
                self._emit("notice", level="info", text=text)

    async def _approve(self, call: Approval) -> bool:
        if decide(self.mode, call.risk, call.input) == "allow":
            return True
        key = grant_key(call.name, call.input, call.risk)
        grants = self.agent.grants.setdefault(self.session_id, set())
        if key in grants:
            return True
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._approvals[call.id] = future
        self._asked.add(call.id)
        self._emit("approval.request", id=call.id, name=call.name, input=call.input, risk=call.risk, always=key)
        self._waiting_changed()
        try:
            answer = await future
        except asyncio.CancelledError:  # the turn stopped, or the agent gave up on the call: no one needs the answer
            if not self.done:
                self._emit("approval.resolved", id=call.id, decision="cancelled")
            raise
        finally:
            self._approvals.pop(call.id, None)
            self._waiting_changed()
        if answer == "always":
            grants.add(key)
        self._emit("approval.resolved", id=call.id, decision=answer)
        return answer in ("once", "always")

    # --- sub-agents ----------------------------------------------------

    def _delegate_tool(self, tools: list[Tool]) -> Tool:
        async def run(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            tasks = [str(t) for t in arguments.get("tasks") or [] if str(t).strip()]
            if arguments.get("task"):
                tasks.insert(0, str(arguments["task"]))
            if not tasks:
                return ToolResult("Give `task` or `tasks`.", True)
            limit = asyncio.Semaphore(SWARM_WIDTH)
            runs = [{"run": number, "label": _label(task), "status": "running", "report": "", "steps": []}
                    for number, task in enumerate(tasks, 1)]

            async def one(record: dict[str, Any], task: str) -> ToolResult:
                async with limit:
                    self._run_event(ev.run_start(context.call_id, record["run"], record["label"]))
                    if context.emit and len(tasks) > 1:
                        context.emit(f"▸ agent {record['run']} started\n")
                    result = await self._subagent(task, tools, context, record)
                    record["status"] = "error" if result.is_error else "ok"
                    record["report"] = clip(result.output, RUN_OUTPUT_LIMIT * 2)
                    self._run_event(ev.run_end(context.call_id, record["run"], record["status"], record["report"]))
                    return result

            results = await asyncio.gather(*(one(record, task) for record, task in zip(runs, tasks, strict=True)))
            meta = {"runs": runs}
            if len(results) == 1:
                return ToolResult(results[0].output, results[0].is_error, meta)
            report = "\n\n".join(f"## Agent {number}\n{result.output}" for number, result in enumerate(results, 1))
            return ToolResult(report, all(result.is_error for result in results), meta)

        return Tool(
            "delegate",
            "Hand work to sub-agents. Each one works in its own fresh context and returns a report. Use it for "
            "research or checks that would fill this conversation with detail. A sub-agent sees nothing of this "
            "conversation: put everything it needs in its task. Give `tasks` to run several sub-agents at the same "
            "time (a swarm): split the work so that no two of them edit the same file.",
            schema({"task": {"type": "string", "description": "One task, with all the context it needs"},
                    "tasks": {"type": "array", "items": {"type": "string"},
                              "description": "Several independent tasks, run in parallel"}}),
            "safe", run)

    def _run_event(self, event: Any) -> None:
        """Show a sub-agent's progress in the transcript. A call a provider hosts has no id, so nothing shows."""
        if event["id"]:
            self._emit(event.type, **event.data)

    def _session_tool(self) -> Tool:
        async def run(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            prompt = str(arguments.get("prompt") or "").strip()
            if not prompt:
                return ToolResult("Give `prompt`: the task, with all the context it needs.", True)
            title = " ".join(str(arguments.get("title") or "").split())[:60] or _label(prompt)
            overrides: dict[str, Any] = {"provider": self.provider_id, "model": self.model, "permission_mode": self.mode}
            if self.effort:
                overrides["effort"] = self.effort
            try:
                child = self.agent.start_child(self.session_id, title, prompt, overrides)
            except (LookupError, RuntimeError) as exc:
                return ToolResult(str(exc), True)
            return ToolResult(f"Started the session \"{child['title']}\" (id {child['id']}). It runs on its own, at the same "
                              "time as this chat. Its report comes back to this chat as a message when it finishes, so "
                              "do not wait for it or check on it. Carry on, or end your answer.",
                              meta={"session_id": child["id"], "title": child["title"]})

        return Tool(
            "start_session",
            "Start a separate session for a piece of work that can run on its own while this chat goes on, for "
            "example a fix, a review or a research task. The session works in this chat's folder, is listed under "
            "this chat, and the user can open it, talk to it and stop it. It sees none of this conversation: put "
            "everything it needs in `prompt`. Its short report comes back here when it finishes. Use it only for "
            "independent work that does not edit the files another session or this chat edits. For a quick "
            "look-up whose answer you need now, use delegate instead.",
            schema({"title": {"type": "string", "description": "A short name for the session, at most 60 characters"},
                    "prompt": {"type": "string", "description": "The task, with all the context it needs"}},
                   ["title", "prompt"]),
            "safe", run, hosted=True)

    def _waiting_changed(self) -> None:
        """A chat shows "waiting" in the chat list while it needs the user."""
        self.agent.changed(self.session_id)

    def _todo_tool(self) -> Tool:
        marks = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]"}

        async def run(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            items = [{"content": " ".join(str(item.get("content", "")).split()),
                      "status": item.get("status") if item.get("status") in marks else "pending"}
                     for item in arguments["items"] if isinstance(item, dict) and str(item.get("content", "")).strip()][:30]
            session = self.services.store.session(self.session_id)
            if session:
                self.services.store.update_session(self.session_id, state={**session["state"], "todos": items})
            self._emit("todos", items=items)
            return ToolResult("\n".join(f"{marks[item['status']]} {item['content']}" for item in items) or "The list is empty.")

        return Tool(
            "todo",
            "Keep a short task list for work that has several steps. Send the whole list every time. Keep exactly "
            "one item in_progress, and mark an item done as soon as it is finished. The user watches this list.",
            schema({"items": {"type": "array", "items": {
                "type": "object", "required": ["content", "status"],
                "properties": {"content": {"type": "string"},
                               "status": {"type": "string", "enum": list(marks)}}}}}, ["items"]),
            "safe", run, hosted=True)

    async def _ask(self, question: str, options: list[str], multiple: bool) -> str:
        """Show a question in every UI and wait for the answer. "" when the user gives none."""
        question_id = f"q{time.monotonic_ns()}"
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._questions[question_id] = future
        self._emit("question.request", id=question_id, question=question, options=options[:6], multiple=multiple)
        self._waiting_changed()
        try:
            answer = await future
        except asyncio.CancelledError:
            if not self.done:
                self._emit("question.resolved", id=question_id, answer="")
            raise
        finally:
            self._questions.pop(question_id, None)
            self._waiting_changed()
        self._emit("question.resolved", id=question_id, answer=answer)
        return str(answer or "")

    def _ask_tool(self) -> Tool:
        async def run(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            options = [str(option) for option in arguments.get("options") or []][:6]
            answer = await self._ask(str(arguments["question"]), options, bool(arguments.get("multiple")))
            return ToolResult(f"The user answered: {answer}" if answer else "The user gave no answer. Use your judgement.")

        return Tool(
            "ask_user",
            "Ask the user one question and wait for the answer. Use it only when the decision is theirs and you "
            "cannot go on without it. Give 2 to 4 short options when the choices are known; the user can also type "
            "an answer of their own.",
            schema({"question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}, "description": "Short answers to pick from"},
                    "multiple": {"type": "boolean", "description": "True when more than one option can be picked"}},
                   ["question"]),
            "safe", run, hosted=True)

    async def _subagent(self, task: str, tools: list[Tool], context: ToolContext,
                        record: dict[str, Any] | None = None) -> ToolResult:
        """Run a nested agent loop. Its tool calls go through the same approvals as the main turn.

        ``record`` is the run's entry in the tool result's ``meta.runs``: its steps are added as they happen.
        """
        provider = self.services.registry.get(self.provider_id)
        tool_map = {tool.name: tool for tool in tools}
        specs = [ToolSpec(t.name, t.description, t.parameters) for t in tools]
        blocks: list[Block] = []
        report = ""
        run = record["run"] if record else 0
        try:
            for _ in range(SUBAGENT_STEPS):
                messages: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": task}]}]
                if blocks:
                    messages.append({"role": "assistant", "content": list(blocks)})
                request = Request(model=self.model, messages=messages, system=_SUBAGENT, tools=specs, effort=self.effort,
                                  cwd=context.cwd, permission_mode=self.mode)
                text, calls = "", []
                async for event in provider.stream(request):
                    if event.type == "text.delta":
                        text += event["text"]
                    elif event.type == "block":
                        blocks.append(event["block"])
                        if event["block"]["type"] == "text":
                            report, text = event["block"].get("text", ""), ""
                    elif event.type == "tool.call":
                        blocks.append({"type": "tool_use", **event.data})
                        calls.append(event.data)
                    elif event.type == "usage":
                        self._charge(event.data)  # a sub-agent's tokens cost the same as the turn's
                if text:
                    blocks.append({"type": "text", "text": text})
                    report = text
                if not calls:
                    break
                for item in calls:
                    step = {"id": item["id"], "name": item["name"], "summary": one_line(item.get("input") or {}),
                            "status": "running", "output": ""}
                    if record is not None:
                        record["steps"].append(step)
                        self._run_event(ev.run_step(context.call_id, run, step["id"], step["name"], step["summary"]))
                    result = await self._subagent_call(item, tool_map, context)
                    if record is not None:
                        step.update(status="error" if result.is_error else "ok", output=clip(result.output, RUN_OUTPUT_LIMIT))
                        self._run_event(ev.run_step_result(context.call_id, run, step["id"], step["output"], result.is_error))
                    blocks.append({"type": "tool_result", "tool_use_id": item["id"], "output": result.output,
                                   "is_error": result.is_error, "origin": "client"})
        except ProviderError as exc:
            return ToolResult(f"The sub-agent failed: {exc.message}", True)
        return ToolResult(report or "The sub-agent returned no report.")

    async def _subagent_call(self, item: dict[str, Any], tool_map: dict[str, Tool], context: ToolContext) -> ToolResult:
        tool = tool_map.get(item["name"])
        problem = item.get("invalid") or (f"There is no tool called {item['name']}." if tool is None else
                                          validate(tool, item["input"]))
        if problem or tool is None:
            return ToolResult(problem or "Unknown tool.", True)
        if context.emit:
            context.emit(f"● {item['name']} {one_line(item['input'])}\n")
        risk = tool.risk_of(item["input"], context)
        if risk != "safe" and not await self._approve(Approval(item["id"], item["name"], item["input"], risk)):
            return ToolResult("The user declined this tool call.", True)
        return await self._execute(tool, {"input": item["input"]}, ToolContext(cwd=context.cwd, reads=context.reads))

    # --- routing -------------------------------------------------------

    async def _with_vision(self, provider: Provider, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Give a text-only model a description of each image, written by the vision model."""
        settings = self.services.settings
        route = self.services.registry.split_route(settings.chat["vision"])
        text_only = self.model in (settings.provider(self.provider_id).get("text_only") or [])
        if route is None or not route[1] or not text_only or (route[0], route[1]) == (self.provider_id, self.model):
            return history
        vision = self.services.registry.get(route[0])
        out = []
        for message in history:
            if message["role"] != "user" or not any(b["type"] == "image" for b in message["content"]):
                out.append(message)
                continue
            content = []
            for item in message["content"]:
                if item["type"] != "image":
                    content.append(item)
                    continue
                if "description" not in item:
                    self._emit("notice", level="info", text=f"{self.model} cannot see images, so {route[1]} describes them.")
                    item["description"] = await complete(vision, route[1], _DESCRIBE, images=[item])
                content.append({"type": "text", "text": f"[Image, described by another model: {item['description']}]"})
            out.append({**message, "content": content})
        return out

    def _learn_text_only(self, error: ProviderError, history: list[dict[str, Any]]) -> bool:
        """A model that rejects an image is marked text-only, so the vision model takes its images from now on."""
        settings = self.services.settings
        route = self.services.registry.split_route(settings.chat["vision"])
        has_image = any(b["type"] == "image" for m in history if m["role"] == "user" for b in m["content"])
        known = list(settings.provider(self.provider_id).get("text_only") or [])
        if (error.kind != "bad_request" or self._dirty or not has_image or route is None or not route[1]
                or self.model in known or (route[0], route[1]) == (self.provider_id, self.model)):
            return False
        settings.set_provider(self.provider_id, text_only=known + [self.model])
        return True

    async def _maybe_compact(self, session: dict[str, Any]) -> None:
        provider = self.services.registry.get(self.provider_id)
        if provider.runs_tools:
            return  # Claude Code and Codex manage their own context
        context = session.get("state", {}).get("context") or {}
        used, window = context.get("used"), context.get("window")
        if not used or not window or used / window < float(self.services.settings.chat["compact_at"]):
            return
        self._emit("notice", level="info", text="The chat is nearly full. Jarvis is summarising the older messages.")
        self._reviewing = True  # compaction reviews memory first
        try:
            self._emit("notice", level="info", text=await self.agent.compact(self.session_id))
        except ProviderError as exc:
            self._emit("notice", level="warning", text=f"Could not compact: {exc.message}")
        finally:
            self._reviewing = False

    def _name_chat(self, session: dict[str, Any]) -> None:
        """On a chat's first turn: the first message, cut short, is its title until the model makes one."""
        state = (self.services.store.session(self.session_id) or session)["state"]
        if state.get("titled"):  # named already, for example when a rewind removed the first message
            return
        given = self.overrides.get("title")
        self._set_title(given or _title_from(self.content))
        if not (given or self.overrides.get("origin") or state.get("parent") or state.get("side_of")):
            self.agent.titles.start(self, self.content)

    def _set_title(self, title: str) -> None:
        self.services.store.update_session(self.session_id, title=title)
        self._emit("session.title", title=title)
        if self.agent.on_session_change:
            self.agent.on_session_change(self.services.store.session(self.session_id))


def _report_meta(report: dict[str, Any]) -> dict[str, Any]:
    """What a stored report message keeps about each report: enough to link to the session."""
    return {key: report.get(key) for key in ("child_id", "title", "status")}


_ACTIVITY = {"read_file": "Reading", "Read": "Reading", "write_file": "Writing", "Write": "Writing", "edit_file": "Editing",
             "Edit": "Editing", "list_dir": "Listing", "glob": "Finding", "Glob": "Finding", "grep": "Searching for",
             "Grep": "Searching for", "bash": "Running", "Bash": "Running", "web_search": "Searching the web for",
             "WebSearch": "Searching the web for", "web_fetch": "Reading", "WebFetch": "Reading", "delegate": "Delegating",
             "todo": "Updating the task list"}


def activity(name: str, arguments: dict[str, Any]) -> str:
    """One line that says what a tool call does, for a session's card: "Reading jarvis/tui/app.py"."""
    verb = _ACTIVITY.get(name)
    detail = one_line(arguments if isinstance(arguments, dict) else {})
    if len(detail) > 80:
        detail = detail[:79].rstrip() + "…"
    if verb is None:
        return f"Using {name}" + (f" · {detail}" if detail else "")
    return f"{verb} {detail}".strip() if verb != "Updating the task list" else verb


def _label(task: str) -> str:
    """A short name for a task: its first line, cut to 60 characters."""
    line = " ".join(task.strip().splitlines()[0].split()) if task.strip() else "Task"
    return line if len(line) <= 60 else line[:57].rstrip() + "…"


def _title_from(content: list[Block]) -> str:
    text = next((b["text"] for b in content if b["type"] == "text" and b["text"].strip()), "")
    line = " ".join(text.strip().splitlines()[0].split()) if text.strip() else ""
    if not line:
        return "Image" if any(b["type"] == "image" for b in content) else "New chat"
    return line if len(line) <= 60 else line[:57].rstrip() + "…"

