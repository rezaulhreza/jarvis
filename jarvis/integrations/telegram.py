"""Jarvis in Telegram: a bot that runs the same agent as the other interfaces.

The bot talks to the Bot API with httpx and long polling, so it needs no public
address and no Telegram library. Only the Telegram users on the allow list
(``telegram.allowed_users``) can use it, because it can run commands on this
computer. One Telegram chat is one Jarvis chat, kept in ``telegram.json`` in the
data folder so it survives a restart.
"""

from __future__ import annotations

import asyncio
import base64
import html
import itertools
import json
import logging
import mimetypes
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ..llm.types import Block
from ..runtime.agent import Agent, Turn
from ..runtime.services import Services

log = logging.getLogger("jarvis.telegram")

API = "https://api.telegram.org"
POLL_SECONDS = 30
PART_LIMIT = 3500  # characters of Markdown per message; Telegram allows 4096 after formatting
MAX_DOWNLOAD = 20 * 1024 * 1024  # the largest file the Bot API lets a bot download
IMAGE_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}

HELP = """Send a message and Jarvis answers here. You can also send photos, documents and voice messages.

/new starts a new chat.
/stop stops the current answer.
/model shows the model, and /model provider/model changes it.
/undo puts back the last file changes Jarvis made.
/project <path> works in another folder, in a new chat.
/help shows this message."""

VOICE_HELP = ("Jarvis cannot read voice messages yet. Run jarvis voice setup on your computer to install the "
              "built-in voice, or set voice.stt in the settings file to a speech server. Then start the bot again.")


class TelegramError(Exception):
    """The Bot API refused a call or could not be reached. The message is safe to show: it never holds the token."""

    def __init__(self, message: str, code: int = 0):
        super().__init__(message)
        self.code = code


# --- settings ------------------------------------------------------------------

def bot_token(settings: Any) -> str | None:
    """The bot token: TELEGRAM_BOT_TOKEN wins over telegram.token in the settings file."""
    return os.environ.get("TELEGRAM_BOT_TOKEN") or settings.section("telegram").get("token") or None


def allowed_users(section: dict[str, Any]) -> set[int]:
    """The Telegram user ids that may use the bot. A list, or one string with commas."""
    value = section.get("allowed_users") or []
    if isinstance(value, (str, int)):
        value = str(value).split(",")
    found = set()
    for item in value:
        try:
            found.add(int(str(item).strip()))
        except ValueError:
            log.warning("ignoring an allowed_users entry that is not a number")
    return found


# --- the Bot API ---------------------------------------------------------------

class BotAPI:
    def __init__(self, token: str, transport: httpx.AsyncBaseTransport | None = None,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep, base_url: str = API):
        self.token, self.base_url, self.sleep = token, base_url.rstrip("/"), sleep
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(POLL_SECONDS + 15, connect=15), transport=transport)

    async def call(self, method: str, attempts: int = 5, **params: Any) -> Any:
        """One Bot API method. Network faults, server errors and rate limits are retried with a pause."""
        url = f"{self.base_url}/bot{self.token}/{method}"
        payload = {key: value for key, value in params.items() if value is not None}
        delay, problem = 1.0, TelegramError("Telegram did not answer.")
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                response = await self._client.post(url, json=payload)
            except httpx.TransportError as exc:
                problem = TelegramError(f"Jarvis cannot reach Telegram ({type(exc).__name__}).")
                if not last:
                    await self.sleep(delay)
                    delay = min(delay * 2, 30)
                continue
            try:
                data = response.json()
            except ValueError:
                data = {"ok": False, "description": f"Telegram sent an answer that is not JSON ({response.status_code})."}
            if data.get("ok"):
                return data.get("result")
            code = int(data.get("error_code") or response.status_code)
            problem = TelegramError(str(data.get("description") or f"Telegram refused the call ({code})."), code)
            if code == 429:
                wait = float((data.get("parameters") or {}).get("retry_after") or delay)
            elif code >= 500:
                wait = delay
                delay = min(delay * 2, 30)
            else:
                raise problem
            if not last:
                await self.sleep(wait)
        raise problem

    async def download(self, file_id: str) -> bytes:
        info = await self.call("getFile", file_id=file_id)
        path = (info or {}).get("file_path")
        if not path:
            raise TelegramError("Telegram did not give the file.")
        try:
            response = await self._client.get(f"{self.base_url}/file/bot{self.token}/{path}")
        except httpx.TransportError as exc:
            raise TelegramError(f"Jarvis cannot download the file from Telegram ({type(exc).__name__}).") from exc
        if response.status_code >= 400:
            raise TelegramError(f"Telegram refused the download ({response.status_code}).", response.status_code)
        return response.content

    async def aclose(self) -> None:
        await self._client.aclose()


# --- formatting ----------------------------------------------------------------

_FENCE = re.compile(r"^\s*```\s*([\w+#.-]*)\s*$")
_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_LINK = re.compile(r"\[([^\]\n]+)\]\(((?:https?://|mailto:|tg://)[^\s)]+)\)")
_INLINE = [
    (re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*"), r"<b>\1</b>"),
    (re.compile(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)"), r"<b>\1</b>"),
    (re.compile(r"~~(?=\S)(.+?)(?<=\S)~~"), r"<s>\1</s>"),
    (re.compile(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])"), r"<i>\1</i>"),
    (re.compile(r"(?<![\w_])_(?=[^\s_])(.+?)(?<=[^\s_])_(?![\w_])"), r"<i>\1</i>"),
]


def _inline(text: str) -> str:
    """One line of Markdown as Telegram HTML. Code spans and links are set aside first, so no tag lands inside them."""
    kept: list[str] = []

    def keep(value: str) -> str:
        kept.append(value)
        return f"\x00{len(kept) - 1}\x00"

    text = _CODE_SPAN.sub(lambda m: keep(f"<code>{html.escape(m.group(1))}</code>"), text)
    text = _LINK.sub(lambda m: keep(f'<a href="{html.escape(m.group(2))}">{html.escape(m.group(1))}</a>'), text)
    text = html.escape(text)
    for pattern, replacement in _INLINE:
        text = pattern.sub(replacement, text)
    return re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m.group(1))], text)


def to_html(markdown: str) -> str:
    """Model Markdown as the HTML subset Telegram accepts. An unclosed code block runs to the end, as it streams."""
    out: list[str] = []
    lines = markdown.split("\n")
    index = 0
    while index < len(lines):
        line = lines[index]
        fence = _FENCE.match(line)
        if fence:
            body = []
            index += 1
            while index < len(lines) and not _FENCE.match(lines[index]):
                body.append(lines[index])
                index += 1
            index += 1  # the closing fence
            language = f' class="language-{html.escape(fence.group(1))}"' if fence.group(1) else ""
            out.append(f"<pre><code{language}>{html.escape(chr(10).join(body))}</code></pre>")
            continue
        if line.lstrip().startswith("|"):  # a table keeps its columns only in a fixed-width font
            rows = []
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                rows.append(lines[index])
                index += 1
            out.append(f"<pre>{html.escape(chr(10).join(rows))}</pre>")
            continue
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.*)$", line)
        if heading:
            out.append(f"<b>{_inline(heading.group(1))}</b>")
        else:
            bullet = re.match(r"^(\s*)[-*+]\s+(.*)$", line)
            out.append(f"{bullet.group(1)}• {_inline(bullet.group(2))}" if bullet else _inline(line))
        index += 1
    return "\n".join(out)


def split_markdown(text: str, limit: int = PART_LIMIT) -> list[str]:
    """Cut a long answer into parts at paragraph or line ends. A code block cut in two is closed and opened again."""
    parts: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        head, text = text[:cut], text[cut:].lstrip("\n")
        fences = re.findall(r"^\s*```\s*([\w+#.-]*)\s*$", head, re.M)
        if len(fences) % 2:
            head += "\n```"
            text = f"```{fences[-1]}\n{text}"
        parts.append(head)
    parts.append(text)
    return parts


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def tool_line(name: str, arguments: dict[str, Any]) -> str:
    """The status line for a tool call."""
    lower = name.lower()
    command = arguments.get("command")
    path = arguments.get("path") or arguments.get("file_path")
    if isinstance(command, str) and command.strip():
        return f"Running {_clip(command, 80)}"
    if lower in ("read_file", "read") and path:
        return f"Reading {Path(str(path)).name}"
    if lower in ("write_file", "edit_file", "write", "edit") and path:
        return f"Editing {Path(str(path)).name}"
    if lower in ("grep", "glob") and arguments.get("pattern"):
        return f"Searching the files for {_clip(arguments['pattern'], 60)}"
    if lower == "web_search" and arguments.get("query"):
        return f"Searching the web for {_clip(arguments['query'], 60)}"
    if lower == "web_fetch" and arguments.get("url"):
        return f"Reading {_clip(arguments['url'], 80)}"
    return f"Using {name}"


def approval_text(event: dict[str, Any]) -> tuple[str, str]:
    """What an approval message says, as HTML and as plain text."""
    name, arguments = event["name"], event.get("input") or {}
    command = arguments.get("command")
    if isinstance(command, str):
        head, body = "Jarvis wants to run this command.", command
    else:
        head = f"Jarvis wants to use the {name} tool."
        body = json.dumps(arguments, ensure_ascii=False, indent=1)
    body = body if len(body) <= 3000 else body[:3000] + "\n…"
    always = str(event.get("always") or name)
    if event.get("risk") == "guarded":
        scope = f"This file can control what runs on the computer. Always allow lets {name} change only this file again in this chat."
    elif ":" in always:
        program = always.split(":", 1)[1]
        scope = ("Always allow lets this exact command run again without asking in this chat." if " " in program
                 else f"Always allow lets every {program} command run without asking in this chat.")
    else:
        scope = f"Always allow lets {name} run without asking in this chat."
    return (f"{html.escape(head)}\n<pre>{html.escape(body)}</pre>\n{html.escape(scope)}",
            f"{head}\n\n{body}\n\n{scope}")


# --- the bot -------------------------------------------------------------------

@dataclass
class Chat:
    id: int
    private: bool
    inbox: asyncio.Queue = field(default_factory=asyncio.Queue)
    worker: asyncio.Task | None = None
    runner: asyncio.Task | None = None
    turn: Turn | None = None
    owner: int | None = None  # the person whose message started the running turn; only they may press its buttons
    question: str | None = None  # the open ask_user question, which a typed reply answers
    pending: list[list[Block]] = field(default_factory=list)  # messages that wait for the running turn to end
    buttons: dict[str, tuple[str, str, list[str]]] = field(default_factory=dict)  # token -> (kind, id, options)
    cards: dict[str, tuple[int, str, str]] = field(default_factory=dict)  # request id -> (message id, html, plain)
    working: int = 0  # messages taken but not yet handled

    @property
    def busy(self) -> bool:
        return self.runner is not None and not self.runner.done()


class Reply:
    """The bot's answer while it streams: the text so far, cut into as many messages as it needs, and a status line."""

    def __init__(self, bot: TelegramBot, chat_id: int, every: float):
        self.bot, self.chat_id, self.every = bot, chat_id, every
        self.text, self.status = "", ""
        self.ids: list[int] = []
        self.shown: list[str] = []
        self.last, self.dirty, self.wrote = 0.0, False, False
        self.lock = asyncio.Lock()

    async def soon(self) -> None:
        """Show the change now, or within the edit interval when the last edit was too recent."""
        if time.monotonic() - self.last >= self.every:
            await self.flush()
        else:
            self.dirty = True

    async def keep_fresh(self) -> None:
        while True:
            await asyncio.sleep(max(self.every, 0.05))
            if self.dirty:
                await self.flush()

    async def flush(self, final: bool = False) -> None:
        async with self.lock:
            await self._render(final)

    async def close(self) -> None:
        """Show the finished text without the status line, and start the next message fresh."""
        async with self.lock:
            if self.text.strip():
                await self._render(final=True)
            else:
                for message_id in self.ids:
                    await self.bot.delete(self.chat_id, message_id)
            self.text, self.status, self.ids, self.shown, self.dirty = "", "", [], [], False

    async def _render(self, final: bool) -> None:
        parts = [(to_html(part), part) for part in split_markdown(self.text)] if self.text.strip() else []
        status = "" if final else self.status
        if status:
            line = (f"<i>{html.escape(status)}</i>", status)
            if parts:
                parts[-1] = (f"{parts[-1][0]}\n\n{line[0]}", f"{parts[-1][1]}\n\n{line[1]}")
            else:
                parts = [line]
        for index, (rich, plain) in enumerate(parts):
            if index < len(self.shown) and self.shown[index] == rich:
                continue
            if index < len(self.ids):
                await self.bot.edit(self.chat_id, self.ids[index], rich, plain)
                self.shown[index] = rich
            else:
                self.ids.append(await self.bot.send(self.chat_id, rich, plain))
                self.shown.append(rich)
        if self.text.strip():
            self.wrote = True
        self.last, self.dirty = time.monotonic(), False


class TelegramBot:
    def __init__(self, services: Services, api: BotAPI, agent: Agent | None = None,
                 allowed: set[int] | None = None, edit_every: float | None = None):
        self.services, self.api = services, api
        self.agent = agent or Agent(services)
        section = services.settings.section("telegram")
        self.allowed = allowed if allowed is not None else allowed_users(section)
        self.folder = str(Path(section.get("cwd") or Path.home()).expanduser())
        self.chats: dict[int, Chat] = {}
        self.edit_every = edit_every  # None: once a second in a private chat, every three seconds in a group
        self._refused: set[int] = set()
        self._tasks: set[asyncio.Task] = set()
        self._tokens = itertools.count(1)
        self._state_path = services.root / "telegram.json"
        self._sessions: dict[str, str] = self._load()

    # --- running ---------------------------------------------------------

    async def run(self, on_ready: Callable[[dict[str, Any]], None] | None = None) -> None:
        """Poll for updates until cancelled. A refused token or a second reader of the same bot ends it."""
        logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx logs request URLs, and these hold the token
        try:
            me = await self.api.call("getMe")
        except TelegramError as exc:
            if exc.code in (401, 404):
                raise TelegramError("Telegram refused the bot token. Check it, or run: jarvis telegram setup", exc.code) from exc
            raise
        await self.api.call("deleteWebhook")
        if on_ready:
            on_ready(me)
        offset: int | None = None
        try:
            while True:
                try:
                    updates = await self.api.call("getUpdates", attempts=1, offset=offset, timeout=POLL_SECONDS,
                                                  allowed_updates=["message", "callback_query"])
                except TelegramError as exc:
                    if exc.code == 401:
                        raise TelegramError("Telegram refused the bot token. Check it, or run: jarvis telegram setup", 401) from exc
                    if exc.code == 409:
                        raise TelegramError("Another program is reading this bot's messages. Stop it, "
                                            "then start the bot again.", 409) from exc
                    log.warning("polling failed: %s", exc)
                    await self.api.sleep(5)
                    continue
                for update in updates or []:
                    offset = int(update["update_id"]) + 1
                    self.handle(update)
        finally:
            await self.close()

    def handle(self, update: dict[str, Any]) -> None:
        """Take one update. Slow work goes to the chat's own worker, so one chat never holds up another."""
        if "callback_query" in update:
            self._spawn(self._on_button(update["callback_query"]))
            return
        message = update.get("message")
        if not isinstance(message, dict) or "chat" not in message:
            return
        user = (message.get("from") or {}).get("id")
        if user not in self.allowed:
            if user is not None and user not in self._refused:
                self._refused.add(user)
                self._spawn(self.say(message["chat"]["id"], f"This bot is private. Your Telegram user id is {user}. "
                                                            "The owner can add it to the allow list."))
            return
        chat = self._chat(message["chat"])
        chat.working += 1
        chat.inbox.put_nowait(message)
        if chat.worker is None or chat.worker.done():
            chat.worker = asyncio.create_task(self._work(chat))

    async def idle(self) -> None:
        """Wait until every message is handled and every answer is finished. For tests."""
        while True:
            busy = [task for task in self._tasks if not task.done()]
            busy += [chat.runner for chat in self.chats.values() if chat.busy]
            if not busy and not any(chat.working for chat in self.chats.values()):
                return
            await asyncio.sleep(0.01)

    async def close(self) -> None:
        for chat in self.chats.values():
            chat.pending.clear()
            if chat.turn:
                chat.turn.cancel()
        runners = [chat.runner for chat in self.chats.values() if chat.runner and not chat.runner.done()]
        if runners:
            await asyncio.wait(runners, timeout=5)  # the answers so far are saved and marked as stopped
        for task in [*self._tasks, *(chat.worker for chat in self.chats.values() if chat.worker),
                     *(chat.runner for chat in self.chats.values() if chat.runner)]:
            task.cancel()
        await self.api.aclose()

    def _spawn(self, coroutine: Awaitable[Any]) -> None:
        task = asyncio.ensure_future(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception():
            log.error("a Telegram task failed", exc_info=task.exception())

    # --- chats and sessions ----------------------------------------------

    def _chat(self, data: dict[str, Any]) -> Chat:
        chat_id = int(data["id"])
        if chat_id not in self.chats:
            self.chats[chat_id] = Chat(chat_id, data.get("type", "private") == "private")
        return self.chats[chat_id]

    def _load(self) -> dict[str, str]:
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        chats = data.get("chats") if isinstance(data, dict) else None
        return {str(key): str(value) for key, value in chats.items()} if isinstance(chats, dict) else {}

    def _save(self) -> None:
        tmp = self._state_path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps({"chats": self._sessions}), encoding="utf-8")
            os.chmod(tmp, 0o600)
            tmp.replace(self._state_path)
        except OSError:
            log.warning("could not save the Telegram chats")

    def session_id(self, chat: Chat) -> str:
        """The Jarvis chat for this Telegram chat, made on first use."""
        found = self._sessions.get(str(chat.id))
        if found and self.services.store.session(found):
            return found
        return self._new_session(chat, self.folder)

    def _new_session(self, chat: Chat, folder: str) -> str:
        session = self.services.store.create_session(cwd=folder)
        self._sessions[str(chat.id)] = session["id"]
        self._save()
        return session["id"]

    def _folder(self, chat: Chat) -> str:
        session = self.services.store.session(self.session_id(chat)) or {}
        return session.get("cwd") or self.folder

    # --- sending -----------------------------------------------------------

    async def send(self, chat_id: int, rich: str, plain: str, markup: dict[str, Any] | None = None) -> int:
        """Send HTML. When Telegram rejects the formatting, send the same text plain."""
        params: dict[str, Any] = {"chat_id": chat_id, "text": rich, "parse_mode": "HTML",
                                  "link_preview_options": {"is_disabled": True}, "reply_markup": markup}
        try:
            result = await self.api.call("sendMessage", **params)
        except TelegramError as exc:
            if exc.code != 400:
                raise
            result = await self.api.call("sendMessage", **{**params, "text": plain, "parse_mode": None})
        return int(result["message_id"])

    async def edit(self, chat_id: int, message_id: int, rich: str, plain: str, markup: dict[str, Any] | None = None) -> None:
        params: dict[str, Any] = {"chat_id": chat_id, "message_id": message_id, "text": rich, "parse_mode": "HTML",
                                  "link_preview_options": {"is_disabled": True}, "reply_markup": markup}
        try:
            await self.api.call("editMessageText", **params)
        except TelegramError as exc:
            if "not modified" in str(exc):
                return
            if exc.code != 400:
                raise
            try:
                await self.api.call("editMessageText", **{**params, "text": plain, "parse_mode": None})
            except TelegramError as again:
                if "not modified" not in str(again):
                    raise

    async def delete(self, chat_id: int, message_id: int) -> None:
        try:
            await self.api.call("deleteMessage", attempts=2, chat_id=chat_id, message_id=message_id)
        except TelegramError:
            pass  # an old status line that stays is harmless

    async def say(self, chat_id: int, text: str) -> None:
        """A plain message, with no formatting that could fail."""
        await self.api.call("sendMessage", chat_id=chat_id, text=text, link_preview_options={"is_disabled": True})

    # --- messages ------------------------------------------------------------

    async def _work(self, chat: Chat) -> None:
        while True:
            message = await chat.inbox.get()
            try:
                await self._on_message(chat, message)
            except Exception as exc:  # one bad message must not stop the chat
                log.exception("a Telegram message failed")
                try:
                    await self.say(chat.id, f"Jarvis could not handle that message. {exc}")
                except Exception:
                    log.exception("could not report the failure")
            finally:
                chat.working -= 1

    async def _on_message(self, chat: Chat, message: dict[str, Any]) -> None:
        text = message.get("text") or ""
        if text.startswith("/"):
            await self._command(chat, message, text)
            return
        if chat.busy and chat.question and chat.turn and text.strip() and chat.turn.answer(chat.question, text.strip()):
            return
        content = await self._content(chat, message)
        if not content:
            return
        if chat.busy and chat.turn:
            if chat.turn.steer(content):
                await self.say(chat.id, "Jarvis reads this before its next step.")
            else:
                chat.pending.append(content)
                await self.say(chat.id, "Jarvis answers this when it finishes the current answer.")
            return
        chat.owner = (message.get("from") or {}).get("id")
        chat.runner = asyncio.create_task(self._converse(chat, content))

    async def _content(self, chat: Chat, message: dict[str, Any]) -> list[Block] | None:
        """The message as blocks for the model. Replies and returns None when Jarvis cannot use it."""
        blocks: list[Block] = []
        if message.get("photo"):
            photo = message["photo"][-1]  # Telegram lists the sizes smallest first
            data = await self._download(chat, photo)
            if data is None:
                return None
            blocks.append({"type": "image", "media_type": "image/jpeg", "data": base64.b64encode(data).decode()})
        document = message.get("document")
        if isinstance(document, dict):
            name = document.get("file_name") or "document"
            kind = document.get("mime_type") or mimetypes.guess_type(name)[0] or ""
            data = await self._download(chat, document)
            if data is None:
                return None
            if kind in IMAGE_TYPES:
                blocks.append({"type": "image", "media_type": kind, "data": base64.b64encode(data).decode()})
            else:
                from ..knowledge import KnowledgeError, extract_bytes
                from ..knowledge.extract import UnsupportedDocument
                try:
                    extracted = await asyncio.to_thread(extract_bytes, data, name)
                except UnsupportedDocument as exc:
                    await self.say(chat.id, f"Jarvis cannot read {name}. Send an image, a PDF, a DOCX file or a text file."
                                   if exc.by_type else str(exc))
                    return None
                except KnowledgeError as exc:
                    await self.say(chat.id, str(exc))
                    return None
                blocks.append({"type": "document", "name": name, "text": extracted.text})
        voice = message.get("voice") or message.get("audio")
        if isinstance(voice, dict):
            heard = await self._transcribe(chat, voice)
            if heard is None:
                return None
            blocks.append({"type": "text", "text": heard})
        words = message.get("text") or message.get("caption") or ""
        if words.strip():
            blocks.append({"type": "text", "text": words})
        if not blocks:
            await self.say(chat.id, "Jarvis reads text, photos, documents and voice messages. It cannot use this message.")
            return None
        return blocks

    async def _download(self, chat: Chat, item: dict[str, Any]) -> bytes | None:
        if int(item.get("file_size") or 0) > MAX_DOWNLOAD:
            await self.say(chat.id, "That file is too large. Telegram lets a bot download files up to 20 MB.")
            return None
        return await self.api.download(item["file_id"])

    async def _transcribe(self, chat: Chat, voice: dict[str, Any]) -> str | None:
        from ..runtime import media
        if not media.capabilities(self.services.registry)["stt"]:
            await self.say(chat.id, VOICE_HELP)
            return None
        data = await self._download(chat, voice)
        if data is None:
            return None
        mime = voice.get("mime_type") or "audio/ogg"
        name = voice.get("file_name") or f"voice{mimetypes.guess_extension(mime) or '.ogg'}"
        try:
            heard = await media.transcribe(self.services.registry, data, name, mime)
        except media.MediaError as exc:
            await self.say(chat.id, str(exc))
            return None
        if not heard:
            await self.say(chat.id, "Jarvis could not hear any words in that voice message.")
            return None
        await self.say(chat.id, f'Jarvis heard: "{heard}"')
        return heard

    # --- commands ------------------------------------------------------------

    async def _command(self, chat: Chat, message: dict[str, Any], text: str) -> None:
        head, _, argument = text.partition(" ")
        name, argument = head.split("@", 1)[0].lower(), argument.strip()
        if name in ("/start", "/help"):
            await self.say(chat.id, HELP)
        elif name == "/stop":
            if chat.busy and chat.turn:
                chat.pending.clear()
                chat.turn.cancel()
            else:
                await self.say(chat.id, "Nothing is running.")
        elif chat.busy and name in ("/new", "/undo", "/project"):
            await self.say(chat.id, "Jarvis is still answering. Send /stop first, or wait for the answer.")
        elif name == "/new":
            folder = self._folder(chat)
            self._new_session(chat, folder)
            await self.say(chat.id, f"Started a new chat in {folder}.")
        elif name == "/undo":
            try:
                result = self.agent.undo(self.session_id(chat))
            except RuntimeError as exc:
                await self.say(chat.id, str(exc))
                return
            await self.say(chat.id, result["message"])
        elif name == "/project":
            await self._project(chat, argument)
        elif name == "/model":
            await self._model(chat, argument)
        else:
            await self.say(chat.id, f"There is no {name} command. Send /help to see the commands.")

    async def _project(self, chat: Chat, argument: str) -> None:
        from ..runtime.projects import ProjectError
        if not argument:
            lines = [f"Jarvis works in {self._folder(chat)}. Send /project <path> to work in another folder."]
            rows = [row for row in self.services.projects.list() if row["exists"]][:8]
            if rows:
                lines += ["", "Recent projects:"] + [f"{row['name']}  {row['path']}" for row in rows]
            await self.say(chat.id, "\n".join(lines))
            return
        try:
            project = self.services.projects.open(argument)
        except ProjectError:
            await self.say(chat.id, f"There is no folder at {argument}.")
            return
        self._new_session(chat, project["path"])
        await self.say(chat.id, f"Jarvis now works in {project['path']}, in a new chat.")

    async def _model(self, chat: Chat, argument: str) -> None:
        registry, session_id = self.services.registry, self.session_id(chat)
        if argument:
            route = registry.split_route(argument)
            if route is None:
                await self.say(chat.id, f"There is no provider in {argument}. Write it as provider/model, "
                                        "for example ollama/qwen3. Send /model to see the providers that are ready.")
                return
            self.services.store.update_session(session_id, provider=route[0], model=route[1])
            await self.say(chat.id, f"This chat now uses {argument}." + (" The change starts with the next answer."
                                                                       if chat.busy else ""))
            return
        session = self.services.store.session(session_id) or {}
        try:
            provider, model = await registry.resolve(session.get("provider"), session.get("model"))
            name = await registry.model_name(provider, model)
            current = f"This chat uses {name} ({provider}/{model})."
        except Exception as exc:  # no provider is ready: say so instead of failing
            current = str(exc)
        ready = [row["id"] for row in await registry.overview() if row["ready"]]
        lines = [current, "Change it with /model provider/model, for example /model ollama/qwen3."]
        if ready:
            lines.append(f"Ready now: {', '.join(ready)}.")
        await self.say(chat.id, "\n".join(lines))

    # --- turns ---------------------------------------------------------------

    async def _converse(self, chat: Chat, content: list[Block]) -> None:
        """Run a turn, then one more for each batch of messages that waited for it."""
        try:
            while content:
                turn = self.agent.start_turn(self.session_id(chat), content)
                chat.turn = turn
                try:
                    await self._render(chat, turn)
                except Exception as exc:  # a turn nobody can see must not wait for an approval
                    log.exception("could not show a turn")
                    turn.cancel()
                    await turn.wait()
                    await self.say(chat.id, f"Jarvis stopped this answer because Telegram refused a message. {exc}")
                content = [block for batch in chat.pending for block in batch]
                chat.pending.clear()
        except Exception as exc:
            log.exception("a Telegram turn failed")
            await self.say(chat.id, f"Jarvis could not start the answer. {exc}")
        finally:
            chat.turn, chat.question = None, None

    def _token(self, chat: Chat, kind: str, item_id: str, options: list[str] | None = None) -> str:
        token = f"{kind}{next(self._tokens)}"
        chat.buttons[token] = (kind, item_id, options or [])
        return token

    async def _render(self, chat: Chat, turn: Turn) -> None:
        every = self.edit_every if self.edit_every is not None else (1.0 if chat.private else 3.0)
        reply = Reply(self, chat.id, every)
        reply.status = "Working on it."
        await reply.flush()
        keeper = asyncio.create_task(reply.keep_fresh())
        end: dict[str, Any] = {}
        try:
            async for event in turn.events():
                kind = event["type"]
                if kind == "text.delta":
                    reply.text += event["text"]
                    await reply.soon()
                elif kind == "tool.call":
                    reply.status = tool_line(event["name"], event.get("input") or {})
                    await reply.soon()
                elif kind == "notice":
                    reply.status = event["text"]
                    await reply.soon()
                elif kind == "memory":
                    from ..runtime.memory import describe
                    reply.status = describe(event["change"])
                    await reply.soon()
                elif kind == "approval.request":
                    await reply.close()
                    token = self._token(chat, "a", event["id"])
                    rich, plain = approval_text(event)
                    markup = {"inline_keyboard": [
                        [{"text": "Allow once", "callback_data": f"{token}:once"},
                         {"text": "Always allow", "callback_data": f"{token}:always"}],
                        [{"text": "Deny", "callback_data": f"{token}:deny"}]]}
                    chat.cards[event["id"]] = (await self.send(chat.id, rich, plain, markup), rich, plain)
                elif kind == "question.request":
                    await reply.close()
                    options = list(event.get("options") or [])
                    token = self._token(chat, "q", event["id"], options)
                    hint = "Pick an answer or type your own." if options else "Type your answer."
                    if event.get("multiple"):
                        hint += " To give several, type them with commas between them."
                    rich = f"{html.escape(event['question'])}\n\n<i>{html.escape(hint)}</i>"
                    plain = f"{event['question']}\n\n{hint}"
                    markup = {"inline_keyboard": [[{"text": _clip(option, 60), "callback_data": f"{token}:{index}"}]
                                                  for index, option in enumerate(options)]} if options else None
                    chat.cards[event["id"]] = (await self.send(chat.id, rich, plain, markup), rich, plain)
                    chat.question = event["id"]
                elif kind in ("approval.resolved", "question.resolved"):
                    if kind == "question.resolved":
                        chat.question = None
                        note = f'Answered "{event["answer"]}".' if event.get("answer") else "Closed without an answer."
                    else:
                        decisions = {"once": "Allowed once.", "always": "Allowed for the rest of this chat.", "cancelled": "No longer needed."}
                        note = decisions.get(str(event.get("decision")), "Denied.")
                    await self._close_card(chat, event["id"], note)
                    reply.status = "Working on it."
                    await reply.soon()
                elif kind == "turn.end":
                    end = event
                    break  # a memory review may still run; the answer is complete
        finally:
            keeper.cancel()
        await reply.close()
        for request_id in list(chat.cards):
            await self._close_card(chat, request_id, "This request ended with the answer.")
        chat.buttons.clear()
        if end.get("reason") == "error":
            error = end.get("error") or {}
            await self.say(chat.id, "\n".join(part for part in (error.get("message"), error.get("hint")) if part)
                           or "The answer failed.")
        elif end.get("reason") == "cancelled":
            await self.say(chat.id, "Stopped.")
        elif not reply.wrote:
            await self.say(chat.id, "Jarvis finished without a written answer.")

    async def _close_card(self, chat: Chat, request_id: str, note: str) -> None:
        card = chat.cards.pop(request_id, None)
        if card:
            message_id, rich, plain = card
            await self.edit(chat.id, message_id, f"{rich}\n\n<i>{html.escape(note)}</i>", f"{plain}\n\n{note}")

    async def _on_button(self, query: dict[str, Any]) -> None:
        user = (query.get("from") or {}).get("id")
        chat = self.chats.get(int(((query.get("message") or {}).get("chat") or {}).get("id") or 0))
        token, _, choice = str(query.get("data") or "").partition(":")
        entry = chat.buttons.get(token) if chat else None
        reply = ""
        if user not in self.allowed or chat is None or (entry and user != chat.owner):
            reply = "Only the person who started this answer can choose."
        elif entry is None or chat.turn is None or chat.turn.done:
            reply = "This request has ended."
        else:
            kind, item_id, options = entry
            if kind == "a":
                accepted = choice in ("once", "always", "deny") and chat.turn.approve(item_id, choice)
            else:
                accepted = choice.isdigit() and int(choice) < len(options) and chat.turn.answer(item_id, options[int(choice)])
            if accepted:
                chat.buttons.pop(token, None)
            else:
                reply = "This request has ended."
        await self.api.call("answerCallbackQuery", callback_query_id=query.get("id"), text=reply or None,
                            show_alert=bool(reply))


# --- set-up helpers ------------------------------------------------------------

async def check_token(token: str, transport: httpx.AsyncBaseTransport | None = None) -> dict[str, Any]:
    """The bot's own account, which proves the token works."""
    api = BotAPI(token, transport)
    try:
        return await api.call("getMe", attempts=2)
    finally:
        await api.aclose()


async def wait_for_sender(token: str, seconds: float = 120,
                          transport: httpx.AsyncBaseTransport | None = None) -> dict[str, Any] | None:
    """The sender of the next message to the bot, or None when none arrives in time."""
    api = BotAPI(token, transport)
    try:
        old = await api.call("getUpdates", offset=-1, timeout=0) or []
        offset = int(old[-1]["update_id"]) + 1 if old else None
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0:
            updates = await api.call("getUpdates", offset=offset, timeout=int(min(20, max(left, 1))),
                                     allowed_updates=["message"]) or []
            for update in updates:
                offset = int(update["update_id"]) + 1
                sender = (update.get("message") or {}).get("from")
                if sender and sender.get("id") is not None:
                    await api.call("getUpdates", offset=offset, timeout=0)  # mark it read, so the bot does not answer it later
                    return sender
        return None
    finally:
        await api.aclose()


async def serve(services: Services, token: str, on_ready: Callable[[dict[str, Any]], None] | None = None) -> None:
    """Run the bot in the foreground until cancelled."""
    bot = TelegramBot(services, BotAPI(token))
    try:
        await bot.run(on_ready)
    finally:
        await services.aclose()


__all__ = ["BotAPI", "TelegramBot", "TelegramError", "allowed_users", "bot_token", "check_token", "serve",
           "split_markdown", "to_html", "wait_for_sender"]
