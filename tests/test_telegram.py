"""The Telegram bot against a fake Bot API. No test reaches Telegram or a model."""

import asyncio
import base64
import json

import httpx
import pytest

from jarvis.integrations.telegram import (
    BotAPI,
    TelegramBot,
    TelegramError,
    allowed_users,
    split_markdown,
    to_html,
)
from jarvis.llm import types as ev

from .conftest import call, say

OWNER, OTHER = 1001, 1002


class FakeTelegram:
    """Answers Bot API calls the way Telegram does, and records each one."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.files: dict[str, tuple[str, bytes]] = {}
        self.queued: dict[str, list[tuple[int, dict]]] = {}  # method -> answers to give before the normal one
        self.updates: list[dict] = []
        self.reject_html = False
        self.drops = 0  # network faults to raise before answering
        self.message_id = 500
        self.sleeps: list[float] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.drops:
            self.drops -= 1
            raise httpx.ConnectError("no network", request=request)
        if request.url.path.startswith("/file/"):
            path = request.url.path.split("/", 3)[3]
            return httpx.Response(200, content=next(data for name, data in self.files.values() if name == path))
        method = request.url.path.rsplit("/", 1)[1]
        payload = json.loads(request.content or b"{}")
        self.calls.append((method, payload))
        if self.queued.get(method):
            status, body = self.queued[method].pop(0)
            return httpx.Response(status, json=body)
        if self.reject_html and payload.get("parse_mode") == "HTML":
            return httpx.Response(400, json={"ok": False, "error_code": 400,
                                             "description": "Bad Request: can't parse entities: unexpected end tag"})
        if method == "sendMessage":
            self.message_id += 1
            return ok({"message_id": self.message_id})
        if method == "getFile":
            return ok({"file_path": self.files[payload["file_id"]][0]})
        if method == "getMe":
            return ok({"id": 1, "is_bot": True, "username": "test_bot"})
        if method == "getUpdates":
            batch, self.updates = self.updates, []
            return ok(batch)
        return ok(True)

    def sent(self, method: str = "sendMessage") -> list[dict]:
        return [payload for name, payload in self.calls if name == method]

    def texts(self) -> list[str]:
        return [payload["text"] for payload in self.sent()]


def ok(result):
    return httpx.Response(200, json={"ok": True, "result": result})


def message(text: str = "", user: int = OWNER, **extra):
    body = {"message_id": 1, "from": {"id": user, "first_name": "Test"}, "chat": {"id": user, "type": "private"}, **extra}
    if text:
        body["text"] = text
    return {"update_id": 1, "message": body}


def button(data: str, user: int = OWNER, chat: int = OWNER):
    return {"update_id": 2, "callback_query": {"id": "cb", "from": {"id": user}, "data": data,
                                               "message": {"message_id": 9, "chat": {"id": chat}}}}


async def until(condition, seconds: float = 5):
    for _ in range(int(seconds / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the condition never became true")


@pytest.fixture
def telegram(harness, services, tmp_path):
    """Returns make(steps) -> (bot, fake, provider). New chats work in the harness's empty folder."""
    services.settings.set_section("telegram", {"cwd": str(tmp_path / "work")})

    def make(steps, runs_tools=False, allowed=(OWNER,), fake=None, agent=None):
        built, provider, _ = harness(steps, runs_tools)
        fake = fake or FakeTelegram()
        sleeps = []

        async def sleep(seconds):
            sleeps.append(seconds)

        api = BotAPI("TEST-TOKEN", httpx.MockTransport(fake.handler), sleep=sleep)
        bot = TelegramBot(services, api, agent=agent or built, allowed=set(allowed), edit_every=0)
        fake.sleeps = sleeps
        return bot, fake, provider

    return make


def user_blocks(services, session_id):
    return [m["content"] for m in services.store.messages(session_id) if m["role"] == "user"]


def test_allow_list_reads_numbers_and_strings():
    assert allowed_users({"allowed_users": [1, "2", " 3 "]}) == {1, 2, 3}
    assert allowed_users({"allowed_users": "4, 5"}) == {4, 5}
    assert allowed_users({"allowed_users": ["someone"]}) == set()
    assert allowed_users({}) == set()


async def test_stranger_gets_one_reply_with_their_id_and_nothing_runs(telegram):
    bot, fake, provider = telegram([])
    bot.handle(message("run rm -rf /", user=OTHER))
    bot.handle(message("again", user=OTHER))
    await bot.idle()
    assert len(fake.texts()) == 1
    assert "private" in fake.texts()[0] and str(OTHER) in fake.texts()[0]
    assert provider.requests == [] and bot.chats == {}


async def test_answer_streams_as_edits_and_ends_without_the_status_line(telegram):
    step = [ev.text_delta("Hello "), ev.text_delta("**there**"), ev.block({"type": "text", "text": "Hello **there**"}),
            ev.usage(10, 5), ev.stop("end")]
    bot, fake, _ = telegram([step])
    bot.handle(message("hi"))
    await bot.idle()
    first = fake.sent()[0]
    assert first["parse_mode"] == "HTML" and "Working on it." in first["text"]
    edits = fake.sent("editMessageText")
    assert len(edits) >= 2 and all(edit["message_id"] == fake.message_id for edit in edits)
    assert edits[-1]["text"] == "Hello <b>there</b>"
    assert len(fake.sent()) == 1  # the whole answer is one message


async def test_long_answer_is_sent_as_several_messages(telegram):
    text = "\n\n".join(f"Paragraph {n} " + "word " * 150 for n in range(12))
    bot, fake, _ = telegram([say(text)])
    bot.handle(message("write a lot"))
    await bot.idle()
    assert len(fake.sent()) >= 3
    assert all(len(payload["text"]) <= 4096 for payload in fake.sent() + fake.sent("editMessageText"))


async def test_approval_by_button_and_a_refused_press_from_someone_else(telegram, tmp_path):
    steps = [call("t1", "bash", {"command": "touch made.txt"}), say("Done.")]
    bot, fake, _ = telegram(steps, allowed=(OWNER, OTHER))
    bot.handle(message("make a file"))
    await until(lambda: any(p.get("reply_markup") for p in fake.sent()))
    card = next(p for p in fake.sent() if p.get("reply_markup"))
    assert "touch made.txt" in card["text"]
    labels = [b["text"] for row in card["reply_markup"]["inline_keyboard"] for b in row]
    assert labels == ["Allow once", "Always allow", "Deny"]
    data = card["reply_markup"]["inline_keyboard"][0][0]["callback_data"]

    bot.handle(button(data, user=OTHER))
    await until(lambda: fake.sent("answerCallbackQuery"))
    refused = fake.sent("answerCallbackQuery")[0]
    assert refused["show_alert"] is True and "Only the person" in refused["text"]
    assert not (tmp_path / "work" / "made.txt").exists()

    bot.handle(button(data))
    await bot.idle()
    assert (tmp_path / "work" / "made.txt").exists()
    assert any("Allowed once." in p["text"] for p in fake.sent("editMessageText"))
    assert any("Done." in p["text"] for p in fake.sent("editMessageText"))


async def test_question_by_button(telegram):
    steps = [call("q1", "ask_user", {"question": "Which colour?", "options": ["Red", "Blue"]}), say("Blue it is.")]
    bot, fake, provider = telegram(steps)
    bot.handle(message("pick one"))
    await until(lambda: any(p.get("reply_markup") for p in fake.sent()))
    card = next(p for p in fake.sent() if p.get("reply_markup"))
    assert "Which colour?" in card["text"]
    second = card["reply_markup"]["inline_keyboard"][1][0]
    assert second["text"] == "Blue"
    bot.handle(button(second["callback_data"]))
    await bot.idle()
    assert "The user answered: Blue" in json.dumps(provider.requests[-1].messages)


async def test_a_typed_reply_answers_the_open_question(telegram):
    steps = [call("q1", "ask_user", {"question": "Name?"}), say("Thanks.")]
    bot, fake, provider = telegram(steps)
    bot.handle(message("ask me"))
    await until(lambda: any("Name?" in p["text"] for p in fake.sent()))
    bot.handle(message("Ada"))
    await bot.idle()
    assert "The user answered: Ada" in json.dumps(provider.requests[-1].messages)


async def test_photo_and_document_reach_the_model(telegram, services):
    bot, fake, _ = telegram([say("A cat."), say("It says hello.")])
    fake.files["p1"] = ("photos/p1.jpg", b"jpeg-bytes")
    fake.files["d1"] = ("documents/d1.txt", b"hello from the file")
    bot.handle(message(photo=[{"file_id": "p0", "file_size": 10}, {"file_id": "p1", "file_size": 10}],
                       caption="What is this?"))
    await bot.idle()
    bot.handle(message(document={"file_id": "d1", "file_name": "notes.txt", "mime_type": "text/plain", "file_size": 19}))
    await bot.idle()
    photo, document = user_blocks(services, bot.session_id(bot.chats[OWNER]))
    assert {"type": "image", "media_type": "image/jpeg", "data": base64.b64encode(b"jpeg-bytes").decode()} in photo
    assert {"type": "text", "text": "What is this?"} in photo
    assert document[0]["type"] == "document" and document[0]["name"] == "notes.txt"
    assert "hello from the file" in document[0]["text"]


async def test_voice_without_a_speech_model_says_how_to_set_one(telegram):
    bot, fake, provider = telegram([])
    bot.handle(message(voice={"file_id": "v1", "mime_type": "audio/ogg", "file_size": 100}))
    await bot.idle()
    assert "voice.stt" in fake.texts()[-1]
    assert provider.requests == []


async def test_rate_limit_and_network_faults_are_retried_with_a_pause(telegram):
    bot, fake, _ = telegram([])
    fake.drops = 1
    fake.queued["sendMessage"] = [(429, {"ok": False, "error_code": 429, "description": "Too Many Requests: retry after 3",
                                         "parameters": {"retry_after": 3}})]
    bot.handle(message("/help"))
    await bot.idle()
    assert fake.sleeps == [1.0, 3.0]
    assert len(fake.sent()) == 2 and "/new" in fake.sent()[-1]["text"]


async def test_markdown_that_telegram_rejects_is_sent_as_plain_text(telegram):
    bot, fake, _ = telegram([say("Some **bold** text.")])
    fake.reject_html = True
    bot.handle(message("hi"))
    await bot.idle()
    plain = [p for p in fake.sent() + fake.sent("editMessageText") if "parse_mode" not in p]
    assert plain and plain[-1]["text"] == "Some **bold** text."


async def test_restart_keeps_the_chat(telegram, services):
    bot, fake, _ = telegram([say("One."), say("Two.")])
    bot.handle(message("first"))
    await bot.idle()
    session_id = bot.session_id(bot.chats[OWNER])
    again = TelegramBot(services, BotAPI("TEST-TOKEN", httpx.MockTransport(fake.handler)), agent=bot.agent,
                        allowed={OWNER}, edit_every=0)
    again.handle(message("second"))
    await again.idle()
    assert again.session_id(again.chats[OWNER]) == session_id
    assert len(services.store.messages(session_id)) == 4


async def test_new_starts_another_chat_and_stop_cancels(telegram):
    gate = asyncio.Event()

    async def wait(request):
        await gate.wait()

    bot, fake, _ = telegram([[wait, *say("never")]])
    bot.handle(message("slow"))
    await until(lambda: bot.chats[OWNER].busy and bot.chats[OWNER].turn)
    first = bot.session_id(bot.chats[OWNER])
    bot.handle(message("/stop"))
    await bot.idle()
    assert "Stopped." in fake.texts()
    bot.handle(message("/new"))
    await bot.idle()
    assert bot.session_id(bot.chats[OWNER]) != first


async def test_a_message_during_a_turn_waits_when_the_provider_runs_its_own_loop(telegram):
    gate = asyncio.Event()

    async def wait(request):
        await gate.wait()

    bot, fake, provider = telegram([[wait, *say("First.")], say("Second.")], runs_tools=True)
    bot.handle(message("one"))
    await until(lambda: bot.chats[OWNER].turn is not None)
    bot.handle(message("two"))
    await until(lambda: any("finishes the current answer" in text for text in fake.texts()))
    gate.set()
    await bot.idle()
    assert len(provider.requests) == 2
    assert "two" in json.dumps(provider.requests[1].messages[-1])


async def test_polling_hands_updates_to_the_chats_and_stops_on_a_refused_token(telegram):
    bot, fake, _ = telegram([say("Hi.")])
    fake.queued["getUpdates"] = [(200, {"ok": True, "result": [{**message("hello"), "update_id": 7}]}),
                                 (401, {"ok": False, "error_code": 401, "description": "Unauthorized"})]
    with pytest.raises(TelegramError, match="refused the bot token"):
        await bot.run()
    assert ("deleteWebhook", {}) in fake.calls
    assert [p.get("offset") for p in fake.sent("getUpdates")] == [None, 8]
    assert OWNER in bot.chats


def test_markdown_becomes_telegram_html():
    assert to_html("**a** and `x<y` and [link](https://e.com/a_b)") == (
        '<b>a</b> and <code>x&lt;y</code> and <a href="https://e.com/a_b">link</a>')
    assert to_html("snake_case_name stays") == "snake_case_name stays"
    assert to_html("# Title\n- one") == "<b>Title</b>\n• one"
    assert to_html("```py\nif a < b:\n```") == '<pre><code class="language-py">if a &lt; b:</code></pre>'
    assert to_html("```\nstill streaming") == "<pre><code>still streaming</code></pre>"


def test_split_closes_and_reopens_a_code_block():
    text = "Intro\n\n```python\n" + "\n".join(f"line {n}" for n in range(400)) + "\n```\nEnd"
    parts = split_markdown(text, limit=1000)
    assert len(parts) > 1 and all(len(part) <= 1000 + 20 for part in parts)
    assert all(part.count("```") % 2 == 0 for part in parts)
    assert parts[1].startswith("```python\n")


# --- the jarvis telegram commands ------------------------------------------------

@pytest.fixture
def cli(tmp_path, monkeypatch):
    """Runs `jarvis telegram ...` against a data folder of its own, with no token in the environment."""
    from click.testing import CliRunner

    from jarvis.cli import main
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "cli-data"))
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    runner = CliRunner()
    return lambda *args: runner.invoke(main, ["telegram", *args])


def test_telegram_commands_are_there(cli):
    result = cli("--help")
    assert result.exit_code == 0
    for command in ("run", "setup", "status", "allow"):
        assert command in result.output


def test_status_with_no_token(cli):
    result = cli("status")
    assert result.exit_code == 0
    assert "There is no token" in result.output and "Nobody is on the allow list." in result.output


def test_run_with_no_token_says_how_to_set_one(cli):
    result = cli("run")
    assert result.exit_code != 0 and "jarvis telegram setup" in result.output


def test_allow_writes_the_id_to_the_settings_file(cli, tmp_path):
    import yaml
    assert cli("allow", "123456").exit_code == 0
    assert cli("allow", "123456").exit_code == 0  # a second time adds nothing
    saved = yaml.safe_load((tmp_path / "cli-data" / "config" / "settings.yaml").read_text())
    assert saved["telegram"]["allowed_users"] == [123456]
    assert "123456" in cli("status").output
