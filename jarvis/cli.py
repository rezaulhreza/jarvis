"""The ``jarvis`` command. Imports are inside the commands so that start-up stays fast."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import click

from . import __version__
from .integrations import google as workspace

_ROUTE_HELP = "provider or provider/model, for example ollama/qwen3 or claude/opus"


def _services():
    from .runtime.services import Services
    return Services()


def _run(coroutine):
    return asyncio.run(coroutine)


def _overrides(services, model: str | None, mode: str | None, effort: str | None) -> dict[str, Any]:
    overrides: dict[str, Any] = {"permission_mode": mode, "effort": effort}
    if model:
        route = services.registry.split_route(model)
        if route is None:
            raise click.UsageError(f"Unknown provider in '{model}'. Use {_ROUTE_HELP}. See: jarvis providers")
        overrides["provider"], overrides["model"] = route
    return {key: value for key, value in overrides.items() if value}


def _last_session(services, cwd: str) -> str | None:
    for session in services.store.sessions():
        if session.get("message_count") and session.get("cwd") == cwd:
            return session["id"]
    return None


@click.group(invoke_without_command=True, context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, "-v", "--version", prog_name="jarvis")
@click.option("-m", "--model", help=f"Model to use: {_ROUTE_HELP}")
@click.option("--mode", type=click.Choice(["auto", "bypass"]), help="Permission mode")
@click.option("--effort", type=click.Choice(["low", "medium", "high", "xhigh", "max"]), help="Reasoning effort")
@click.option("-c", "--continue", "resume_last", is_flag=True, help="Continue the last chat in this folder")
@click.option("-r", "--resume", "session_id", help="Open a chat by id")
@click.option("-p", "--print", "prompt", help="Answer one prompt and exit")
@click.option("-C", "--cwd", "folder", type=click.Path(exists=True, file_okay=False, resolve_path=True),
              help="Work in this folder instead of the current one")
@click.pass_context
def main(ctx, model, mode, effort, resume_last, session_id, prompt, folder):
    """Jarvis, an AI agent on your own computer. Run it with no command for the terminal UI."""
    if folder:
        os.chdir(folder)  # like git -C: every command and every chat then starts in that folder
    if ctx.invoked_subcommand is not None:
        return
    if prompt is not None or not sys.stdin.isatty():
        text = prompt if prompt is not None else sys.stdin.read()
        sys.exit(_run(_once(text, model, mode, effort)))
    services = _services()
    cwd = os.getcwd()
    overrides = _overrides(services, model, mode, effort)
    if resume_last:
        session_id = _last_session(services, cwd)
    from .tui.app import JarvisApp
    app = JarvisApp(services, cwd=cwd, session_id=session_id, overrides=overrides)
    from .runtime import local_voice
    local_voice.autostart(services.settings.section("voice"), _voice_notices(app))
    app.run()
    _run(services.aclose())


@main.command()
@click.argument("message", nargs=-1, required=True)
@click.option("-m", "--model", help=f"Model to use: {_ROUTE_HELP}")
@click.option("--mode", type=click.Choice(["auto", "bypass"]), help="Permission mode")
@click.option("--effort", type=click.Choice(["low", "medium", "high", "xhigh", "max"]))
def chat(message, model, mode, effort):
    """Answer one message and exit. The answer streams to stdout."""
    sys.exit(_run(_once(" ".join(message), model, mode, effort)))


def _voice_notices(app: Any):
    """Tell the terminal UI when the first-run voice download starts and ends."""
    said: set[str] = set()

    def tell(info: dict[str, Any]) -> None:
        if info["state"] == "downloading":
            key, text = "start", (f"Downloading the built-in voice ({info['download_bytes'] / 1_000_000:.0f} MB) in the "
                                  "background. To see progress, run: jarvis voice status. To stop it: jarvis voice disable")
        elif info["state"] == "failed":
            key, text = "failed", f"{info['error']} Jarvis tries again at the next start."
        elif info["installed"]:
            key, text = "done", "The built-in voice is ready."
        else:
            return
        if key not in said:
            app.call_from_thread(app.notify, text, timeout=12, markup=False)  # raises until the app runs
            said.add(key)

    return tell


def _download_voice_in_the_background() -> None:
    """On a first run of the web UI, fetch the voice while the server runs, and say how it goes."""
    from .runtime import local_voice

    said: set[str] = set()

    def tell(info: dict[str, Any]) -> None:
        if info["state"] == "downloading":
            quarter = info["download"]["done"] * 4 // max(1, info["download"]["total"])
            key, text = str(quarter), f"Downloading the built-in voice: {quarter * 25}% done."
        else:
            key = info["state"]
            text = info["error"] if key == "failed" else "The built-in voice is ready." if info["installed"] else ""
        if text and key not in said:
            said.add(key)
            click.echo(text)

    if local_voice.autostart(_services().settings.section("voice"), tell):
        click.echo("Downloading the built-in voice in the background. To stop it: jarvis voice disable")


async def _once(text: str, model: str | None, mode: str | None, effort: str | None) -> int:
    """One prompt with no UI. Tool activity goes to stderr, so stdout holds only the answer.

    When the chat starts other sessions, this waits for them and also prints the answer the chat gives
    once their reports are in.
    """
    from .runtime.agent import Agent
    if not text.strip():
        click.echo("There is no message.", err=True)
        return 2
    services = _services()
    interactive = sys.stdin.isatty() and sys.stderr.isatty()
    agent: Agent | None = None
    followers: dict[str, asyncio.Task] = {}
    try:
        overrides = _overrides(services, model, mode, effort)
        session = services.store.create_session(cwd=os.getcwd())
        agent = Agent(services)
        turn = agent.start_turn(session["id"], [{"type": "text", "text": text}], **overrides)
        code = 0
        while turn is not None:
            code = max(code, await _print_turn(turn, interactive))
            turn = await _next_turn(agent, session["id"], turn, followers, interactive)
        return code
    except KeyboardInterrupt:
        return 130
    finally:
        if agent is not None:
            for running in list(agent.turns.values()):
                running.cancel()  # sessions the chat started stop with it
            for running in list(agent.turns.values()):
                await running.wait()
        for task in followers.values():
            task.cancel()
        if agent is not None:
            await agent.titles.stop()
        await services.aclose()


async def _print_turn(turn: Any, interactive: bool) -> int:
    """Stream one turn of the chat: its answer to stdout, its tool calls and notices to stderr."""
    from .tui.app import summarise
    code, wrote = 0, False
    async for event in turn.events():
        kind = event["type"]
        if kind == "text.delta":
            sys.stdout.write(event["text"])
            sys.stdout.flush()
            wrote = True
        elif kind == "tool.call":
            click.secho(f"{'  ' if wrote else ''}● {event['name']} {summarise(event['input'])}", err=True, dim=True)
        elif kind == "approval.request":
            await _ask_approval(turn, event, interactive)
        elif kind == "child_report":
            click.secho(f"\n· Report from the session {event.get('title', '')}: {event.get('status', '')}", err=True, dim=True)
        elif kind == "notice":
            # stderr and stdout share the terminal, so start the notice on its own line.
            lead = "\n" if wrote and sys.stderr.isatty() else ""
            click.secho(f"{lead}· {event['text']}", err=True, dim=True)
        elif kind == "turn.end":
            if event["reason"] == "error":
                error = event["error"] or {}
                click.secho(f"\n✕ {error.get('message')}", err=True, fg="red")
                if error.get("hint"):
                    click.secho(f"  {error['hint']}", err=True, dim=True)
                code = 1
    if wrote:
        sys.stdout.write("\n")
    return code


async def _ask_approval(turn: Any, event: dict[str, Any], interactive: bool, who: str = "") -> None:
    """Ask in the terminal whether a tool call may run. Without a terminal to ask in, the answer is no."""
    from .tui.app import summarise
    allowed = interactive and await asyncio.to_thread(
        click.confirm, f"{who}Allow {event['name']}: {summarise(event['input'])}?", default=False, err=True)
    turn.approve(event["id"], "once" if allowed else "deny")


async def _follow_session(turn: Any, title: str, interactive: bool) -> None:
    """Show what a session the chat started does, on stderr, and ask about its tool calls."""
    from .tui.app import summarise
    async for event in turn.events():
        if event["type"] == "tool.call":
            click.secho(f"  [{title}] ● {event['name']} {summarise(event['input'])}", err=True, dim=True)
        elif event["type"] == "approval.request":
            await _ask_approval(turn, event, interactive, f"[{title}] ")


async def _next_turn(agent: Any, session_id: str, last: Any, followers: dict[str, asyncio.Task], interactive: bool,
                     every: float = 0.2) -> Any:
    """The chat's next turn, once the sessions it started have reported. None when nothing more will come.

    A turn that started and ended between two checks still counts: its events replay from the start.
    """
    store = agent.services.store
    told = False
    while True:
        if (turn := agent.turns.get(session_id)) is not None and turn is not last:
            return turn
        session = store.session(session_id) or {"state": {}}
        running = {child: agent.active(child) for child in session["state"].get("children") or []}
        running = {child: turn for child, turn in running.items() if turn}
        if not running and session_id not in agent.inbox and session_id not in agent.gathering:
            return None
        for child, turn in running.items():
            if child not in followers or followers[child].done():
                title = (store.session(child) or {}).get("title") or "session"
                followers[child] = asyncio.create_task(_follow_session(turn, title, interactive))
        if running and not told:
            click.secho(f"· Waiting for {len(running)} {'session' if len(running) == 1 else 'sessions'} to report.",
                        err=True, dim=True)
            told = True
        await asyncio.sleep(every)


# --- interfaces -----------------------------------------------------------------

@main.command()
@click.option("--host", default="127.0.0.1", show_default=True, help="Address to listen on")
@click.option("--port", default=7777, show_default=True)
@click.option("--open/--no-open", "open_browser", default=True, help="Open the browser")
def web(host, port, open_browser):
    """Start the web UI."""
    from .server.app import serve, web_dist
    if web_dist() is None:
        click.secho("The web UI is not built. Run: cd web && npm install && npm run build", fg="yellow", err=True)
    if host not in ("127.0.0.1", "localhost", "::1"):
        click.secho("Jarvis can run commands on this computer. Listen on another address only inside a "
                    "network you trust.", fg="yellow", err=True)
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
    click.echo(f"Jarvis {__version__} at {url}   (Ctrl+C stops it)")
    if open_browser:
        import threading
        import webbrowser
        threading.Timer(0.8, webbrowser.open, [url]).start()
    _download_voice_in_the_background()
    serve(host=host, port=port, cwd=os.getcwd())


@main.command()
@click.option("--port", default=0, help="Port for the local server (default: a free port)")
def app(port):
    """Open Jarvis in its own desktop window (macOS, Windows, Linux)."""
    from .desktop import launch
    try:
        launch(port=port, cwd=os.getcwd())
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc


# --- providers ------------------------------------------------------------------

@main.command()
def providers():
    """Show every provider and whether it is ready."""
    from rich.console import Console
    from rich.table import Table
    services = _services()

    async def collect():
        rows = await services.registry.overview()

        async def listed(row: dict[str, Any]) -> str:
            """How many models a ready provider offers."""
            if not row["ready"]:
                return ""
            try:
                found = await asyncio.wait_for(services.registry.models(row["id"]), 25)
            except Exception:  # the table must show even when one list fails
                return "?"
            # An agent's first entry is "its own choice", not one more model.
            return str(len([model for model in found if model.id != "default"]) or "")

        return rows, await asyncio.gather(*(listed(row) for row in rows))

    rows, counts = _run(_closing(services, collect()))
    chat_settings = services.settings.chat
    table = Table(box=None, pad_edge=False, header_style="dim")
    for column in ("", "Provider", "Id", "Kind", "Status", "Models", "Next step"):
        table.add_column(column)
    for row, count in zip(rows, counts, strict=True):
        current = " ←" if row["id"] == chat_settings["provider"] else ""
        table.add_row("[green]●[/]" if row["ready"] else "[dim]○[/]", row["label"] + current, row["id"], row["kind"],
                      row["detail"], count, "" if row["ready"] else f"[dim]{row['hint']}[/]")
    Console().print(table)
    click.secho("See the models with their names: jarvis models <id>", dim=True)


@main.command()
@click.argument("provider", required=False)
def models(provider):
    """List the models of a provider (default: every provider that is ready)."""
    services = _services()

    async def collect():
        rows = [row for row in await services.registry.overview() if row["ready"] or row["id"] == provider]
        if provider:
            rows = [row for row in rows if row["id"] == provider]
            if not rows:
                raise click.ClickException(f"There is no provider called {provider}. See: jarvis providers")
        out = []
        for row in rows:
            try:
                found = await asyncio.wait_for(services.registry.models(row["id"]), 30)
                out.append((row, found, None))
            except Exception as exc:
                out.append((row, [], getattr(exc, "message", str(exc))))
        return out

    for row, found, error in _run(_closing(services, collect())):
        click.secho(f"{row['label']}  ({row['id']})", bold=True)
        if error:
            click.secho(f"  {error}", fg="red")
        width = max((len(f"{row['id']}/{model.id}") for model in found), default=0)
        for model in found:
            route = f"{row['id']}/{model.id}"
            click.echo(f"  {route:<{width}}   {model.name}" + ("   default" if model.default else ""))


@main.command()
@click.argument("route", required=False)
@click.option("--effort", type=click.Choice(["low", "medium", "high", "xhigh", "max", "default"]), help="Default reasoning effort")
@click.option("--mode", type=click.Choice(["auto", "bypass"]), help="Default permission mode")
@click.option("--persona", help="Default persona")
def use(route, effort, mode, persona):
    """Set your defaults: jarvis use ollama/qwen3 --effort medium"""
    services = _services()
    fields: dict[str, Any] = {}
    if route:
        parsed = services.registry.split_route(route)
        if parsed is None:
            raise click.ClickException(f"Unknown provider in '{route}'. Use {_ROUTE_HELP}.")
        fields.update(provider=parsed[0], model=parsed[1])
    if effort:
        fields["effort"] = None if effort == "default" else effort
    if mode:
        fields["permission_mode"] = mode
    if persona:
        if persona not in services.personas():
            raise click.ClickException(f"There is no persona called {persona}. Personas: {', '.join(services.personas())}")
        fields["persona"] = persona
    if fields:
        services.settings.set_chat(**fields)
    chat_settings = services.settings.chat
    model = "the first provider that is ready"
    if chat_settings["provider"]:
        model = f"{chat_settings['provider']}/{chat_settings['model'] or '(its default model)'}"
        if chat_settings["model"]:
            model += f"  ({services.registry.known_name(chat_settings['provider'], chat_settings['model'])})"
    click.echo(f"Model: {model}\nEffort: {chat_settings['effort'] or 'default'}\n"
               f"Mode: {chat_settings['permission_mode']}\nPersona: {chat_settings['persona']}")


@main.command()
@click.argument("provider", type=click.Choice(["claude", "chatgpt"]))
def login(provider):
    """Sign in to a subscription with its own app: claude or chatgpt."""
    if provider == "claude":
        from .llm.claude_code import _cli_path
        executable = _cli_path()  # the user's own Claude Code, else the copy inside the SDK package
        if executable is None:
            raise click.ClickException("Claude Code was not found. Install it from claude.com/code, or run: "
                                       "pip install 'jarvis-ai-assistant[claude]'")
        command = [executable, "auth", "login"]
    else:
        from .llm.codex import find_codex
        executable = find_codex()
        if executable is None:
            raise click.ClickException("Codex was not found. Install it: npm i -g @openai/codex")
        command = [executable, "login"]
    sys.exit(subprocess.call(command))


@main.group()
def config():
    """Read and change settings."""


@config.command("path")
def config_path():
    """Print where the settings file is."""
    click.echo(_services().settings.path)


@config.command("set")
@click.argument("provider")
@click.argument("field", type=click.Choice(["api_key", "base_url", "model", "label", "context_window", "lean", "acp"]))
@click.argument("value", required=False)
def config_set(provider, field, value):
    """Set a provider field. With no value, an API key is read without echo.

    Set lean to true or false for claude and chatgpt. Set acp to the command that starts an ACP agent,
    for example "opencode acp".
    """
    import shlex

    from .llm.catalog import flag

    services = _services()
    if services.registry.spec(provider) is None and field not in ("base_url", "acp"):
        raise click.ClickException(f"{provider} is not a known provider. Add a custom server with: "
                                   f"jarvis config set {provider} base_url <url>, or an ACP agent with: "
                                   f"jarvis config set {provider} acp \"<command>\"")
    if value is None:
        value = click.prompt(f"{provider} {field}", hide_input=field == "api_key")
    if field == "context_window":
        value = int(value)
    elif field == "lean":
        value = flag(value)
    elif field == "acp":
        value = shlex.split(value, posix=os.name != "nt")
        if not value:
            raise click.ClickException("Give the command that starts the agent, for example: opencode acp")
    services.settings.set_provider(provider, **{field: value})
    click.echo(f"Saved {provider}.{field} in {services.settings.path}")


@config.command("unset")
@click.argument("provider")
@click.argument("field", required=False)
def config_unset(provider, field):
    """Remove one field of a provider, or the whole entry."""
    services = _services()
    if field:
        services.settings.set_provider(provider, **{field: None})
    else:
        services.settings.remove_provider(provider)
    click.echo("Removed.")


# --- knowledge, skills, memory, sessions ----------------------------------------

@main.group()
def knowledge():
    """Your own documents, searchable by Jarvis."""


@knowledge.command("add")
@click.argument("path", type=click.Path(exists=True))
def knowledge_add(path):
    """Add a file or a folder."""
    base = _services().knowledge()
    target = Path(path)
    results = base.add_dir(target) if target.is_dir() else [base.add_file(target)]
    for result in results:
        if result.status != "unchanged":
            click.echo(f"{result.status:<9} {result.source}" + (f"  ({result.reason})" if result.reason else ""))
    counts = {status: sum(1 for r in results if r.status == status) for status in ("added", "updated", "unchanged", "skipped")}
    click.echo(", ".join(f"{count} {status}" for status, count in counts.items() if count) or "Nothing to add.")
    if base.last_warning:
        click.secho(base.last_warning, fg="yellow")


@knowledge.command("list")
def knowledge_list():
    """List the indexed sources."""
    base = _services().knowledge()
    for source in base.list_sources():
        click.echo(f"{source.chunks:>5} chunks  {source.source}")
    stats = base.stats()
    click.secho(f"{stats['sources']} sources, {stats['chunks']} chunks, "
                f"embeddings: {stats['embedding_model'] or 'off (keyword search only)'}", dim=True)


@knowledge.command("search")
@click.argument("query", nargs=-1, required=True)
def knowledge_search(query):
    """Search the knowledge base."""
    for hit in _services().knowledge().search(" ".join(query)):
        click.secho(f"{hit.source}" + (f"  ({hit.heading})" if hit.heading else ""), bold=True)
        click.echo("  " + " ".join(hit.text.split())[:300])


@knowledge.command("remove")
@click.argument("source")
def knowledge_remove(source):
    """Remove one source from the index. The file itself is not touched."""
    click.echo("Removed." if _services().knowledge().remove(source) else "There is no such source.")


@knowledge.command("reembed")
def knowledge_reembed():
    """Compute embeddings again, after `knowledge.embeddings` changed."""
    from .knowledge import KnowledgeError
    try:
        click.echo(f"Embedded {_services().knowledge().reembed()} chunks.")
    except KnowledgeError as exc:
        raise click.ClickException(str(exc)) from exc


@main.group()
def skills():
    """Procedures Jarvis can load on demand."""


@skills.command("list")
def skills_list():
    """List the installed skills."""
    found = _services().skills.list()
    for skill in found:
        click.echo(f"{skill.name:<24} {skill.description}")
    if not found:
        click.echo("No skills yet. Jarvis writes them as it works, or add one: jarvis skills add <folder or git URL>")


@skills.command("search")
@click.argument("query", nargs=-1, required=True)
def skills_search(query):
    """Search the public skill registry (GitHub repositories tagged as agent skills)."""
    from .runtime.memory import MemoryError_, search_registry
    try:
        results = search_registry(" ".join(query))
    except MemoryError_ as exc:
        raise click.ClickException(str(exc)) from exc
    for row in results:
        click.secho(f"{row['name']}  ★ {row['stars']}", bold=True)
        click.echo(f"  {row['description']}")
        click.secho(f"  jarvis skills add {row['url']}", dim=True)
    if not results:
        click.echo("Nothing found.")


@skills.command("add")
@click.argument("source")
def skills_add(source):
    """Install a skill from a folder that holds SKILL.md, or from a git URL."""
    services = _services()
    root = services.root / "skills"
    if source.startswith(("http://", "https://", "git@")):
        name = source.rstrip("/").split("/")[-1].removesuffix(".git")
        target = root / name
        if target.exists():
            raise click.ClickException(f"{target} already exists.")
        if subprocess.call(["git", "clone", "--depth", "1", source, str(target)]) != 0:
            raise click.ClickException("git clone failed.")
    else:
        folder = Path(source).expanduser().resolve()
        if not (folder / "SKILL.md").exists():
            raise click.ClickException(f"{folder} has no SKILL.md.")
        target = root / folder.name
        if target.exists():
            raise click.ClickException(f"{target} already exists.")
        shutil.copytree(folder, target)
    found = [s.name for s in services.skills.list() if target in s.path.parents]
    click.echo(f"Installed {', '.join(found) or 'no skill (no SKILL.md found)'} in {target}")
    click.secho("A skill is a set of instructions Jarvis will follow. Read it before you rely on it.", dim=True)


@main.group(invoke_without_command=True)
@click.pass_context
def connectors(ctx):
    """Show the MCP servers set under `connectors` in settings, and their tools."""
    if ctx.invoked_subcommand is not None:
        return
    services = _services()

    async def check():
        await services.connectors.ensure_started()
        return services.connectors.status(), [tool.name for tool in services.connectors.tools()]

    status, names = _run(_closing(services, check()))
    if not status:
        click.echo(f"No connectors. Add one under `connectors:` in {services.settings.path}, for example:\n\n"
                   "connectors:\n  files:\n    command: npx\n    args: [-y, \"@modelcontextprotocol/server-filesystem\", \".\"]\n"
                   "  remote:\n    url: https://example.com/mcp")
        return
    for row in status:
        mark = click.style("●", fg="green") if row["ready"] else click.style("○", dim=True)
        click.echo(f"{mark} {row['name']:<16} {row['tools']} tools  {row['error'] or row['target']}")
    for name in names:
        click.secho(f"    {name}", dim=True)


def _pairs(values: tuple[str, ...], separator: str, what: str) -> dict[str, str]:
    out = {}
    for value in values:
        key, found, rest = value.partition(separator)
        if not found or not key.strip():
            raise click.BadParameter(f"{value!r} is not {what}.")
        out[key.strip()] = rest.strip()
    return out


@connectors.command("add")
@click.argument("name")
@click.option("--command", "command_", help="Program that starts the server (stdio)")
@click.option("--arg", "args", multiple=True, help="An argument for the program. Repeat for each one; use --arg=-y for a dash.")
@click.option("--env", multiple=True, help="KEY=VALUE for the program's environment. Repeatable.")
@click.option("--url", help="Address of a streamable HTTP server")
@click.option("--header", multiple=True, help="'Name: value' sent to the URL. Repeatable.")
def connectors_add(name, command_, args, env, url, header):
    """Add an MCP server, or replace one with the same name."""
    from .runtime.connectors import NAME, connector_entry, probe
    if not NAME.match(name):
        raise click.BadParameter("A connector name is letters, digits, hyphens and underscores.", param_hint="NAME")
    if url and (args or env):
        raise click.UsageError("--arg and --env go with --command, not --url.")
    if command_ and header:
        raise click.UsageError("--header goes with --url, not --command.")
    try:
        entry = connector_entry(command_, list(args), _pairs(env, "=", "KEY=VALUE"), url, _pairs(header, ":", "'Name: value'"))
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    services = _services()
    section = services.settings.section("connectors")
    replaced = name in section
    section[name] = entry
    services.settings.set_section("connectors", section)
    click.echo(f"{'Replaced' if replaced else 'Added'} the connector {name}.")
    result = _run(probe(name, entry))
    if result["ready"]:
        click.echo(f"It connects and has {len(result['tools'])} tools.")
    else:
        click.secho(f"It does not connect yet: {result['error']}", fg="yellow")


@connectors.command("remove")
@click.argument("name")
def connectors_remove(name):
    """Remove an MCP server from settings."""
    services = _services()
    section = services.settings.section("connectors")
    if name not in section:
        raise click.ClickException(f"There is no connector called {name}.")
    del section[name]
    services.settings.set_section("connectors", section)
    click.echo(f"Removed the connector {name}.")


@main.command("browser-use")
@click.option("--remove", is_flag=True, help="Disconnect Browser Pilot from Jarvis. Browser Pilot stays installed.")
@click.option("--port", type=int, default=None, help="Port of the Browser Pilot bridge (default 8790)")
@click.option("--name", default="browser", show_default=True, help="Name of the connector")
def browser_use(remove, port, name):
    """Let Jarvis see and use web pages in Chrome through Browser Pilot, and install Browser Pilot if needed."""
    from .runtime import connectors as mcp
    services = _services()
    section = services.settings.section("connectors")
    if remove:
        if section.pop(name, None) is None:
            raise click.ClickException(f"There is no connector called {name}.")
        services.settings.set_section("connectors", section)
        click.echo(f"Removed the connector {name}. Browser Pilot itself is still installed.")
        return

    port = port or int(os.environ.get("BROWSER_PILOT_PORT") or mcp.BROWSER_PILOT_PORT)
    url = mcp.browser_pilot_url(port)
    entry = mcp.connector_entry(url=url)
    token = os.environ.get("BROWSER_PILOT_TOKEN")
    if token:
        entry["headers"] = {"Authorization": f"Bearer {token}"}

    # 1 and 2: use the installed bridge, or install Browser Pilot after a yes.
    download = services.root / "browser-pilot"
    installed_now = False
    if not mcp.browser_pilot_bridge().exists() and not _run(mcp.probe(name, entry))["ready"]:
        _install_browser_pilot(mcp.BROWSER_PILOT_REPOSITORY, download)
        installed_now = True

    # 3: the connector.
    section[name] = entry
    services.settings.set_section("connectors", section)
    click.echo(f"Saved Browser Pilot at {url} as the connector {name}.")
    if token:
        click.echo("The bridge password from BROWSER_PILOT_TOKEN is saved with it in your settings file.")

    # 4: check it.
    result = _run(mcp.probe(name, entry, call="status"))
    if not result["ready"] and installed_now:
        time.sleep(3)  # the new bridge takes a moment to start
        result = _run(mcp.probe(name, entry, call="status"))
    if not result["ready"]:
        click.secho(f"The bridge does not answer at {url}: {result['error']}", fg="yellow")
        bridge = mcp.browser_pilot_bridge()
        click.echo(f"Start it, then run this command again:\n\n  python3 {bridge if bridge.exists() else 'bridge/bridge.py'} "
                   f"--port {port}")
        sys.exit(1)
    click.echo(f"It connects, with these tools: {', '.join(result['tools'])}")
    if result["output"]:
        click.secho(result["output"].strip(), dim=True)

    # 5: the step only the user can do.
    folder = download / "extension" if (download / "extension").is_dir() else None
    click.echo("\nOne step is left, in Chrome, if you have not done it yet:")
    click.echo("  1. Open chrome://extensions.")
    click.echo("  2. Switch on Developer mode, at the top right.")
    click.echo(f"  3. Choose Load unpacked, and pick the folder {folder}." if folder else
               "  3. Choose Load unpacked, and pick the extension folder in your Browser Pilot download.")
    click.echo("Then ask Jarvis to look something up on a website. It works in a tab group of its own.")


def _install_browser_pilot(repository: str | None, target: Path) -> None:
    """Clone Browser Pilot and run its own install script, after the user says yes. Stops on any failure."""
    if not repository:
        click.echo("Browser Pilot is not installed, and its README names no public address to download it from.")
        click.echo("Install it by hand with the steps in its README, which start the bridge and load the Chrome extension. "
                   "Then run this command again.")
        click.secho("If the bridge runs on another port, run: jarvis browser-use --port <port>", dim=True)
        sys.exit(1)
    if shutil.which("git") is None:
        raise click.ClickException("Installing Browser Pilot needs git. Install git, then run this command again.")
    windows = sys.platform.startswith("win")
    click.echo("Browser Pilot is not installed. Jarvis is about to:")
    click.echo(f"  1. Download it with: git clone --depth 1 {repository} {target}")
    if windows:
        click.echo("  2. Nothing more, because Browser Pilot has no installer for Windows. You start its bridge yourself.")
    else:
        click.echo("  2. Run its own install script, scripts/install.sh. It copies the bridge to "
                   "~/.local/share/browser-pilot and starts it each time you log in.")
    if not click.confirm("Go ahead?", default=False):
        click.echo("Nothing was installed.")
        sys.exit(1)
    if not target.exists() and subprocess.call(["git", "clone", "--depth", "1", repository, str(target)]) != 0:
        raise click.ClickException("git clone failed. Nothing else was changed.")
    if windows:
        click.echo(f"Start the bridge and leave it running:\n\n  python {target / 'bridge' / 'bridge.py'}\n\n"
                   "Then run this command again.")
        sys.exit(1)
    if subprocess.call(["sh", str(target / "scripts" / "install.sh")], cwd=str(target)) != 0:
        raise click.ClickException("The Browser Pilot install script failed. Its output is above.")


@main.group()
def computer():
    """Let Jarvis see the screen and use the mouse and keyboard. Off until you enable it."""


def _set_computer(enabled: bool) -> Any:
    services = _services()
    section = services.settings.section("computer")
    section["enabled"] = enabled
    services.settings.set_section("computer", section)
    return services


@computer.command("enable")
def computer_enable():
    """Turn computer use on."""
    from .runtime import computer as screen
    _set_computer(True)
    click.echo("Computer use is on. Jarvis can now ask to see the screen and to use the mouse and keyboard.")
    click.echo("In auto mode it asks you first. If you move the mouse while it works, it pauses.")
    try:
        import mss  # noqa: F401
        import pyautogui  # noqa: F401
    except ImportError:
        click.secho(f"It needs extra packages first: {screen.INSTALL}", fg="yellow")
    except Exception:  # pyautogui fails on import without a display; `jarvis computer check` explains
        pass
    click.echo("Check that it works: jarvis computer check")


@computer.command("disable")
def computer_disable():
    """Turn computer use off."""
    _set_computer(False)
    click.echo("Computer use is off.")


@computer.command("check")
def computer_check():
    """Take one screenshot and report the scale and the permissions. Clicks and types nothing."""
    from .runtime import computer as screen
    services = _services()
    click.echo(f"Computer use is {'on' if screen.is_enabled(services.settings.section('computer')) else 'off'}.")
    try:
        report = screen.check()
    except screen.SetupError as exc:
        raise click.ClickException(str(exc)) from exc
    except Exception as exc:  # a capture failure: say what failed, never a traceback
        raise click.ClickException(f"The screenshot failed: {exc}") from exc
    width, height = report["display"]
    click.echo(f"Main display: {width:g}x{height:g} at ({report['origin'][0]:g}, {report['origin'][1]:g}), "
               f"captured at {report['captured'][0]}x{report['captured'][1]} pixels (scale {report['native_scale']:g}).")
    click.echo(f"Screenshot for the model: {report['screenshot'][0]}x{report['screenshot'][1]} pixels, "
               f"{report['scale'][0]:.3f} pixels per screen unit.")
    states = {True: "yes", False: "no", None: "unknown"}
    if report["platform"] == "darwin":
        click.echo(f"Screen Recording permitted: {states[report['screen_permitted']]}")
    click.echo(f"Input control permitted: {states[report['input_permitted']]}")
    for problem in report["problems"]:
        click.secho(problem, fg="yellow")


def _echo_output(found: workspace.GoogleState) -> None:
    if found.output:
        click.secho("gwscli auth status says:\n" + "\n".join("  " + line for line in found.output.splitlines()),
                    dim=True)


def _echo_state(found: workspace.GoogleState) -> None:
    click.echo(found.message)
    if found.services:
        click.echo(f"Services: {', '.join(found.services)}.")
    _echo_output(found)


def _google_status(read) -> None:
    found = read()
    _echo_state(found)
    if found.state == "ready":
        click.echo("Ask Jarvis about your mail, calendar or files.")
        return
    click.echo("Next: jarvis google setup")
    sys.exit(1)


def _offer(tool: str, arguments: list[str], default: bool) -> bool:
    """Run one sign-in command, after a yes. True when it ran and worked."""
    if not click.confirm(f"Run `{' '.join([tool, *arguments])}` now?", default=default):
        return False
    code = subprocess.call([shutil.which(tool) or tool, *arguments])
    if code != 0:
        sys.exit(code)
    return True


def _gws_setup(found: workspace.GoogleState) -> None:
    if not found.has_client:
        click.echo("\ngws signs in with a Google sign-in client of your own. `gws auth setup` makes one. It needs\n"
                   "Google's `gcloud` tool. Without `gcloud`, follow \"Manual OAuth setup\" in the gws README:\n"
                   f"  {workspace.GWS_REPO}#manual-oauth-setup-google-cloud-console")
        _offer("gws", ["auth", "setup"], default=False)
    click.echo("\nThe sign-in is `gws auth login`. It opens Google in your browser. Choose only the services you want:\n"
               "Google refuses a long list for a sign-in client that it has not verified.")
    if _offer("gws", workspace.GWS_LOGIN, default=False):
        _echo_state(workspace.google_state())


def _gwscli_setup(found: workspace.GoogleState, read) -> None:
    _echo_output(found)
    if found.state == "not_signed_in":
        click.echo("\ngwscli signs in with a Google sign-in client of your own. To make one:\n"
                   f"  1. Open {workspace.GWSCLI_PERSONAL}\n"
                   "  2. Choose a Google Cloud project, or create one.\n"
                   "  3. Click Create Client, and download the client file.\n"
                   "Then register the file with `gwscli auth setup`, which asks for the path to the file.\n"
                   "If you registered a file before, skip this: `gwscli auth setup` removes the earlier sign-in.")
        _offer("gwscli", ["auth", "setup"], default=True)
    login = "gwscli " + " ".join(workspace.GWSCLI_LOGIN)
    click.echo(f"\nThe sign-in is `{login}`. It prints a link. Open the link in your browser, choose your "
               "Google account, and allow access to the calendar.\nFor another service, put its name in place "
               "of `calendar`, for example `gwscli auth login gmail`.")
    if _offer("gwscli", workspace.GWSCLI_LOGIN, default=True):
        click.echo(read().message)


def _google_setup(read) -> None:
    found = read()
    click.echo(found.message)
    if found.state == "ready":
        click.echo("Google Workspace is ready. Ask Jarvis about your mail, calendar or files.")
        return
    if found.state == "missing":
        click.echo("\nInstall gws in one of these ways, then run `jarvis google setup` again.\n"
                   "  macOS or Linux, with Homebrew:  brew install googleworkspace-cli\n"
                   "  With Node.js 18 or later:       npm install -g @googleworkspace/cli\n"
                   f"  Or download it from {workspace.GWS_REPO}/releases\n"
                   f"Jarvis also works with gwscli, Google's own tool: {workspace.GWSCLI_GUIDE}")
    elif found.tool == "gws" and found.state != "unknown":
        # gws signs in again to add a service, so no_calendar uses the same steps.
        _gws_setup(found)
    elif found.tool == "gwscli" and found.state != "unknown":
        _gwscli_setup(found, read)
    click.echo(f"\nThe full guide: {workspace.GOOGLE_GUIDE}")


@main.group()
def google():
    """Google Workspace through gws (or gwscli): Gmail, Calendar, Drive, Docs, Sheets and more."""


@google.command("status")
def google_status():
    """Say whether the tool is installed and signed in, and which services it reaches. Changes nothing."""
    _google_status(workspace.google_state)


@google.command("setup")
def google_setup():
    """Show the steps to connect Google Workspace, and offer to run the sign-in."""
    _google_setup(workspace.google_state)


@main.group()
def calendar():
    """Google Calendar. The same as `jarvis google`, and it also checks access to the calendar."""


@calendar.command("status")
def calendar_status():
    """Say whether Jarvis can reach your calendar. Changes nothing."""
    _google_status(workspace.calendar_state)


@calendar.command("setup")
def calendar_setup():
    """Show the steps to connect Google Calendar, and offer to run the sign-in."""
    _google_setup(workspace.calendar_state)


@main.group()
def telegram():
    """Use Jarvis from Telegram. Only the people on the allow list can use the bot."""


def _telegram_allow(services, user_id: int) -> None:
    section = services.settings.section("telegram")
    users = [int(item) for item in section.get("allowed_users") or [] if str(item).strip().lstrip("-").isdigit()]
    if user_id not in users:
        users.append(user_id)
    section["allowed_users"] = users
    services.settings.set_section("telegram", section)


@telegram.command("run")
def telegram_run():
    """Run the bot in the foreground. Press Ctrl+C to stop it."""
    from .integrations import telegram as bot
    services = _services()
    token = bot.bot_token(services.settings)
    if not token:
        raise click.ClickException("There is no bot token yet. Run: jarvis telegram setup")
    if not bot.allowed_users(services.settings.section("telegram")):
        click.secho("Nobody is on the allow list yet, so the bot only tells each person their id. "
                    "Add yourself with: jarvis telegram setup", fg="yellow")

    def ready(me):
        click.echo(f"@{me.get('username')} is running. Press Ctrl+C to stop it.")

    try:
        _run(bot.serve(services, token, ready))
    except KeyboardInterrupt:
        click.echo("Stopped.")
    except bot.TelegramError as exc:
        raise click.ClickException(str(exc)) from exc


@telegram.command("setup")
def telegram_setup():
    """Connect a bot and put your own Telegram account on the allow list."""
    from .integrations import telegram as bot
    services = _services()
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if token:
        click.echo("Jarvis uses the token in TELEGRAM_BOT_TOKEN.")
    else:
        click.echo("1. In Telegram, open a chat with @BotFather.\n"
                   "2. Send /newbot and follow the steps. BotFather then sends you a token.")
        token = click.prompt("Paste the token here (it stays hidden)", hide_input=True).strip()
    try:
        me = _run(bot.check_token(token))
    except bot.TelegramError as exc:
        raise click.ClickException(f"Telegram did not accept that token. {exc}") from exc
    if not os.environ.get("TELEGRAM_BOT_TOKEN"):
        section = services.settings.section("telegram")
        section["token"] = token
        services.settings.set_section("telegram", section)
        click.echo(f"Saved the token in {services.settings.path}.")
    click.echo(f"Now send any message to @{me.get('username')} from your own Telegram account. Jarvis waits two minutes.")
    try:
        sender = _run(bot.wait_for_sender(token, 120))
    except bot.TelegramError as exc:
        raise click.ClickException(str(exc)) from exc
    if not sender:
        click.echo("No message arrived. Run this command again, or add an id with: jarvis telegram allow <id>")
        sys.exit(1)
    name = " ".join(part for part in (sender.get("first_name"), sender.get("last_name")) if part) or "this person"
    if click.confirm(f"The message came from {name}, Telegram user id {sender['id']}. Allow this person to use the bot?",
                     default=True):
        _telegram_allow(services, int(sender["id"]))
        click.echo("Done. Start the bot with: jarvis telegram run")
    else:
        click.echo("Nobody was added. Add an id later with: jarvis telegram allow <id>")


@telegram.command("allow")
@click.argument("user_id", type=int)
def telegram_allow(user_id):
    """Put a Telegram user id on the allow list. The bot shows a stranger their id."""
    _telegram_allow(_services(), user_id)
    click.echo(f"Telegram user {user_id} can now use the bot. Restart the bot if it is running.")


@telegram.command("status")
def telegram_status():
    """Show whether a token is set, who is allowed, and whether Telegram accepts the token."""
    from .integrations import telegram as bot
    services = _services()
    token = bot.bot_token(services.settings)
    source = "TELEGRAM_BOT_TOKEN" if os.environ.get("TELEGRAM_BOT_TOKEN") else "the settings file"
    click.echo(f"A token is set in {source}." if token else "There is no token. Run: jarvis telegram setup")
    users = sorted(bot.allowed_users(services.settings.section("telegram")))
    click.echo(f"These Telegram users can use the bot: {', '.join(map(str, users))}." if users
               else "Nobody is on the allow list.")
    if token:
        try:
            me = _run(bot.check_token(token))
            click.echo(f"Telegram accepts the token. The bot is @{me.get('username')}.")
        except bot.TelegramError as exc:
            click.secho(f"Telegram does not accept the token. {exc}", fg="red")


@main.command()
def memory():
    """Show what Jarvis remembers. The files are plain Markdown you can edit."""
    services = _services()
    click.echo(services.memory.prompt() or "Nothing saved yet.")
    click.secho(f"\nFiles: {services.root / 'memory'}", dim=True)


@main.command()
def usage():
    """Show subscription limits and the tokens used through Jarvis."""
    from .runtime.agent import Agent
    services = _services()
    report = _run(_closing(services, Agent(services).usage(refresh=True)))
    for row in report["limits"]:
        click.secho(row["label"] + (f"  ({row['plan']})" if row.get("plan") else ""), bold=True)
        for window in row["windows"]:
            reset = time.strftime("%d %b %H:%M", time.localtime(window["resets_at"])) if window.get("resets_at") else "unknown"
            click.echo(f"  {window['name']:<14} {window['used'] * 100:>3.0f}% used   resets {reset}")
        click.secho(f"  as of {time.strftime('%d %b %H:%M', time.localtime(row['at']))}", dim=True)
    if not report["limits"]:
        click.echo("No subscription has reported its limits yet. They appear after the first turn.")
    if report["totals"]:
        click.secho("\nTokens used through Jarvis", bold=True)
        for row in report["totals"]:
            cost = f"   ${row['cost_usd']:.2f}" if row["cost_usd"] else ""
            click.echo(f"  {row['provider']}/{row['model']:<26} {row['turns']:>4} turns   "
                       f"{row['input'] + row['cache_read'] + row['cache_write']:>9,} in   {row['output']:>8,} out{cost}")


@main.command()
@click.argument("query", nargs=-1)
def sessions(query):
    """List earlier chats. Open one with: jarvis -r <id>"""
    for session in _services().store.sessions(" ".join(query), limit=30):
        if session.get("message_count"):
            when = time.strftime("%d %b %H:%M", time.localtime(session["updated_at"]))
            click.echo(f"{session['id']}  {when}  {session['title'] or 'Untitled'}")


@main.command()
def projects():
    """List your projects, which are the folders you opened and the folders your chats work in. Open one with: jarvis -C <path>"""
    rows = _services().projects.list()
    if not rows:
        click.echo("There are no projects yet. Start Jarvis in a folder, or open one with: jarvis -C <path>")
    for row in rows:
        when = time.strftime("%d %b %H:%M", time.localtime(row["last_used"])) if row["last_used"] else "never"
        chats = f"{row['chats']} chat{'' if row['chats'] == 1 else 's'}"
        branch = row["git_branch"] or "-"
        click.echo(f"{row['name']:<24} {branch:<20} {chats:>9}  {when}  {row['path']}"
                   + ("" if row["exists"] else "  (the folder is gone)"))


async def _closing(services, awaitable):
    try:
        return await awaitable
    finally:
        await services.aclose()


@main.group()
def voice():
    """The built-in voice: speech-to-text and text-to-speech on this computer."""


def _megabytes(size: int) -> str:
    return f"{size / 1_000_000:.0f} MB"


@voice.command("setup")
@click.option("-y", "--yes", is_flag=True, help="Download without asking first")
@click.option("--auto", is_flag=True, help="For the install scripts: do not ask, and skip a voice that is not wanted")
def voice_setup(yes, auto):
    """Download the built-in voice, turn it on and test it."""
    from .runtime import local_voice

    if auto:
        if not local_voice.wants_auto_download(_services().settings.section("voice")):
            click.echo("Skipped the voice download. It is installed already, turned off, or not wanted.")
            return
        yes = True

    try:
        local_voice.require_engine()
    except local_voice.VoiceError as exc:
        raise click.ClickException(str(exc)) from exc
    if local_voice.is_disabled():
        local_voice.enable()
        click.echo("The built-in voice was off. It is on now.")
    _install_voice(yes)


def _install_voice(yes: bool) -> None:
    """Download what is missing, with a progress bar, then test the voice."""
    from .runtime import local_voice

    todo = local_voice.missing()
    if todo:
        total = local_voice.download_size(todo)
        click.echo(f"Jarvis will download these files into {local_voice.root()}:")
        for label in dict.fromkeys(item.label for item in todo):
            size = local_voice.download_size(item for item in todo if item.label == label)
            click.echo(f"  {label:<38} {_megabytes(size):>7}")
        click.echo(f"That is {_megabytes(total)} in all. Everything runs on this computer after the download.")
        if not yes and not click.confirm("Download them now?", default=True):
            click.echo("Nothing was downloaded.")
            return
        received: dict[str, int] = {}
        with click.progressbar(length=total, label="Downloading", show_percent=True, show_eta=True) as bar:
            def progress(item, done):
                bar.update(done - received.get(item.target, 0))
                received[item.target] = done
            try:
                local_voice.download(todo, progress)
            except local_voice.VoiceError as exc:
                raise click.ClickException(str(exc)) from exc
    else:
        click.echo(f"The built-in voice is already installed in {local_voice.root()}.")
    click.echo("Testing it: Jarvis says a sentence, then transcribes what it said.")
    try:
        result = local_voice.selftest()
    except local_voice.VoiceError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f'  Jarvis said:  "{result["said"]}"')
    click.echo(f'  Jarvis heard: "{result["heard"]}"')
    click.echo(f"  The models loaded in {result['load_seconds']} s. The first sound was ready after "
               f"{result['first_audio_seconds']} s, {result['audio_seconds']} s of speech took {result['speak_seconds']} s "
               f"to make, and transcribing it took {result['transcribe_seconds']} s.")
    if result["match"]:
        click.secho("The built-in voice works.", fg="green")
    else:
        click.secho("Jarvis heard other words than it said. Try dictation yourself to judge it.", fg="yellow")
    section = _services().settings.section("voice")
    routes = [f"voice.{key} is {section[key]}" for key in ("stt", "tts") if section.get(key) not in (None, "", "local")]
    if routes:
        click.echo(f"Your settings still send speech to a server ({', '.join(routes)}). "
                   "Set them to local, or remove them, to use the built-in voice.")
    else:
        click.echo('The web app, the desktop app and the terminal now use it. Hear it with: jarvis voice say "Hello"')


@voice.command("status")
def voice_status():
    """Show what is installed and what Jarvis uses for speech."""
    from .runtime import local_voice, media

    services = _services()
    info = local_voice.status(services.settings.section("voice"))
    size = _megabytes(info["disk_bytes"])
    if info["state"] == "off":
        click.echo(f"The built-in voice is off. Its files take {size}. Turn it on with: jarvis voice enable")
    elif info["state"] == "downloading":
        done, total = info["download"]["done"], info["download"]["total"]
        click.echo(f"The built-in voice is downloading: {_megabytes(done)} of {_megabytes(total)}.")
    elif not info["installed"]:
        click.echo("The built-in voice is not installed. Run: jarvis voice setup")
        if info["disk_bytes"]:
            click.echo(f"An unfinished download takes {size}. The next download continues from there.")
    else:
        click.echo(f"The built-in voice is installed in {info['folder']} ({size}).")
    if not info["engine_installed"]:
        click.echo("The voice extra is not installed. Install it with: pip install 'jarvis-ai-assistant[voice]'")
    caps = media.capabilities(services.registry)
    section = services.settings.section("voice")
    names = {"stt": ("Speech-to-text", "Parakeet TDT 0.6B v3"), "tts": ("Text-to-speech", "Kokoro v1.0")}
    for what, (job, model) in names.items():
        engine = caps[f"{what}_engine"]
        if engine == "local":
            where = f"the built-in voice ({model})" if caps[what] else \
                f"the built-in voice, but it is not ready. {local_voice.not_ready_message(what)}"
        elif engine == "server":
            where = f"{section.get(what)}" + ("" if caps[what] else ", which Jarvis does not know as a provider")
        else:
            where = "nothing yet. Run: jarvis voice setup"
        click.echo(f"{job} uses {where}.")
    if caps["tts_engine"] == "local" and caps["voices"]:
        click.echo(f"Jarvis speaks as {caps['voice']}. The other voices are {', '.join(v for v in caps['voices'] if v != caps['voice'])}.")


@voice.command("unload")
def voice_unload():
    """Free the voice models from memory now. The next use loads them again."""
    from .runtime import local_voice

    local_voice.unload()
    click.echo("Asked every running Jarvis to free the voice from memory. It loads again the next time you use it.")


@voice.command("disable")
def voice_disable():
    """Turn the built-in voice off. Its files stay on disk."""
    from .runtime import local_voice

    local_voice.disable()
    click.echo(f"The built-in voice is off. Its files take {_megabytes(local_voice.disk_size())} on disk. "
               "Turn it on with: jarvis voice enable")


@voice.command("enable")
def voice_enable():
    """Turn the built-in voice on again."""
    from .runtime import local_voice

    local_voice.enable()
    click.echo("The built-in voice is on." + (" Download it with: jarvis voice setup" if local_voice.missing() else ""))


@voice.command("reinstall")
@click.option("-y", "--yes", is_flag=True, help="Do not ask first")
def voice_reinstall(yes):
    """Delete the voice files and download them again."""
    from .runtime import local_voice

    try:
        local_voice.require_engine()  # before anything is deleted
        question = (f"Delete {local_voice.root()} ({_megabytes(local_voice.disk_size())}) and download "
                    f"{_megabytes(local_voice.download_size(local_voice.catalog()))} again?")
        if not yes and not click.confirm(question, default=False):
            click.echo("Nothing was deleted.")
            return
        local_voice.remove_models()
    except local_voice.VoiceError as exc:
        raise click.ClickException(str(exc)) from exc
    local_voice.enable()
    _install_voice(True)


@voice.command("say")
@click.argument("text", nargs=-1, required=True)
@click.option("--voice", "voice_name", help="A built-in voice, such as bf_emma or am_adam")
@click.option("-o", "--out", type=click.Path(dir_okay=False), help="Save the audio to this file instead of playing it")
def voice_say(text, voice_name, out):
    """Say a sentence with the voice Jarvis uses, or save it to a file."""
    from .runtime import local_voice, media

    services = _services()

    async def collect() -> bytes:
        return b"".join([chunk async for chunk in media.speak(services.registry, " ".join(text), voice_name)])

    try:
        audio = _run(_closing(services, collect()))
    except media.MediaError as exc:
        raise click.ClickException(str(exc)) from exc
    if out:
        Path(out).write_bytes(local_voice.finish_wav(audio))
        click.echo(f"Saved to {out}.")
        return
    player = local_voice.Player()
    try:
        player.play(local_voice.to_pcm(audio))
        player.wait()
    except local_voice.VoiceError as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        player.close()


if __name__ == "__main__":
    main()
