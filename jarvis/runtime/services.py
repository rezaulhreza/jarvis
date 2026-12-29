"""Everything a UI needs, wired once: settings, sessions, providers, memory, tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..llm import Registry
from . import code_tool, computer, media
from .artifacts import Artifacts, artifact_tool
from .checkpoints import Checkpoints
from .config import Settings, data_dir, ensure_dirs, package_config_dir
from .connectors import Connectors
from .memory import TARGETS, Memory, MemoryError_, Skills, Workflows
from .projects import Projects
from .store import Store
from .tools import Tool, ToolContext, ToolResult, WebConfig, clip, core_tools, schema


class Services:
    def __init__(self, root: Path | None = None):
        self.root = root or ensure_dirs()
        self.settings = Settings(self.root / "config" / "settings.yaml")
        self.store = Store(self.root / "sessions.db")
        self.projects = Projects(self.root / "projects.json", self.store)  # the folders the user opened
        self.registry = Registry(self.settings)
        self.memory = Memory(self.root / "memory")
        # The user's own, then the bundled ones shipped in the wheel, then the repository's.
        self.skills = Skills(self.root / "skills", Path(__file__).resolve().parent.parent / "skills",
                             package_config_dir() / "skills")
        self.workflows = Workflows(self.root / "workflows")
        self.checkpoints = Checkpoints(self.root / "checkpoints")  # undo records for file changes
        self.artifacts = Artifacts(self.root / "artifacts")  # what the artifact tool saves, one folder per chat
        self._knowledge: Any = None
        self.connectors = Connectors(self.settings.section("connectors"))

    # --- knowledge -----------------------------------------------------

    def knowledge(self) -> Any:
        """The knowledge base, opened on first use. Embeddings are on only when a model is set."""
        if self._knowledge is None:
            from ..knowledge import KnowledgeBase, OpenAICompatEmbedder
            embedder = None
            parsed = self.registry.split_route(self.settings.section("knowledge").get("embeddings"))
            if parsed and parsed[1]:
                provider = self.registry.get(parsed[0])
                base_url = getattr(provider, "base_url", None)
                if base_url:
                    embedder = OpenAICompatEmbedder(base_url, provider.api_key, model=parsed[1])
            self._knowledge = KnowledgeBase(self.root / "knowledge" / "index.db", embedder)
        return self._knowledge

    # --- personas ------------------------------------------------------

    def persona_dirs(self) -> list[Path]:
        # The user's own, then the copies shipped in the wheel, then the repository's.
        return [self.root / "config" / "personas", Path(__file__).resolve().parent.parent / "personas",
                package_config_dir() / "personas"]

    def personas(self) -> list[str]:
        names = {path.stem for folder in self.persona_dirs() if folder.is_dir() for path in folder.glob("*.md")}
        return sorted(names)

    def persona_text(self, name: str) -> str:
        for folder in self.persona_dirs():
            path = folder / f"{name}.md"
            if path.exists():
                return path.read_text(encoding="utf-8").strip()
        return ""

    # --- tools ---------------------------------------------------------

    def tools(self, session_id: str | None = None) -> list[Tool]:
        tools = core_tools(WebConfig.load(self.settings.section("web"))) + self._hosted_tools(session_id)
        tools += self.connectors.tools()
        if code_tool.supported():
            tools.append(code_tool.run_code_tool(tools))
        # Off until the user enables it. A fresh tool per call, so each turn has its own action count.
        if computer.is_enabled(self.settings.section("computer")):
            tools.append(computer.computer_tool(self.settings.section("computer")))
        return tools

    def _hosted_tools(self, session_id: str | None) -> list[Tool]:
        string = {"type": "string"}

        async def memory_tool(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            target, action = arguments.get("target", "memory"), arguments["action"]
            if target not in TARGETS:
                return ToolResult("target must be user or memory.", True)
            origin = {"source": "chat", "session_id": session_id}
            try:
                if action == "add":
                    return ToolResult(self.memory.add(target, arguments.get("text", ""), origin))
                if action in ("update", "replace"):
                    return ToolResult(self.memory.update(target, arguments.get("old", ""), arguments.get("text", ""), origin))
                if action == "remove":
                    return ToolResult(self.memory.remove(target, arguments.get("old", ""), origin))
            except MemoryError_ as exc:
                return ToolResult(str(exc), True)
            return ToolResult("action must be add, update or remove.", True)

        async def search_history(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            hits = self.store.search(arguments["query"], limit=8, exclude_session=session_id)
            if not hits:
                return ToolResult("Nothing in earlier conversations matches.")
            return ToolResult("\n\n".join(f"[{hit['title'] or 'Untitled'}] {hit['role']}: {hit['excerpt']}" for hit in hits))

        async def search_knowledge(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            import asyncio
            base = self.knowledge()
            hits = await asyncio.to_thread(base.search, arguments["query"], 6)
            if not hits:
                return ToolResult("Nothing in the knowledge base matches.")
            parts = [f"Source: {hit.source}" + (f" ({hit.heading})" if hit.heading else "") + f"\n{hit.text}" for hit in hits]
            return ToolResult(clip("\n\n---\n\n".join(parts), 20_000))

        async def skill_tool(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            skill = self.skills.get(arguments["name"])
            if skill is None:
                names = ", ".join(item.name for item in self.skills.list()) or "none"
                return ToolResult(f"There is no skill called {arguments['name']}. Skills: {names}.", True)
            return ToolResult(f"Skill folder: {skill.path.parent}\n\n{skill.body()}")

        async def image_tool(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            try:
                path = await media.generate_image(self.registry, arguments["prompt"], arguments.get("size"))
            except media.MediaError as exc:
                return ToolResult(str(exc), True)
            return ToolResult(f"Image saved to {path}", meta={"image_path": str(path)})

        async def skill_manage(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            action, name = arguments["action"], arguments["name"]
            try:
                if action == "save":
                    path = self.skills.save(name, arguments.get("description", ""), arguments.get("body", ""))
                    return ToolResult(f"Skill saved to {path}")
                if action == "delete":
                    deleted = self.skills.delete(name)
                    return ToolResult("Deleted." if deleted else "There is no such skill of your own.", not deleted)
            except MemoryError_ as exc:
                return ToolResult(str(exc), True)
            return ToolResult("action must be save or delete.", True)

        tools = [
            # Memory goes into every later prompt, so a write needs the same yes as a file edit.
            Tool("memory", "Save, change or remove a lasting fact. target `user` is for facts about the user "
                 "(name, preferences, projects); target `memory` is for your own notes (lessons, environment facts). "
                 "Save only what stays true and matters in later conversations, as one short sentence. "
                 "When a saved entry is wrong or out of date, update it instead of adding another.",
                 schema({"action": {**string, "enum": ["add", "update", "remove"]},
                         "target": {**string, "enum": list(TARGETS)},
                         "text": {**string, "description": "The new entry, one short sentence"},
                         "old": {**string, "description": "Text of the entry to update or remove"}}, ["action", "target"]),
                 "edit", memory_tool, hosted=True),
            Tool("search_history", "Search earlier conversations with the user for something said before.",
                 schema({"query": string}, ["query"]), "safe", search_history, hosted=True),
        ]
        tools.append(Tool("skill", "Load the full instructions of a skill listed in the system prompt.",
                          schema({"name": string}, ["name"]), "safe", skill_tool, hosted=True))
        # A skill becomes an instruction in later conversations and is a file outside the working folder, so it asks first.
        tools.append(Tool("skill_manage", "Save or delete one of your own skills. `save` creates the skill or "
                          "replaces it. The body is Markdown: when to use it, then the exact steps and commands.",
                          schema({"action": {**string, "enum": ["save", "delete"]},
                                  "name": {**string, "description": "Lowercase with hyphens, for example deploy-site"},
                                  "description": {**string, "description": "One line: what it does and when to use it"},
                                  "body": string}, ["action", "name"]),
                          "outside", skill_manage, hosted=True))
        tools.append(artifact_tool(self.artifacts, session_id))
        if self._has_knowledge():
            tools.append(Tool("search_knowledge", "Search the user's own documents in the knowledge base.",
                              schema({"query": string}, ["query"]), "safe", search_knowledge, hosted=True))
        if media.capabilities(self.registry)["image"]:
            tools.append(Tool("generate_image", "Create an image from a text description. Returns the file path.",
                              schema({"prompt": string, "size": {**string, "description": "For example 1024x1024"}}, ["prompt"]),
                              "safe", image_tool, hosted=True))
        return tools

    def _has_knowledge(self) -> bool:
        index = self.root / "knowledge" / "index.db"
        if not index.exists():
            return False
        try:
            return self.knowledge().stats().get("sources", 0) > 0
        except Exception:  # a broken index must not stop a chat
            return False

    async def reload_connectors(self) -> None:
        await self.connectors.close()
        self.connectors = Connectors(self.settings.section("connectors"))

    async def aclose(self) -> None:
        await self.connectors.close()
        await self.registry.aclose()
        self.store.close()


__all__ = ["Services", "data_dir"]
