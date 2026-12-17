"""Settings and accounts of Open WebUI, changed through its own code. Runs inside monkey-webui.

Called by scripts/admin.py, which reads the last line of output: one JSON object. No web sign-in and no
login token is involved; being allowed to use Docker on the PC is what gives access. Passwords arrive on
standard input, never as arguments.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import urllib.request
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

Json = dict[str, Any]

CODE = Path(__file__).resolve().parent.parent / "openwebui"
NUM_CTX = 24576
GATEWAY = "http://monkey-gateway:11434"
EMBEDDING = "BAAI/bge-m3"
TOOL_ID, FILTER_ID, ANALYST_ID = "monkey_corpus_suite", "monkey_queue", "monkey-analyst"
ROLES = ("user", "admin", "pending")
PUBLIC = {"principal_type": "user", "principal_id": "*", "permission": "read"}
BANNER = {
    "id": "monkey-reports",
    "type": "info",
    "title": "",
    "content": "[<u>Open Monkey Reports</u>](http://localhost:3100/#reports)",
    "dismissible": False,
    "timestamp": 0,
}
CONFIG: Json = {
    "ui.enable_signup": False,
    "ui.default_user_role": "pending",
    "auth.enable_api_keys": False,
    "notes.enable": True,
    "ollama.enable": True,
    "ollama.base_urls": [GATEWAY],
    "rag.enable_hybrid_search": True,
    "rag.top_k": 15,
    "rag.top_k_reranker": 10,
    "system_model.autocomplete.enable": False,
    "ui.enable_community_sharing": False,  # its button uploads a chat to a public website
}
# Settings that can send text outside this PC; setup warns about them and leaves them alone.
OUTSIDE = {
    "web.search.enable": "web search",
    "image_generation.enable": "image generation",
    "images.edit.enable": "image editing",
    "audio.stt.engine": "a speech recognition service",
    "audio.tts.engine": "a speech output service",
    "rag.embedding_engine": "a document search service",
    "rag.reranking_engine": "a document ranking service",
    "rag.content_extraction_engine": "a document reading service",
    "tool_server.connections": "outside tool servers",
    "google_drive.enable": "Google Drive",
    "onedrive.enable": "OneDrive",
}
OPENAI = ("openai.enable", "openai.api_keys", "openai.api_base_urls")
# What every member may do. Sharing is with chosen people; sharing with everyone stays off.
PERMISSIONS = (("workspace", "knowledge"), ("sharing", "knowledge"), ("features", "notes"))
# What members do not need, and what could reach outside this PC. Speech is here because some browsers send it to their maker.
DENIED = (("chat", "web_upload"), ("chat", "stt"), ("chat", "tts"), ("chat", "call"), ("features", "web_search"),
          ("features", "image_generation"), ("features", "video_generation"), ("features", "code_interpreter"),
          ("features", "webhooks"), ("features", "api_keys"), ("sharing", "public_knowledge"), ("sharing", "public_chats"),
          ("sharing", "open_chats"), ("sharing", "public_notes"))


class InsideError(Exception):
    """The request cannot be carried out; the message is for the administrator."""


def config_updates(current: Json) -> Json:
    """Return the saved settings that differ from what monkeyNG needs, with their new values."""
    updates = {key: value for key, value in CONFIG.items() if current.get(key) != value}
    banners = current.get("ui.banners") or []
    if all(banner.get("id") != BANNER["id"] for banner in banners):
        updates["ui.banners"] = [*banners, BANNER]
    permissions = copy.deepcopy(current.get("user.permissions") or {})
    for group, name in PERMISSIONS:
        permissions.setdefault(group, {})[name] = True
    for group, name in DENIED:
        permissions.setdefault(group, {})[name] = False
    if permissions != current.get("user.permissions"):
        updates["user.permissions"] = permissions
    return updates


# The example collection that every member can read; nobody but administrators can change it.
EXAMPLES = Path("/app/monkeyNG/examples")
EXAMPLES_NAME = "Example interviews (made up)"
EXAMPLES_ABOUT = "Three invented interviews about a tool library, for trying things out. No real person said any of this."


def outside_warnings(current: Json) -> list[str]:
    """Name the settings that may send text to an outside service; never show keys or addresses."""
    found = [what for key, what in OUTSIDE.items() if current.get(key)]
    urls = [url for url in current.get("openai.api_base_urls") or [] if url and "api.openai.com" not in url]
    if current.get("openai.enable") and (any(current.get("openai.api_keys") or []) or urls):
        found.insert(0, "models of another provider")
    return [f"Open WebUI has {what} turned on. It may send text outside this PC; see Admin Settings." for what in found]


def grants_with_public(grants: list[Json]) -> list[Json]:
    """Return the access list with public read added; the others stay."""
    plain = [{key: grant[key] for key in PUBLIC} for grant in grants]
    return plain if PUBLIC in plain else [*plain, PUBLIC]


def wanted_model(current: Json | None, model_id: str, base: str | None) -> Json:
    """Return how a model should be stored, keeping the administrator's own choices."""
    analyst = base is not None
    start: Json = current or {
        "id": model_id,
        "name": "Monkey Analyst" if analyst else model_id,
        "meta": {} if analyst else {"description": "Base model for Monkey Analyst"},
        "params": {},
        "access_grants": [],
    }
    wanted = copy.deepcopy(start)
    wanted |= {"base_model_id": base, "is_active": True}
    wanted["access_grants"] = grants_with_public(start.get("access_grants") or [])
    if analyst:
        wanted["params"] = {**(start.get("params") or {}), "num_ctx": NUM_CTX}
        tools = (start.get("meta") or {}).get("toolIds") or []
        if TOOL_ID not in tools:
            wanted["meta"] = {**(start.get("meta") or {}), "toolIds": [*tools, TOOL_ID]}
    return wanted


class Setup:
    """Compares every setting with what monkeyNG needs, and changes it unless only checking."""

    def __init__(self, *, apply: bool) -> None:
        self.apply = apply
        self.changes: list[str] = []
        self.warnings: list[str] = []
        self.restart = False  # the running server keeps code and the model list in memory

    async def run(self, model: str) -> None:
        """Go through everything once."""
        from open_webui.models.users import Users

        owner = await Users.get_super_admin_user()
        if owner is None:
            raise InsideError("There is no administrator account yet. Add one first: add-user EMAIL NAME --admin")
        await self._config()
        await self._tool(owner.id)
        await self._filter(owner.id)
        await self._model(model, None, owner.id)
        await self._model(ANALYST_ID, model, owner.id)
        await self._examples(owner.id)
        self._check_ollama(model)

    async def _config(self) -> None:
        from open_webui.models.config import Config

        keys = (*CONFIG, "ui.banners", "user.permissions", "rag.embedding_model", *OUTSIDE, *OPENAI)
        current = await Config.get_many(*keys)
        updates = config_updates(current)
        for key, value in updates.items():
            shown = {"ui.banners": "link to the report page", "user.permissions": "members may use and share "
                     "knowledge bases, and use Notes; no web pages, web search, speech, images, code or public sharing"}.get(key, f"{key} = {value}")
            self.changes.append(f"Setting: {shown}")
        self.restart |= any(key.startswith("ollama.") for key in updates)
        if updates and self.apply:
            await Config.upsert(updates)
        self.warnings += outside_warnings(current)
        if current.get("rag.embedding_model") != EMBEDDING:
            self.warnings.append(
                f"The document search model is {current.get('rag.embedding_model')}, not {EMBEDDING}. It was left "
                "alone: changing it makes stored documents unsearchable until they are indexed again."
            )

    async def _tool(self, owner: str) -> None:
        from open_webui.models.access_grants import AccessGrants
        from open_webui.models.tools import ToolForm, ToolMeta, Tools
        from open_webui.utils.plugin import load_tool_module_by_id
        from open_webui.utils.tools import get_tool_specs

        content = (CODE / "monkey_tool.py").read_text(encoding="utf-8")
        current = await Tools.get_tool_by_id(TOOL_ID)
        if current is None or current.content != content:
            self.changes.append(f"Chat tool: {'updated' if current else 'installed'}")
            self.restart = True
            if self.apply:
                module, manifest, _ = await load_tool_module_by_id(TOOL_ID, content=content)
                specs = get_tool_specs(module)
                if current is None:
                    meta = ToolMeta(description=manifest.get("description"), manifest=manifest)
                    form = ToolForm(
                        id=TOOL_ID, name="Monkey Corpus Suite", content=content, meta=meta, access_grants=[PUBLIC]
                    )
                    await Tools.insert_new_tool(owner, form, specs, module=module)
                else:
                    update = {"content": content, "specs": specs,
                              "meta": {**current.meta.model_dump(), "manifest": manifest}}
                    await Tools.update_tool_by_id(TOOL_ID, update, user_id=current.user_id, module=module)
        held = [grant.model_dump() for grant in current.access_grants] if current else [PUBLIC]
        if len(wanted := grants_with_public(held)) != len(held):
            self.changes.append("Chat tool: every member can use it")
            if self.apply:
                await AccessGrants.set_access_grants("tool", TOOL_ID, wanted)

    async def _filter(self, owner: str) -> None:
        from open_webui.models.functions import FunctionForm, FunctionMeta, Functions
        from open_webui.utils.plugin import load_function_module_by_id

        content = (CODE / "queue_filter.py").read_text(encoding="utf-8")
        current = await Functions.get_function_by_id(FILTER_ID)
        if current is None or current.content != content:
            self.changes.append(f"Analysis Running message: {'updated' if current else 'installed'}")
            self.restart = True
            if self.apply:
                module, kind, manifest, _ = await load_function_module_by_id(FILTER_ID, content=content)
                meta = FunctionMeta(description=manifest.get("description"), manifest=manifest, toggle=False)
                if current is None:
                    form = FunctionForm(id=FILTER_ID, name="Monkey Queue", content=content, meta=meta)
                    await Functions.insert_new_function(owner, kind, form, module=module)
                else:
                    update = {"content": content, "type": kind, "meta": meta.model_dump()}
                    await Functions.update_function_by_id(FILTER_ID, update, user_id=current.user_id, module=module)
        if current is None or not (current.is_active and current.is_global):
            self.changes.append("Analysis Running message: on for every chat")
            if self.apply:
                state = {"is_active": True, "is_global": True}
                await Functions.update_function_by_id(FILTER_ID, state, user_id=owner)

    async def _model(self, model_id: str, base: str | None, owner: str) -> None:
        from open_webui.models.models import ModelForm, Models

        found = await Models.get_model_by_id(model_id)
        current = found.model_dump() if found else None
        wanted = wanted_model(current, model_id, base)
        held = len((current or {}).get("access_grants") or [])
        same = current is not None and len(wanted["access_grants"]) == held
        if same and current is not None:
            same = all(wanted[key] == current[key] for key in ("base_model_id", "is_active", "meta", "params"))
        if same:
            return
        self.changes.append(f"Model {wanted['name']}: {'settings and access' if current else 'added'}")
        self.restart = True
        if self.apply:
            form = ModelForm(**wanted)
            if current is None:
                await Models.insert_new_model(form, owner)
            else:
                await Models.update_model_by_id(model_id, form)

    async def _examples(self, owner: str) -> None:
        """Add the made-up interviews as a collection that everyone can read and search."""
        from open_webui.models.access_grants import AccessGrants
        from open_webui.models.knowledge import KnowledgeForm, Knowledges

        bases = await Knowledges.get_knowledge_bases()
        found = next((base for base in bases if (base.name, base.description) == (EXAMPLES_NAME, EXAMPLES_ABOUT)), None)
        held = {file.filename for file in await Knowledges.get_files_by_id(found.id)} if found else set()
        missing = [path for path in sorted(EXAMPLES.glob("Interview_*.md")) if path.name not in held]
        grants = [grant.model_dump() for grant in found.access_grants] if found else []
        shared = grants_with_public(grants)
        if found and not missing and len(shared) == len(grants):
            return
        self.changes.append(f"Knowledge base: {EXAMPLES_NAME}, for everyone to read")
        self.restart = True  # the running server does not see search entries added by this process
        if not self.apply:
            return
        if found is None:
            form = KnowledgeForm(name=EXAMPLES_NAME, description=EXAMPLES_ABOUT, access_grants=shared)
            found = await Knowledges.insert_new_knowledge(owner, form)
            if found is None:
                raise InsideError("The example collection could not be added.")
        else:
            await AccessGrants.set_access_grants("knowledge", found.id, shared)
        if missing:
            await _add_files(found.id, missing, owner)

    def _check_ollama(self, model: str) -> None:
        try:
            with urllib.request.urlopen(f"{GATEWAY}/api/tags", timeout=20) as answer:
                names = {item.get("model") for item in json.loads(answer.read()).get("models", [])}
        except (OSError, ValueError):
            self.warnings.append("Ollama could not be reached through the gateway.")
            return
        if model not in names:
            self.warnings.append(f"Ollama does not have {model}. In PowerShell: ollama pull {model}")


async def _add_files(knowledge_id: str, paths: list[Path], owner: str) -> None:
    """Store files, index them for search, and put them in a collection, as an upload in the browser does."""
    from open_webui.internal.db import get_async_db_context
    from open_webui.models.config import Config
    from open_webui.models.files import FileForm, Files
    from open_webui.models.knowledge import Knowledges
    from open_webui.models.users import Users
    from open_webui.routers.retrieval import ProcessFileForm, get_ef, process_file
    from open_webui.storage.provider import Storage
    from starlette.requests import Request  # type: ignore[import-not-found]

    user = await Users.get_user_by_id(owner)
    model = get_ef("", (await Config.get_many("rag.embedding_model"))["rag.embedding_model"])
    if model is None:
        raise InsideError("The document search model could not be loaded, so the examples were not added.")
    app = SimpleNamespace(state=SimpleNamespace(ef=model))
    request = Request({"type": "http", "method": "POST", "path": "/", "query_string": b"", "headers": [], "app": app})
    for path in paths:
        file_id = str(uuid.uuid4())
        with path.open("rb") as handle:
            content, stored = Storage.upload_file(handle, f"{file_id}_{path.name}", {})
        meta = {"name": path.name, "content_type": "text/markdown", "size": len(content)}
        await Files.insert_new_file(owner, FileForm(id=file_id, filename=path.name, path=stored, meta=meta))
        for collection in (None, knowledge_id):
            async with get_async_db_context(None) as db:
                form = ProcessFileForm(file_id=file_id, collection_name=collection)
                await process_file(request, form, user=user, db=db)
        await Knowledges.add_file_to_knowledge_by_id(knowledge_id, file_id, owner)


async def _find(email: str) -> Any:
    from open_webui.models.users import Users

    user = await Users.get_user_by_email(email.lower())
    if user is None:
        raise InsideError(f"There is no account for {email}.")
    return user


async def _hash(password: str) -> str:
    from open_webui.utils.auth import get_password_hash, validate_password

    if len(password) < 10:
        raise InsideError("The password must have at least 10 characters.")
    try:
        validate_password(password)
    except Exception as exc:  # Open WebUI raises plain exceptions here
        raise InsideError(str(exc)) from exc
    return str(await get_password_hash(password))


async def list_users() -> Json:
    """Return every account."""
    from open_webui.models.users import Users

    users = (await Users.get_users())["users"]
    return {"users": [{key: getattr(user, key) for key in ("name", "email", "role", "last_active_at")}
                      for user in users]}


async def add_user(email: str, name: str, role: str, password: str) -> Json:
    """Create an account that can sign in at once."""
    from open_webui.models.auths import Auths
    from open_webui.models.config import Config
    from open_webui.models.users import Users
    from open_webui.utils.groups import apply_default_group_assignment
    from open_webui.utils.misc import validate_email_format

    if not validate_email_format(email.lower()):
        raise InsideError(f"{email} is not an email address.")
    if await Users.get_user_by_email(email.lower()):
        raise InsideError(f"There is already an account for {email}.")
    user = await Auths.insert_new_auth(email.lower(), await _hash(password), name, role=role)
    await apply_default_group_assignment(await Config.get("ui.default_group_id"), user.id)
    return {}


async def set_password(email: str, password: str) -> Json:
    """Give an account a new password and end its sessions."""
    from open_webui.models.auths import Auths

    user = await _find(email)
    if not await Auths.update_user_password_by_id(user.id, await _hash(password)):
        raise InsideError(f"The password of {email} could not be changed.")
    return {}


async def set_role(email: str, role: str) -> Json:
    """Make an account a member or an administrator, or block it."""
    from open_webui.models.users import Users

    user = await _find(email)
    admins = [item for item in (await Users.get_users())["users"] if item.role == "admin"]
    if role != "admin" and [item.id for item in admins] == [user.id]:
        raise InsideError("This is the only administrator account; make another one first.")
    await Users.update_user_role_by_id(user.id, role)
    return {}


async def _answer(request: Json) -> Json:
    action = request.pop("action")
    if action == "setup":
        setup = Setup(apply=request["apply"])
        await setup.run(request["model"])
        return {"changes": setup.changes, "warnings": setup.warnings, "restart": setup.restart}
    actions: dict[str, Any] = {
        "users": list_users, "add": add_user, "password": set_password, "role": set_role
    }
    return dict(await actions[action](**request))


def main() -> int:
    """Read one request from standard input and print the answer as the last line."""
    request = json.loads(sys.stdin.read())
    try:
        answer = asyncio.run(_answer(request))
    except InsideError as exc:
        answer = {"error": str(exc)}
    sys.stdout.flush()
    print("\n" + json.dumps(answer), flush=True)
    os._exit(0)  # Open WebUI's libraries may leave threads running


if __name__ == "__main__":
    raise SystemExit(main())
