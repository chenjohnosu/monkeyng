"""Open WebUI calls of the report service, always made with the signed-in user's own login."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

import aiohttp

from monkey_core.models import ParsedDocument
from monkey_core.parser import parse_text
from monkey_core.provenance_bundle import OriginalFile
from webapp.jobs import LimitError, Limits

__all__ = [
    "Account",
    "KnowledgeBase",
    "OpenWebUIClient",
    "OpenWebUIError",
    "SignInError",
    "load_documents",
]

_INDEX_FILE = "documents.json"


class OpenWebUIError(Exception):
    """Open WebUI refused or failed a request; the message is shown to the user."""


class SignInError(OpenWebUIError):
    """The login was refused, has expired, or may not use this page."""


@dataclass(frozen=True)
class Account:
    """A signed-in Open WebUI user and their login token."""

    user_id: str
    name: str
    email: str
    is_admin: bool
    token: str


@dataclass(frozen=True)
class KnowledgeBase:
    """A knowledge base the user can read."""

    id: str
    name: str


def _account(payload: Any, token: str) -> Account:
    role = payload.get("role")
    if role not in ("user", "admin"):
        raise SignInError("This account is not active yet. Ask an administrator to approve it.")
    name = payload.get("name") or payload.get("email") or payload.get("id") or ""
    return Account(
        user_id=str(payload.get("id") or ""),
        name=str(name),
        email=str(payload.get("email") or ""),
        is_admin=role == "admin",
        token=token,
    )


class OpenWebUIClient:
    """Looks up users and copies the documents of a knowledge base they can read."""

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._session: aiohttp.ClientSession | None = None

    def _session_or_new(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=120),
                # No cookie jar: a login cookie set by Open WebUI must not leak between users.
                cookie_jar=aiohttp.DummyCookieJar(),
            )
        return self._session

    async def aclose(self) -> None:
        """Close the HTTP session if one was opened (idempotent)."""
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def _request(
        self, method: str, path: str, what: str, *, token: str = "", body: Any = None
    ) -> tuple[int, bytes]:
        session = self._session_or_new()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            async with session.request(
                method, f"{self._base_url}/api/v1/{path}", headers=headers, json=body
            ) as response:
                return response.status, await response.read()
        except (aiohttp.ClientError, TimeoutError):
            raise OpenWebUIError(f"{what}: could not reach Open WebUI.") from None

    async def _get_json(self, path: str, what: str, token: str) -> dict[str, Any]:
        status, raw = await self._request("GET", path, what, token=token)
        if status == 401:
            raise SignInError(
                "Your Open WebUI login has expired. Sign in to Open WebUI, then reload this page."
            )
        if status != 200:
            raise OpenWebUIError(f"{what}: Open WebUI answered with HTTP {status}.")
        payload = json.loads(raw.decode("utf-8"))
        return payload if isinstance(payload, dict) else {}

    async def check(self, token: str) -> Account:
        """Return the account behind a login token; raise SignInError if it is no longer valid."""
        payload = await self._get_json("auths/", "Sign-in", token)
        return _account(payload, token)

    async def knowledge_bases(self, token: str) -> list[KnowledgeBase]:
        """List the knowledge bases the user can read."""
        items = await self._all_items("knowledge/", "Knowledge base list", token)
        return [
            KnowledgeBase(id=str(item.get("id") or ""), name=str(item.get("name") or ""))
            for item in items
        ]

    async def create_note(self, title: str, markdown: str, token: str) -> str:
        """Create a note that only the user can see; return its id."""
        status, raw = await self._request(
            "POST",
            "notes/create",
            "Note",
            token=token,
            body={"title": title, "data": {"content": {"md": markdown}}, "access_grants": []},
        )
        if status != 200:
            raise OpenWebUIError(f"Note: Open WebUI answered with HTTP {status}.")
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict) or not payload.get("id"):
            raise OpenWebUIError("Note: Open WebUI did not create the note.")
        return str(payload["id"])

    async def note_exists(self, note_id: str, token: str) -> bool:
        """Return False only if Open WebUI says the note does not exist; raise if it is unsure."""
        status, _ = await self._request(
            "GET", f"notes/{quote(note_id, safe='')}", "Note", token=token
        )
        if status == 200:
            return True
        if status == 404:
            return False
        raise OpenWebUIError(f"Note: Open WebUI answered with HTTP {status}.")

    async def _all_items(self, path: str, what: str, token: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        page = 1
        while True:
            payload = await self._get_json(f"{path}?page={page}", what, token)
            batch = payload.get("items")
            if not isinstance(batch, list):
                batch = []
            items.extend(entry for entry in batch if isinstance(entry, dict))
            total = payload.get("total")
            if not batch or (isinstance(total, int) and len(items) >= total):
                return items
            page += 1

    async def file_ids(self, kb: KnowledgeBase, token: str) -> list[str]:
        """Return the ids of a knowledge base's files."""
        entries = await self._all_items(
            f"knowledge/{quote(kb.id, safe='')}/files", "Knowledge base files", token
        )
        if not entries:
            raise OpenWebUIError(f"The knowledge base '{kb.name}' has no documents.")
        return [str(entry.get("id") or "") for entry in entries]

    async def copy_documents(
        self, files: Sequence[tuple[str, str]], token: str, target: Path, limits: Limits
    ) -> tuple[int, int]:
        """Copy the text and original of each (group, file id) into target; return (documents, characters)."""
        if len(files) > limits.max_documents:
            raise LimitError(
                f"You chose {len(files)} documents; a report can use at most {limits.max_documents}."
            )
        target.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        characters = 0
        for number, (group, file_id) in enumerate(files, start=1):
            meta = await self._get_json(f"files/{quote(file_id, safe='')}", "Document", token)
            name = str(meta.get("filename") or "")
            data = meta.get("data")
            text = data.get("content") if isinstance(data, dict) else None
            if not text:
                raise OpenWebUIError(
                    f"Open WebUI has no extracted text for '{name}'. "
                    "Wait for processing to finish, or upload the file again."
                )
            characters += len(text)
            if characters > limits.max_characters:
                raise LimitError(
                    f"These documents have more than {limits.max_characters:,} characters "
                    "of text, the most a report can use."
                )
            label = f"{number:03d}"
            (target / f"{label}.txt").write_bytes(text.encode("utf-8"))
            original = await self._copy_original(file_id, name, number, token, target)
            records.append(
                {"name": name, "text": f"{label}.txt", "original": original, "group": group}
            )
        (target / _INDEX_FILE).write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return (len(files), characters)

    async def _copy_original(
        self, file_id: str, name: str, number: int, token: str, target: Path
    ) -> str | None:
        """Save the uploaded file; return its name in target, or None if Open WebUI no longer has it."""
        status, data = await self._request(
            "GET", f"files/{quote(file_id, safe='')}/content", f"Original of '{name}'", token=token
        )
        if status == 404:
            return None
        if status != 200:
            raise OpenWebUIError(f"Original of '{name}': Open WebUI answered with HTTP {status}.")
        suffix = re.sub(r"[^A-Za-z0-9.]", "", PurePosixPath(name).suffix)
        stored = f"{number:03d}.original{suffix}"
        (target / stored).write_bytes(data)
        return stored


def load_documents(
    folder: Path,
) -> tuple[list[ParsedDocument], dict[str, OriginalFile], tuple[str, ...]]:
    """Read back what copy_documents saved: documents, originals by doc_id, each document's group."""
    records = json.loads((folder / _INDEX_FILE).read_text(encoding="utf-8"))
    docs: list[ParsedDocument] = []
    originals: dict[str, OriginalFile] = {}
    for record in records:
        text = (folder / str(record["text"])).read_bytes().decode("utf-8")
        doc = parse_text(text, file_name=str(record.get("name") or ""))
        docs.append(doc)
        original = record.get("original")
        if original is not None:
            originals[doc.doc_id] = OriginalFile(
                str(record.get("name") or ""), (folder / str(original)).read_bytes()
            )
    groups = tuple(str(record.get("group") or "") for record in records)
    return docs, originals, groups
