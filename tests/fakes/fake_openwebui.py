"""A small in-memory Open WebUI: accounts, knowledge bases and files behind the real URLs."""

from __future__ import annotations

from typing import Any

from aiohttp import web


class FakeOpenWebUI:
    """Serves the Open WebUI endpoints the report service uses. Ann's login is "tok-ann"."""

    def __init__(self) -> None:
        self.users: dict[str, dict[str, str]] = {
            f"{name}@x.test": {"id": f"id-{name}", "name": name.title(), "role": role}
            for name, role in (("ann", "user"), ("bob", "user"), ("root", "admin"))
        }
        self.readers: dict[str, set[str]] = {"kb1": {"ann", "root"}, "kb2": {"bob", "root"}}
        self.names: dict[str, str] = {"kb1": "Interviews", "kb2": "Survey"}
        self.files: dict[str, list[dict[str, Any]]] = {
            "kb1": [{"id": "f1", "filename": "a.docx", "text": "Battery warranty complaints rose."}],
            "kb2": [{"id": "f2", "filename": "b.md", "text": "Customers were angry."}],
        }
        self.original: bytes | None = b"ORIGINAL"
        self.tokens_seen: list[str] = []
        self.notes: dict[str, dict[str, Any]] = {}  # each note with its "owner"
        self.notes_status = 200  # any other value makes every notes request fail with it
        self.lose_notes = False  # answer "created" without an id
        self.app = web.Application()
        add = self.app.router.add_route
        add("GET", "/api/v1/auths/", self._me)
        add("GET", "/api/v1/knowledge/", self._knowledge)
        add("GET", "/api/v1/knowledge/{id}/files", self._kb_files)
        add("GET", "/api/v1/files/{id}", self._file)
        add("GET", "/api/v1/files/{id}/content", self._content)
        add("POST", "/api/v1/notes/create", self._create_note)
        add("GET", "/api/v1/notes/{id}", self._note)

    def _who(self, request: web.Request) -> str:
        token = request.headers.get("Authorization", "").removeprefix("Bearer ")
        self.tokens_seen.append(token)
        name = token.removeprefix("tok-")
        if f"{name}@x.test" not in self.users:
            raise web.HTTPUnauthorized
        return name

    async def _me(self, request: web.Request) -> web.Response:
        name = self._who(request)
        email = f"{name}@x.test"
        response = web.json_response({**self.users[email], "email": email})
        response.set_cookie("token", f"tok-{name}")
        return response

    @staticmethod
    def _page(request: web.Request, items: list[dict[str, Any]]) -> web.Response:
        page = int(request.query.get("page", "1"))  # one item per page, to exercise paging
        return web.json_response({"items": items[page - 1 : page], "total": len(items)})

    async def _knowledge(self, request: web.Request) -> web.Response:
        name = self._who(request)
        readable = [k for k, readers in self.readers.items() if name in readers]
        return self._page(request, [{"id": k, "name": self.names[k]} for k in readable])

    async def _kb_files(self, request: web.Request) -> web.Response:
        name, kb = self._who(request), request.match_info["id"]
        if name not in self.readers[kb]:
            raise web.HTTPNotFound
        files = [{"id": f["id"], "filename": f["filename"]} for f in self.files[kb]]
        return self._page(request, files)

    def _find(self, request: web.Request) -> dict[str, Any]:
        self._who(request)
        return next(
            f for files in self.files.values() for f in files if f["id"] == request.match_info["id"]
        )

    async def _file(self, request: web.Request) -> web.Response:
        found = self._find(request)
        return web.json_response(
            {"filename": found["filename"], "data": {"content": found["text"]}}
        )

    async def _content(self, request: web.Request) -> web.Response:
        self._find(request)
        if self.original is None:
            raise web.HTTPNotFound
        return web.Response(body=self.original)

    async def _create_note(self, request: web.Request) -> web.Response:
        name = self._who(request)
        if self.notes_status != 200:
            return web.Response(status=self.notes_status)
        if self.lose_notes:
            return web.json_response({"id": None})
        note_id = f"n{len(self.notes) + 1}"
        self.notes[note_id] = {**(await request.json()), "owner": name}
        return web.json_response({"id": note_id})

    async def _note(self, request: web.Request) -> web.Response:
        name = self._who(request)
        if self.notes_status != 200:
            return web.Response(status=self.notes_status)
        note = self.notes.get(request.match_info["id"])
        if note is None:
            raise web.HTTPNotFound
        if note["owner"] != name:
            raise web.HTTPForbidden
        return web.json_response({"id": request.match_info["id"]})


__all__ = ["FakeOpenWebUI"]
