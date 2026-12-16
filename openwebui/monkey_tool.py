"""
title: Monkey Corpus Suite
author: Johnny Chen
version: 3.0.0
license: PolyForm-Noncommercial-1.0.0
description: Starts bilingual EN/ZH corpus analyses and reports as background jobs.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Literal
from urllib.parse import urlsplit

import aiohttp
from pydantic import BaseModel, Field

EventEmitter = Callable[[dict[str, Any]], Awaitable[None]]
Analysis = Literal[
    "quick",
    "interview",
    "market",
    "summaries",
    "themes",
    "topics",
    "codebook",
    "axial",
    "categories",
    "interpretation",
    "sentiment",
    "stance",
    "quotes",
    "personas",
    "timeline",
    "entities",
    "comparison",
]

_NO_LOGIN = "Open WebUI did not pass your login to the tool. Reload the page, sign in again, and retry."


class _Refused(Exception):
    """The request cannot be carried out; the message is for the user."""


def _login_token(request: Any) -> str:
    """Return the signed-in user's token from an Open WebUI request, or "" if there is none."""
    if request is None:
        return ""
    header = str(request.headers.get("Authorization") or "")
    if header[:7].lower() == "bearer " and header[7:].strip():
        return header[7:].strip()
    cookies = getattr(request, "cookies", None) or {}
    return str(cookies.get("token") or "").strip()


def _page_link(request: Any) -> str:
    """Return the report page's address on the host the user came in on."""
    host, scheme = "localhost", "https"
    if request is not None:
        scheme = str(request.headers.get("x-forwarded-proto") or "http").split(",")[0].strip()
        raw = str(request.headers.get("host") or "")
        parsed = urlsplit("//" + raw).hostname if raw else None
        if parsed:
            host = parsed
    return f"{scheme}://{host}:3100/#reports"


def _attached(files: list[dict[str, Any]] | None) -> tuple[list[str], list[str]]:
    """Return the ids of the knowledge bases and of the single files attached to the chat."""
    bases: list[str] = []
    singles: list[str] = []
    for item in files or []:
        file_value = item.get("file")
        inner: dict[str, Any] = file_value if isinstance(file_value, dict) else {}
        item_id = item.get("id") or inner.get("id")
        if not item_id:
            continue
        if item.get("type") == "collection":
            if item_id not in bases:
                bases.append(item_id)
        elif item.get("type") == "file" and item_id not in singles:
            singles.append(item_id)
    return bases, singles


class Tools:
    """Open WebUI tool that hands analyses to the report service, with the user's own login."""

    class Valves(BaseModel):
        """Where the report service is."""

        REPORTS_URL: str = Field(default="http://monkey-reports:8090")

    def __init__(self) -> None:
        """Initialize the tool's valves."""
        self.valves = self.Valves()

    async def start_analysis(
        self,
        analysis: Analysis,
        research_question: str = "",
        topic: str = "",
        terms: list[str] | None = None,
        knowledge_base: str = "",
        compare_with: str = "",
        __files__: list[dict[str, Any]] | None = None,
        __request__: Any = None,
        __event_emitter__: EventEmitter | None = None,
    ) -> str:
        """Start a whole-corpus analysis or report as a background job.

        Use it only when the user asks for an analysis or a report. To answer a question about what the
        documents say, search the knowledge base instead. The result is not returned here: it appears
        on the Monkey Reports page and in the user's Notes. Never guess what it will say.

        Reports: quick (themes and tone), interview (full interview study), market (market research).
        Single analyses: summaries (summary and themes per document), themes (keyword network),
        topics (topic map), codebook, axial (groups of codes), categories (sort into given categories),
        interpretation, sentiment, stance, quotes, personas, timeline, entities, comparison.

        :param analysis: Which analysis or report to run.
        :param research_question: Required for interview, codebook and interpretation; ask the user for it.
        :param topic: What the quotes should be about (optional).
        :param terms: Categories (required for categories), or the aspects for sentiment, names for stance, types for entities.
        :param knowledge_base: Name of the knowledge base; leave empty to use what is attached to the chat.
        :param compare_with: Name of the second knowledge base, for comparison.
        :return: The job number, its place in the queue and the link to the report page.
        """
        async def show(text: str) -> None:
            if __event_emitter__ is not None:
                await __event_emitter__({"type": "status", "data": {"description": text, "done": True}})

        try:
            token = _login_token(__request__)
            if not token:
                raise _Refused(_NO_LOGIN)
            bases, singles = _attached(__files__)
            if knowledge_base:
                wanted = [knowledge_base] + ([compare_with] if compare_with else [])
                bases = await self._find(wanted, token)
                singles = []
            elif compare_with and bases:
                bases = [bases[0]] + await self._find([compare_with], token)
                singles = []
            if not bases and not singles:
                entries = await self._call("GET", "knowledge", token)
                names = [str(entry.get("name")) for entry in (entries or []) if isinstance(entry, dict)]
                usable = ", ".join(names) if names else "none yet; they must create one first"
                raise _Refused(
                    f"No documents were chosen. Ask the user which knowledge base to use. "
                    f"They can use: {usable}."
                )
            job = await self._call(
                "POST",
                "jobs",
                token,
                body={
                    "preset": analysis,
                    "knowledge_ids": bases,
                    "file_ids": singles,
                    "research_question": research_question,
                    "topic": topic,
                    "terms": terms or [],
                },
            )
            place = f"position {job['position']} in the queue" if job.get("position") else "starting now"
            await show(f"{job['job']} submitted: {job['title']}, {place}")
            link = _page_link(__request__)
            return (
                f"{job['job']} ({job['title']}, {job.get('knowledge_base') or 'chat files'}) "
                f"was submitted: {place}. Tell the user only the job number, its place in the queue and "
                f"this link, where the result will appear: [Open Monkey Reports]({link}). A job that uses "
                "the GPU starts after a minute without chat activity, and chat messages wait while it runs. "
                "The finished report is also added to the user's Notes."
            )
        except _Refused as exc:
            await show("The analysis was not started")
            return f"Error: {exc}"

    async def _find(self, names: list[str], token: str) -> list[str]:
        """Return the ids of the user's knowledge bases with these names (or ids)."""
        entries = await self._call("GET", "knowledge", token)
        bases = [entry for entry in (entries or []) if isinstance(entry, dict)]
        usable = ", ".join(str(base.get("name")) for base in bases) or "none yet"
        found: list[str] = []
        for name in names:
            matches = [
                str(base["id"])
                for base in bases
                if str(base.get("id")) == name or str(base.get("name", "")).lower() == name.lower()
            ]
            if not matches:
                raise _Refused(f"There is no knowledge base named '{name}'. The user can use: {usable}.")
            if len(matches) > 1:
                raise _Refused(f"There is more than one knowledge base named '{name}'. The user can use: {usable}.")
            if matches[0] not in found:
                found.append(matches[0])
        return found

    async def _call(self, method: str, path: str, token: str, body: Any = None) -> Any:
        """Call the report service as the signed-in user and return its JSON answer."""
        url = f"{self.valves.REPORTS_URL.rstrip('/')}/api/{path}"
        headers = {"X-Monkey-Request": "1", "Cookie": f"token={token}"}
        try:
            async with (
                aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300, connect=5)) as session,
                session.request(method, url, json=body, headers=headers) as answer,
            ):
                if answer.status >= 400:
                    raise _Refused(await answer.text())
                return await answer.json()
        except (aiohttp.ClientError, TimeoutError):
            raise _Refused("The report service cannot be reached. Try again later.") from None
