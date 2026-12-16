"""Who is using the report page: the Open WebUI login their browser already has."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from webapp.openwebui_api import Account, OpenWebUIClient, SignInError

__all__ = ["LOGIN_COOKIE", "SignedInAccounts"]

# set by Open WebUI; browsers send it to every port of the same host
LOGIN_COOKIE = "token"


@dataclass(frozen=True)
class _Checked:
    account: Account
    at: float


class SignedInAccounts:
    """Looks up the account behind an Open WebUI login and remembers it for a few minutes."""

    def __init__(
        self,
        webui: OpenWebUIClient,
        *,
        recheck_s: float = 300,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._webui = webui
        self._recheck_s = recheck_s
        self._clock = clock
        self._checked: dict[str, _Checked] = {}

    async def account(self, token: str) -> Account:
        """Return the login's account; raise SignInError if there is no valid login."""
        if not token:
            raise SignInError("Sign in to Open WebUI, then reload this page.")
        now = self._clock()
        stale = [key for key, entry in self._checked.items() if now - entry.at >= self._recheck_s]
        for key in stale:
            del self._checked[key]
        entry = self._checked.get(token)
        if entry is None:
            entry = _Checked(account=await self._webui.check(token), at=now)
            self._checked[token] = entry
        return entry.account
