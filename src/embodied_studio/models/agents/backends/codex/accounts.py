"""ChatGPT sign-in for Codex connections, one private state directory per connection.

Sign-in, status, sign-out and model listing run through a short-lived
``codex app-server`` that performs no inference. Only public authorization
fields are relayed; tokens stay in the connection's private state directory.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

SIGN_IN_PROVIDER = "chatgpt"
# Control servers run only for ChatGPT connections and need a model and an effort to start. They never
# run a turn, so neither is a registry choice.
_CONTROL_MODEL, _CONTROL_EFFORT = "gpt-5", "medium"


async def require_chatgpt_account(server):
    """Refuse a control server whose ChatGPT connection is not signed in."""
    account = await server.request("account/read", {"refreshToken": False})
    if (account.get("account") or {}).get("type") != "chatgpt":
        raise ValueError("Sign in to the selected ChatGPT connection on this host first")


def codex_home():
    """This host's own Codex home: ``CODEX_HOME``, else ``~/.codex``."""
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


def existing_login():
    """A Codex ChatGPT sign-in on this host that the user may import, or None.

    The file is inspected only for its sign-in mode; nothing from it is returned.
    """
    path = codex_home() / "auth.json"
    if path.is_symlink() or not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    tokens = value.get("tokens") if isinstance(value, dict) else None
    if (
        not isinstance(tokens, dict)
        or not tokens.get("refresh_token")
        or value.get("auth_mode") not in (None, "chatgpt")
    ):
        return None
    return {"backend": "codex", "kind": "chatgpt-sign-in", "path": str(path)}


def invalidate_catalog(store, identity):
    path = store.home(identity, "codex") / "models_cache.json"
    if path.is_symlink():
        raise ValueError("Model cache must stay inside its connection directory")
    path.unlink(missing_ok=True)


def import_login(store, identity, *, label=None):
    """Copy the local sign-in into one connection's private state; the caller has the user's confirmation."""
    found = existing_login()
    if found is None:
        raise ValueError("No Codex ChatGPT sign-in was found on this host")
    if not (store.root / identity / "connection.json").is_file():
        store.create(identity, label or "ChatGPT", SIGN_IN_PROVIDER)
    value = store.get(identity)
    if value["provider"] != SIGN_IN_PROVIDER:
        raise ValueError("Import a ChatGPT sign-in into a ChatGPT account connection")
    target = store.home(identity, "codex") / "auth.json"
    if target.is_symlink():
        raise ValueError("Account state must not contain symlinks")
    temporary = target.with_name(".auth.json.import")
    temporary.unlink(missing_ok=True)
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(Path(found["path"]).read_bytes())
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    store.set_enabled(identity, True)
    invalidate_catalog(store, identity)
    return {**store.get(identity), "state": "imported", "verified": False}


class CodexAccounts:
    """Account operations for connections whose sign-in Codex owns."""

    def __init__(self, executable, store):
        self.executable, self.store = executable, store
        self.active = {}

    async def server(self, identity):
        from embodied_studio.models.agents.backends.codex.app_server import AppServer
        from embodied_studio.models.agents.backends.codex.launch import app_server_settings

        if self.executable is None:
            raise ValueError("Configure the agent runtime executable before using account connections")
        value = self.store.get(identity)
        workspace = self.store.directory() / identity / "control"
        workspace.mkdir(parents=True, mode=0o700, exist_ok=True)
        command, environment, upstream = app_server_settings(
            self.executable,
            workspace,
            connection=identity,
            provider=value["provider"],
            store=self.store,
            model=_CONTROL_MODEL,
            effort=_CONTROL_EFFORT,
        )
        return await AppServer(command, workspace, environment=environment, upstream=upstream).__aenter__()

    async def stop(self, identity):
        entry = self.active.pop(identity, None)
        if entry:
            await entry["server"].close()

    async def _wait_login(self, identity, entry):
        try:
            while self.active.get(identity) is entry:
                event = await entry["server"].next_event(timeout=900)
                if event.get("method") == "account/login/completed":
                    entry["state"] = "connected" if event["params"].get("success") else "failed"
                    return
        except Exception:
            entry["state"] = "expired"
        finally:
            await entry["server"].close()
            if entry["state"] == "connected":
                invalidate_catalog(self.store, identity)

    async def login(self, identity, method):
        if method not in ("device", "browser"):
            raise ValueError("Choose device or browser login")
        self.store.set_enabled(identity, True)
        entry = self.active.get(identity)
        if entry and entry["state"] == "pending":
            return {**entry["response"], "state": "pending"}
        await self.stop(identity)
        server = await self.server(identity)
        try:
            response = await server.request(
                "account/login/start",
                {
                    "type": "chatgptDeviceCode" if method == "device" else "chatgpt",
                },
            )
        except BaseException:
            await server.close()
            raise
        # Allowlist public authorization fields; never relay auth tokens.
        response = {
            k: response[k] for k in ("type", "authUrl", "verificationUrl", "userCode", "loginId") if k in response
        }
        entry = {"server": server, "response": response, "state": "pending"}
        self.active[identity] = entry
        asyncio.create_task(self._wait_login(identity, entry))
        return {**response, "state": "pending"}

    async def cancel(self, identity):
        entry = self.active.get(identity)
        pending = bool(entry and entry["state"] == "pending")
        if pending:
            await entry["server"].request("account/login/cancel", {"loginId": entry["response"]["loginId"]})
        await self.stop(identity)
        if pending:
            return {"state": "cancelled"}
        # A sign-in belongs to the process that started it; a waiting login command stops with Ctrl+C.
        return {"state": "not_pending", "detail": "No sign-in is pending for this connection in this process"}

    async def sign_out(self, identity):
        await self.stop(identity)
        server = await self.server(identity)
        try:
            await server.request("account/logout", {})
        finally:
            await server.close()
        invalidate_catalog(self.store, identity)
        return {"state": "signed_out"}

    async def status(self, identity):
        server = await self.server(identity)
        try:
            response = await server.request("account/read", {"refreshToken": False})
        finally:
            await server.close()
        account = response.get("account") or {}
        connected = account.get("type") == "chatgpt"
        pending = self.active.get(identity, {}).get("state")
        # A previous successful login cannot override the current auth read.
        state = "connected" if connected else (pending if pending in ("pending", "failed", "expired") else "signed_out")
        return {
            "state": state,
            "email": account.get("email") if connected else None,
            "plan": account.get("planType") if connected else None,
            "verified": False,
        }

    async def models(self, identity):
        from embodied_studio.models.agents.backends.codex.catalog import read_models

        server = await self.server(identity)
        try:
            await require_chatgpt_account(server)
            return await read_models(server)
        finally:
            await server.close()

    async def close(self):
        for identity in list(self.active):
            await self.stop(identity)
