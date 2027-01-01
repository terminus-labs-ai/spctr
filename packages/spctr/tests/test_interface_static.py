"""spctr-182 — the phone PWA served by spctr-serve (AC7, FR-7).

Case table rows AC7-r1..r3. Static, machine-checkable proofs only: the
shell loads unauthenticated, every asset it references resolves under
/app/ with 200, an unknown asset path is a 404, and the served HTML/JS
carries the stream view, chat input, interrupt control and localStorage
persistence of the token and session key. The phone-in-hand feel is
Diego's live check (spctr-183), not this layer.

Fakes stand at the TurnRunner / session seam; no services or credentials.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
from spctr.interface.agent_adapter import RuntimeTurnRunner
from spctr.interface.config import ServeConfig
from spctr.interface.server import create_app

_STATIC_DIR = (
    Path(__file__).parent.parent / "src" / "spctr" / "interface" / "static"
)


class GateSession:
    """Minimal fake session; the static layer never drives a turn."""

    def __init__(self) -> None:
        self.frame_id = "openai-default"


def _app(token: str = "test-token"):
    def factory(frame_id: str):
        session = GateSession()
        session.frame_id = frame_id
        return session

    return create_app(
        ServeConfig(token=token),
        session_factory=factory,
        runner=RuntimeTurnRunner(),
    )


async def _get(client: TestClient, path: str, **kwargs: Any):
    return await client.get(path, **kwargs)


# ---------------------------------------------------------------------------
# AC7-r1 — the shell loads without auth; every referenced asset resolves
# ---------------------------------------------------------------------------


async def test_ac7_r1_shell_loads_unauthenticated_and_assets_resolve():
    """GET /app/ without auth returns 200 HTML; every asset the shell
    references (script, stylesheet, manifest) resolves under /app/ with
    200, also without auth."""
    async with TestClient(TestServer(_app())) as client:
        response = await _get(client, "/app/")
        assert response.status == 200
        assert response.content_type == "text/html"
        html = await response.text()

        # The shell references its assets with root-absolute /app/ URLs.
        refs = re.findall(r'(?:src|href)="(/app/[^"]+)"', html)
        assert refs, "shell must reference its assets under /app/"
        assert "/app/app.js" in refs
        assert "/app/styles.css" in refs
        assert "/app/manifest.webmanifest" in refs
        for ref in refs:
            asset = await _get(client, ref)
            assert asset.status == 200, f"{ref} did not resolve"
            await asset.read()


async def test_ac7_r1_shell_loads_when_no_token_configured():
    """The unauthenticated shell does not depend on endpoint auth: with an
    empty configured token the API fails closed but /app/ still serves."""
    async with TestClient(TestServer(_app(token=""))) as client:
        shell = await _get(client, "/app/")
        assert shell.status == 200
        api = await _get(client, "/v1/sessions/default/stream")
        assert api.status == 401


# ---------------------------------------------------------------------------
# AC7-r2 — the shell's HTML/JS carries the required controls and persistence
# ---------------------------------------------------------------------------


async def test_ac7_r2_shell_exposes_stream_view_chat_input_and_interrupt():
    """The served HTML contains a stream view, a chat input and an
    interrupt control (AC7-r2)."""
    async with TestClient(TestServer(_app())) as client:
        html = await (await _get(client, "/app/")).text()
    # Stream view region.
    assert re.search(r'id="stream-view"', html)
    # Chat input inside a form with a send control.
    assert re.search(r'<form[^>]*id="chat-form"', html)
    assert re.search(r'id="chat-input"', html)
    assert re.search(r'id="send"', html)
    # Interrupt control, initially disabled until a turn is running.
    assert re.search(r'id="interrupt"', html)
    assert re.search(r'<button[^>]*id="interrupt"[^>]*disabled', html)


async def test_ac7_r2_js_persists_token_and_session_key_in_local_storage():
    """The served JS reads the token and session key from localStorage on
    load and writes them on save, under distinct keys (AC7-r2)."""
    async with TestClient(TestServer(_app())) as client:
        js = await (await _get(client, "/app/app.js")).text()

    # Distinct storage keys for the two persisted values.
    token_key = re.search(r'const TOKEN_KEY = "([^"]+)"', js)
    session_key = re.search(r'const SESSION_KEY = "([^"]+)"', js)
    assert token_key and session_key
    assert token_key.group(1) != session_key.group(1)

    # Read on load, written on save.
    assert re.search(
        r'localStorage\.getItem\(TOKEN_KEY\)', js
    ), "token is not read from localStorage on load"
    assert re.search(
        r'localStorage\.getItem\(SESSION_KEY\)', js
    ), "session key is not read from localStorage on load"
    assert re.search(
        r'localStorage\.setItem\(TOKEN_KEY, token\)', js
    ), "token is not written to localStorage on save"
    assert re.search(
        r'localStorage\.setItem\(SESSION_KEY, sessionKey\)', js
    ), "session key is not written to localStorage on save"

    # A settings form appears when credentials are missing, and the app
    # talks to the same-origin API with the bearer token and session id.
    assert re.search(r"settings", js)
    assert '"/v1/chat/completions"' in js
    assert '"X-Session-Id": sessionKey' in js
    assert '"/interrupt"' in js or re.search(r'\+ "/interrupt"', js)
    assert "Authorization" in js and "Bearer" in js
    # Event types of the live stream view: text, thinking, tool activity.
    for event_type in ("text_delta", "thinking", "tool_start", "tool_result"):
        assert f'"{event_type}"' in js or f"'{event_type}'" in js


async def test_ac7_r2_static_assets_exist_on_disk():
    """The declared static assets exist in the package (sanity check that
    the served files and the on-disk files are the same set)."""
    for name in ("index.html", "app.js", "styles.css", "manifest.webmanifest"):
        assert (_STATIC_DIR / name).is_file(), f"missing static asset {name}"


# ---------------------------------------------------------------------------
# AC7-r3 — unknown asset paths are a 404
# ---------------------------------------------------------------------------


async def test_ac7_r3_unknown_asset_path_is_404():
    """GET /app/does-not-exist.js returns 404 (AC7-r3)."""
    async with TestClient(TestServer(_app())) as client:
        response = await _get(client, "/app/does-not-exist.js")
        assert response.status == 404
