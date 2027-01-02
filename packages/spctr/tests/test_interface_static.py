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


def _app(token: str = "test-token", **config: Any):
    def factory(frame_id: str):
        session = GateSession()
        session.frame_id = frame_id
        return session

    return create_app(
        ServeConfig(token=token, **config),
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
# AC7-r4 — a hidden settings section renders nothing
# ---------------------------------------------------------------------------


async def test_ac7_r4_stylesheet_honours_hidden_on_settings_section():
    """AC7-r4: the stylesheet must compute `display: none` for the settings
    section when it carries `hidden`, so the form is not rendered after
    save and reload. `.settings { display: flex; }` overrides the UA
    `[hidden]` rule; a `.settings[hidden] { display: none; }` rule is what
    actually hides it (rendered-visibility truth is P's browser check)."""
    css = (_STATIC_DIR / "styles.css").read_text(encoding="utf-8")

    # The base rule really does set a display value that beats [hidden].
    base = re.search(r"\.settings\s*\{([^}]*)\}", css)
    assert base, "no .settings rule in styles.css"
    assert re.search(r"display\s*:\s*flex\s*;", base.group(1))

    # A more specific .settings[hidden] rule yields display: none.
    hidden = re.search(r"\.settings\[hidden\]\s*\{([^}]*)\}", css)
    assert hidden, "no .settings[hidden] rule: hidden settings would render"
    assert re.search(r"display\s*:\s*none\s*;", hidden.group(1)), (
        ".settings[hidden] must yield display: none"
    )

    # The settings section (and its error line) is declared hidden in the
    # served shell, so it starts hidden and only JS removes the attribute.
    async with TestClient(TestServer(_app())) as client:
        html = await (await _get(client, "/app/")).text()
        css_served = await (await _get(client, "/app/styles.css")).text()
    assert css_served == css
    assert re.search(r'<section[^>]*id="settings"[^>]*class="settings"[^>]*hidden', html), (
        "settings section must carry hidden in the served shell"
    )
    assert re.search(r'id="settings-error"[^>]*class="error"[^>]*hidden', html), (
        "settings-error must start hidden in the served shell"
    )

    # The JS toggle path still shows settings when credentials are missing
    # and hides the section (and the error line) on save.
    js = (_STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert "els.settings.hidden = false;" in js
    assert "els.settings.hidden = true;" in js
    assert "els.settingsError.hidden = !message;" in js


# ---------------------------------------------------------------------------
# AC7-r3 — unknown asset paths are a 404
# ---------------------------------------------------------------------------


async def test_ac7_r3_unknown_asset_path_is_404():
    """GET /app/does-not-exist.js returns 404 (AC7-r3)."""
    async with TestClient(TestServer(_app())) as client:
        response = await _get(client, "/app/does-not-exist.js")
        assert response.status == 404


# ---------------------------------------------------------------------------
# Approved config extension — defaults and custom PWA strings
# ---------------------------------------------------------------------------


async def test_pwa_defaults_render_the_original_shell_and_manifest():
    """Defaults preserve the current text and expose no credentials."""
    async with TestClient(TestServer(_app())) as client:
        html = await (await _get(client, "/app/")).text()
        manifest_response = await _get(client, "/app/manifest.webmanifest")
        manifest = await manifest_response.json()
        config_response = await _get(client, "/app/config.json")
        config_text = await config_response.text()

    assert "<title>spctr remote</title>" in html
    assert "<h1>spctr remote</h1>" in html
    assert '<span id="connection" class="status">offline</span>' in html
    assert '<h2>Connection settings</h2>' in html
    assert 'placeholder="Bearer token"' in html
    assert 'placeholder="default"' in html
    assert ">Save &amp; connect</button>" in html
    assert 'placeholder="Message"' in html
    assert ">Send</button>" in html
    assert ">Stop</button>" in html
    assert "{{" not in html

    assert manifest_response.status == 200
    assert manifest["name"] == "spctr remote"
    assert manifest["short_name"] == "spctr"
    assert manifest["description"] == (
        "Watch and steer a spctr session from your phone."
    )

    assert config_response.status == 200
    public = await config_response.json()
    assert public["pwa_title"] == "spctr remote"
    assert public["pwa_status_live"] == "live"
    assert public["default_session"] == "default"
    assert public["model_name"] == "spctr"
    assert "token" not in public
    assert "test-token" not in config_text


async def test_pwa_custom_config_renders_custom_shell_manifest_and_client_strings():
    """Custom serve: strings reach every delivery surface, including JS."""
    custom = {
        "pwa_title": "Field remote",
        "pwa_heading": "Mission control",
        "pwa_settings_heading": "Phone connection",
        "pwa_token_label": "Secret token",
        "pwa_token_placeholder": "Enter bearer secret",
        "pwa_session_label": "Conversation",
        "pwa_save_label": "Connect phone",
        "pwa_message_placeholder": "Steer the agent",
        "pwa_send_label": "Transmit",
        "pwa_interrupt_label": "Halt turn",
        "pwa_status_offline": "not connected",
        "pwa_status_settings_needed": "credentials required",
        "pwa_status_connecting": "attaching",
        "pwa_status_auth_failed": "token rejected",
        "pwa_status_live": "watching",
        "pwa_status_idle": "ready",
        "pwa_status_disconnected": "stream closed",
        "pwa_prompt_settings": "Configure this phone.",
        "pwa_error_token_required": "Enter a token first.",
        "pwa_error_turn_failed": "the turn stopped",
        "pwa_error_send_failed": "Transmit failed ({status})",
        "pwa_error_send_network": "Transmit network failed",
        "pwa_error_interrupt_network": "Halt network failed",
        "pwa_tool_start_format": "start {name}",
        "pwa_tool_result_format": "result {name}: {summary}",
        "pwa_manifest_name": "Field PWA",
        "pwa_manifest_short_name": "Field",
        "pwa_manifest_description": "A custom phone client.",
        "default_session_id": "field-session",
        "model_name": "field-model",
    }
    async with TestClient(TestServer(_app(**custom))) as client:
        html = await (await _get(client, "/app/")).text()
        manifest = await (await _get(client, "/app/manifest.webmanifest")).json()
        public = await (await _get(client, "/app/config.json")).json()
        js = await (await _get(client, "/app/app.js")).text()

    assert "<title>Field remote</title>" in html
    assert "<h1>Mission control</h1>" in html
    assert "not connected" in html
    assert "<h2>Phone connection</h2>" in html
    assert 'placeholder="Enter bearer secret"' in html
    assert 'placeholder="field-session"' in html
    assert ">Connect phone</button>" in html
    assert 'placeholder="Steer the agent"' in html
    assert ">Transmit</button>" in html
    assert ">Halt turn</button>" in html
    assert "{{" not in html

    assert manifest["name"] == "Field PWA"
    assert manifest["short_name"] == "Field"
    assert manifest["description"] == "A custom phone client."

    for key, value in custom.items():
        if key.startswith("pwa_"):
            assert public[key] == value
    assert public["default_session"] == "field-session"
    assert public["model_name"] == "field-model"
    assert "test-token" not in str(public)

    # The client consumes the delivered strings rather than hardcoding the
    # old user-facing defaults in its event/status/error paths.
    assert 'fetch("/app/config.json"' in js
    assert 'strings["pwa_" + key]' in js
    assert 'id="pwa-config" type="application/json"' in html
    assert '"pwa_title": "Field remote"' in html
    assert "defaultSession = bootConfig.default_session" in js
    assert 'modelName = configured.model_name' in js
    for key in (
        "status_offline", "status_settings_needed", "status_connecting",
        "status_auth_failed", "status_live", "status_idle",
        "status_disconnected", "prompt_settings", "error_token_required",
        "error_turn_failed", "error_send_failed", "error_send_network",
        "error_interrupt_network", "tool_start_format", "tool_result_format",
    ):
        assert f'"{key}"' in js


async def test_pwa_config_strings_are_escaped_without_recursive_substitution():
    """Markup-like configured values stay data in HTML and bootstrap JSON."""
    marker = '{{ pwa_heading }} <script>alert("marker")</script> & value'
    async with TestClient(
        TestServer(_app(pwa_heading=marker, pwa_title=marker))
    ) as client:
        html = await (await _get(client, "/app/")).text()
        public = await (await _get(client, "/app/config.json")).json()

    assert "<title>{{ pwa_heading }} &lt;script&gt;" in html
    assert "<h1>{{ pwa_heading }} &lt;script&gt;" in html
    assert '<script>alert("marker")</script>' not in html
    assert public["pwa_heading"] == marker
    assert "test-token" not in html
