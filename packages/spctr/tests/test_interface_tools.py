"""Interface media tools — discord_send_file / zulip_upload_file (spctr-39)
and discord_send (spctr-68).

Covers spctr-39's AC subset (spec agent-self-knowledge FR 6):

- AC3 — a Discord turn advertises ``discord_send_file`` through the normal
  tool registry (a repl turn exposes no Discord tool), and the tool
  delivers the file — with its optional comment — to the channel/thread
  the request came from.
- AC4 — a Zulip turn advertises ``zulip_upload_file``, which uploads
  through the real client's user-upload endpoint and returns the hosted
  URL; other interfaces expose no Zulip tool.

Covers spctr-68's AC subset (the bead contract's own case table):

- AC1 — ``discord_send`` advertises through the normal tool registry only
  while a Discord turn runs, with the minimal 4-key schema, and appears in
  no other interface's tool list.
- AC2 — an explicit ``channel_id`` + ``content`` posts text via the
  adapter's ``try_send_message`` and returns a success string containing
  the message ID; a missing target, or both targets at once, is an error
  string with no adapter call.
- AC3 — a file send goes through the adapter's ``send_image`` with
  ``content`` as the caption; a relative path or a missing file is
  rejected before any send.
- AC4 — ``thread_name`` resolves case-insensitively among the bot's
  accessible threads and posts there; an unknown name (or a name that only
  matches a non-thread text channel) is an error naming the requested
  name, with no send anywhere.
- AC5 — a send the adapter cannot complete (403 / unresolvable channel)
  returns an error string naming the channel; no exception escapes.
- AC6 — every successful send logs the audit line
  ``discord_send: actor=%s target=%s`` at INFO (actor from the turn's run
  context, ``unknown`` when unavailable) plus the message ID, and the
  audit line never carries message text or file contents.

External network I/O is mocked at the boundary: the Discord adapter is a
double (it owns the real discord.py client), and Zulip's HTTP server is a
real loopback aiohttp app — the only substituted seam on that side. The
refcounted turn registration is exercised against a real ToolRegistry,
and the tool callables run against the REAL owner interfaces.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from aiohttp import web

from spctr.core import RunContext, RunMode
from spctr.interfaces.discord.adapter import DiscordBotAdapter
from spctr.interfaces.discord.config import DiscordConfig
from spctr.interfaces.discord.interface import (
  DiscordInterface,
  _turn_origin_channel,
)
from spctr.interfaces.interface_tools import (
  get_guidance_section,
  get_interface_tool,
  register_interface_tools,
  unregister_interface_tools,
)
from spctr.interfaces.zulip.client import (
  ZulipClient,
  ZulipCredentials,
  ZulipConfig as ClientZulipConfig,
)
from spctr.interfaces.zulip.interface import ZulipInterface
from spctr.session_identity import current_interface
from spctr.tools.registry import ToolRegistry

# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------


def _registry_agent() -> SimpleNamespace:
    """An agent double carrying a real ToolRegistry — the advertised-tools
    surface the turn registration drives."""
    return SimpleNamespace(
        registry=ToolRegistry(),
        run_context=None,
        create_session=lambda frame_id: MagicMock(),
    )


def _discord_interface() -> tuple[DiscordInterface, MagicMock]:
    """DiscordInterface with a mock adapter (spc-1176 test idiom)."""
    interface = DiscordInterface(config=DiscordConfig())
    adapter = MagicMock()
    adapter.send_message = AsyncMock(return_value=MagicMock(id=888))
    adapter.edit_message = AsyncMock()
    adapter.send_image = AsyncMock(return_value=MagicMock(id=999))
    adapter.try_send_message = AsyncMock(
        return_value=(MagicMock(id=777), None)
    )
    adapter.resolve_thread_by_name = AsyncMock(return_value=None)
    typing = MagicMock()
    typing.__aenter__ = AsyncMock()
    typing.__aexit__ = AsyncMock(return_value=None)
    adapter.channel_typing = MagicMock(return_value=typing)
    interface._adapter = adapter
    return interface, adapter


class FakeZulipClient:
    """The spc-124 reply-path double (test_zulip_handoff idiom)."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.updated: list[tuple[int, str]] = []

    async def send_message(self, **kwargs: Any) -> int:
        self.sent.append(kwargs)
        return len(self.sent)

    async def update_message(self, message_id: int, content: str) -> None:
        self.updated.append((message_id, content))


class _RecordingSession:
    """Session double that snapshots the advertised tools mid-turn."""

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry
        self.names_during_turn: list[str] | None = None

    async def stream_message(self, prompt: str):  # noqa: ANN202
        self.names_during_turn = list(self._registry.list_names())
        return
        yield  # pragma: no cover — makes this an async generator


class _UploadServer:
    """Loopback Zulip origin answering only POST /api/v1/user_uploads.

    Records the wire (multipart parts) so the upload is asserted against
    what the client actually sent, not against a client-shaped fake.
    """

    def __init__(self) -> None:
        self.parts: list[dict[str, Any]] = []
        self.status = 200
        self.payload: dict[str, Any] = {
            "result": "success",
            "msg": "",
            "uri": "/user_uploads/1/bz2encoded/report.pdf",
        }
        self._runner: web.AppRunner | None = None
        self.origin = ""

    async def __aenter__(self) -> "_UploadServer":
        app = web.Application()
        app.router.add_post("/api/v1/user_uploads", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # noqa: SLF001 — test probe
        self.origin = f"http://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def _handle(self, request: web.Request) -> web.Response:
        reader = await request.multipart()
        while part := await reader.next():
            self.parts.append(
                {
                    "field": part.name or "",
                    "filename": part.filename or "",
                    "body": await part.read(),
                }
            )
        return web.json_response(self.payload, status=self.status)


def _zulip_upload_interface(origin: str) -> ZulipInterface:
    """ZulipInterface wired to the loopback origin through a REAL client."""
    interface = ZulipInterface(
        ClientZulipConfig(zuliprc="unused", api_url=origin,
                          edit_stream_interval=1.0)
    )
    credentials = ZulipCredentials(
        email="miranda-bot@zulip.example",
        api_key="synthetic-key-for-tests-0000",
        site=origin,
    )
    interface._client = ZulipClient(
        credentials=credentials,
        config=ClientZulipConfig(zuliprc="unused", api_url=origin),
    )
    interface._agent = _registry_agent()
    return interface


def _thread(name: str, thread_id: int) -> Any:
    """A discord.py Thread double (spec'd mock — the resolver's isinstance
    check against discord.Thread must pass for it)."""
    thread = MagicMock(spec=discord.Thread)
    thread.name = name
    thread.id = thread_id
    return thread


def _text_channel(name: str, channel_id: int) -> Any:
    """A discord.py TextChannel double — a non-thread channel sharing a
    thread's name must never resolve as a thread target."""
    channel = MagicMock(spec=discord.TextChannel)
    channel.name = name
    channel.id = channel_id
    return channel


def _adapter_with_guilds(*channels: Any) -> DiscordBotAdapter:
    """A REAL DiscordBotAdapter whose bot cache holds one guild whose
    channel list is *channels* — the thread resolver runs against the real
    adapter, not a stand-in shaped to the interface's expectations."""
    adapter = DiscordBotAdapter(config=DiscordConfig())
    guild = MagicMock()
    guild.text_channels = list(channels)
    adapter._bot = MagicMock(guilds=[guild])
    return adapter


# ---------------------------------------------------------------------------
# spctr-39 — AC3-r1: a Discord turn advertises discord_send_file
# ---------------------------------------------------------------------------


async def test_discord_turn_advertises_discord_send_file() -> None:
    """AC3-r1: during the turn the schema is advertised through the normal
    tool registry; when the turn ends it is gone again."""
    interface, _adapter = _discord_interface()
    agent = _registry_agent()
    interface._agent = agent
    registry = agent.registry
    captured: dict[str, list[str]] = {}

    async def _drive(*args: Any, **kwargs: Any) -> tuple[list[str], None]:
        captured["names"] = registry.list_names()
        captured["definitions"] = [
            d.name for d in registry.to_sr2_definitions()
        ]
        return ["Hello!"], None

    with patch.object(interface, "_drive_agent_stream", side_effect=_drive):
        await interface._process_through_agent("hi", 12345, None)

    # Trigger-6 amendment: a Discord turn advertises BOTH Discord tools.
    assert set(captured["names"]) == {"discord_send_file", "discord_send"}
    assert len(captured["names"]) == 2
    assert "discord_send_file" in captured["definitions"]
    assert "discord_send_file" not in registry.list_names()


async def test_discord_turn_without_registry_still_runs() -> None:
    """A test-double agent without a registry must not break the turn."""
    interface, _adapter = _discord_interface()
    interface._agent = SimpleNamespace(  # no registry attribute at all
        run_context=None, create_session=lambda frame_id: MagicMock()
    )

    with patch.object(
        interface, "_drive_agent_stream", new=AsyncMock(return_value=(["ok"], None))
    ):
        await interface._process_through_agent("hi", 12345, None)


async def test_interface_without_media_capability_registers_nothing() -> None:
    """AC3-r2 / AC4-r2: repl/tui/single_shot have no contract, so a turn
    registration there is a no-op — no Discord tool, no Zulip tool."""
    for interface_name in ("repl", "tui", "single_shot", None):
        assert get_interface_tool(interface_name) is None

    registry = ToolRegistry()
    for interface_name in ("repl", "tui", "single_shot"):
        token = register_interface_tools(registry, interface_name, object())
        assert token is None
    assert registry.list_names() == []


def test_guidance_and_availability_name_the_same_tools() -> None:
    """Availability rides the same interface identity the guidance reads:
    a section names its interface's tool and no other interface's."""
    discord_section = get_guidance_section("discord")
    assert discord_section is not None
    assert "discord_send_file" in discord_section
    assert "discord_send_file(" in discord_section
    assert "zulip_upload_file" not in discord_section

    zulip_section = get_guidance_section("zulip")
    assert zulip_section is not None
    assert "zulip_upload_file" in zulip_section
    assert "discord_send_file" not in zulip_section

    assert get_guidance_section("repl") is None


# ---------------------------------------------------------------------------
# The current_interface gate (same ContextVar as the resolver's guidance)
# ---------------------------------------------------------------------------


async def test_tool_callable_refuses_outside_its_interface_turn() -> None:
    """A callable reached on a turn of another interface refuses instead of
    acting — availability and instructions cannot disagree."""
    interface, adapter = _discord_interface()
    contract = get_interface_tool("discord")
    assert contract is not None
    callable_ = contract.bound(interface)

    token = current_interface.set("repl")
    try:
        result = await callable_(path="/tmp/x.png")
    finally:
        current_interface.reset(token)

    assert "only available on discord turns" in result
    adapter.send_image.assert_not_awaited()


async def test_current_interface_tool_tracks_the_contextvar() -> None:
    token = current_interface.set("discord")
    try:
        tool = get_interface_tool(current_interface.get())
        assert tool is not None
        # Primary contract for FR 7 delivery instructions is unchanged.
        assert tool.name == "discord_send_file"
        # Trigger-6 amendment: the plural Discord contract set (through the
        # registration surface, not a new accessor) holds both tools.
        registry = ToolRegistry()
        owner = _discord_interface()[0]
        discord_token = register_interface_tools(registry, "discord", owner)
        assert discord_token is not None
        try:
            assert set(registry.list_names()) == {
                "discord_send_file", "discord_send"
            }
        finally:
            unregister_interface_tools(discord_token)
    finally:
        current_interface.reset(token)
    assert get_interface_tool(current_interface.get()) is None


# ---------------------------------------------------------------------------
# spctr-39 — AC3-r3: discord_send_file delivers to the origin channel
# ---------------------------------------------------------------------------


async def test_discord_send_file_delivers_file_and_comment_to_origin(
    tmp_path,
) -> None:
    """AC3-r3: path + comment → the file attachment lands in the origin
    channel, with the comment riding the send."""
    interface, adapter = _discord_interface()
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF-1.4 fake")

    origin_token = _turn_origin_channel.set(12345)
    iface_token = current_interface.set("discord")
    try:
        result = await interface.discord_send_file(str(report), "here you go")
    finally:
        current_interface.reset(iface_token)
        _turn_origin_channel.reset(origin_token)

    adapter.send_image.assert_awaited_once_with(12345, report, "here you go")
    assert "report.pdf" in result
    assert "12345" in result


async def test_discord_send_file_without_comment_sends_empty_caption(
    tmp_path,
) -> None:
    interface, adapter = _discord_interface()
    image = tmp_path / "sprite.png"
    image.write_bytes(b"\x89PNG")

    origin_token = _turn_origin_channel.set(7)
    iface_token = current_interface.set("discord")
    try:
        result = await interface.discord_send_file(str(image))
    finally:
        current_interface.reset(iface_token)
        _turn_origin_channel.reset(origin_token)

    adapter.send_image.assert_awaited_once_with(7, image, "")
    assert "sprite.png" in result
    assert "7" in result


async def test_discord_send_file_without_origin_channel_does_not_send() -> None:
    interface, adapter = _discord_interface()
    iface_token = current_interface.set("discord")
    try:
        result = await interface.discord_send_file("/tmp/never-written.png")
    finally:
        current_interface.reset(iface_token)

    assert result.startswith("Error:")
    adapter.send_image.assert_not_awaited()


async def test_discord_send_file_missing_file_errors_without_send(
    tmp_path,
) -> None:
    interface, adapter = _discord_interface()
    missing = tmp_path / "gone.png"

    origin_token = _turn_origin_channel.set(12345)
    iface_token = current_interface.set("discord")
    try:
        result = await interface.discord_send_file(str(missing))
    finally:
        current_interface.reset(iface_token)
        _turn_origin_channel.reset(origin_token)

    assert str(missing) in result
    assert result.startswith("Error:")
    adapter.send_image.assert_not_awaited()


async def test_discord_turn_carries_its_own_origin_channel(tmp_path) -> None:
    """The turn wiring — not the caller — names the origin: the tool call
    made during a real turn lands in the request's channel (spec FR 8)."""
    interface, adapter = _discord_interface()
    interface._agent = _registry_agent()
    report = tmp_path / "turn-file.pdf"
    report.write_bytes(b"%PDF-1.4 fake")
    results: list[str] = []

    async def _drive(*args: Any, **kwargs: Any) -> tuple[list[str], None]:
        results.append(await interface.discord_send_file(str(report)))
        return ["done"], None

    with patch.object(interface, "_drive_agent_stream", side_effect=_drive):
        await interface._process_through_agent("attach that", 4242, None)

    adapter.send_image.assert_awaited_once_with(4242, report, "")
    assert "turn-file.pdf" in results[0]
    assert "4242" in results[0]


async def test_discord_send_file_failure_reports_error(tmp_path) -> None:
    """A send the adapter refused surfaces as an error string, not a
    confirmation — and never as an exception."""
    interface, adapter = _discord_interface()
    adapter.send_image = AsyncMock(return_value=None)
    report = tmp_path / "nope.pdf"
    report.write_bytes(b"%PDF-1.4 fake")

    origin_token = _turn_origin_channel.set(12345)
    iface_token = current_interface.set("discord")
    try:
        result = await interface.discord_send_file(str(report), "c")
    finally:
        current_interface.reset(iface_token)
        _turn_origin_channel.reset(origin_token)

    assert result.startswith("Error:")
    assert "nope.pdf" in result


# ---------------------------------------------------------------------------
# spctr-39 — AC4-r1: a Zulip turn advertises zulip_upload_file; the call
# returns a hosted URL through the REAL client and a loopback server
# ---------------------------------------------------------------------------


async def test_zulip_turn_advertises_zulip_upload_file() -> None:
    """AC4-r1 (advertised): during the turn the schema is in the registry;
    when the turn ends it is gone."""
    interface = ZulipInterface(
        ClientZulipConfig(zuliprc="unused", api_url="https://z.example",
                          edit_stream_interval=1.0)
    )
    interface._client = FakeZulipClient()
    agent = _registry_agent()
    agent.config = SimpleNamespace(agent=SimpleNamespace(name="miranda"))
    interface._agent = agent
    registry = agent.registry
    session = _RecordingSession(registry)

    await interface._run_turn(
        session, 2, "Build",
        {"id": 1, "type": "stream", "stream_id": 2, "subject": "Build",
         "sender_id": 8, "content": "hello"},
        interface._config,
    )

    assert session.names_during_turn == ["zulip_upload_file"]
    assert "zulip_upload_file" not in registry.list_names()


async def test_zulip_upload_file_returns_hosted_url(tmp_path) -> None:
    """AC4-r1 (returns URL): the upload goes through the real client to the
    user-upload endpoint; the tool returns the origin-hosted URL."""
    server_file = tmp_path / "report.pdf"
    server_file.write_bytes(b"%PDF-1.4 fake")

    async with _UploadServer() as server:
        interface = _zulip_upload_interface(server.origin)

        token = current_interface.set("zulip")
        try:
            result = await interface.zulip_upload_file(str(server_file))
        finally:
            current_interface.reset(token)

        await interface._client.aclose()

    assert result == f"{server.origin}/user_uploads/1/bz2encoded/report.pdf"
    assert [p["field"] for p in server.parts] == ["filename"]
    assert [p["filename"] for p in server.parts] == ["report.pdf"]
    assert [p["body"] for p in server.parts] == [b"%PDF-1.4 fake"]


async def test_zulip_upload_file_missing_file_errors_without_upload(
    tmp_path,
) -> None:
    interface = _zulip_upload_interface("http://127.0.0.1:1")
    token = current_interface.set("zulip")
    try:
        result = await interface.zulip_upload_file(str(tmp_path / "gone.pdf"))
    finally:
        current_interface.reset(token)
    await interface._client.aclose()

    assert result.startswith("Error: no file at")


async def test_zulip_upload_file_server_failure_is_an_error_string(
    tmp_path,
) -> None:
    """A server rejection surfaces as the fixed error string — the tool
    result never carries the response body (the client names only its
    method and path)."""
    server_file = tmp_path / "report.pdf"
    server_file.write_bytes(b"%PDF-1.4 fake")

    async with _UploadServer() as server:
        server.status = 403
        server.payload = {
            "result": "error",
            "code": "UNAUTHORIZED_FILE_OPERATION",
            "msg": "server-chosen detail that must not leak",
        }
        interface = _zulip_upload_interface(server.origin)

        token = current_interface.set("zulip")
        try:
            result = await interface.zulip_upload_file(str(server_file))
        finally:
            current_interface.reset(token)

        await interface._client.aclose()

    assert result.startswith("Error:")
    assert "server-chosen detail" not in result
    assert "UNAUTHORIZED" not in result


async def test_zulip_upload_file_malformed_uri_answer_is_an_error(
    tmp_path,
) -> None:
    """A success body without a usable ``uri`` raises in the client (never
    fabricates a URL) and the tool reports the fixed failure."""
    server_file = tmp_path / "report.pdf"
    server_file.write_bytes(b"%PDF-1.4 fake")

    async with _UploadServer() as server:
        server.payload = {"result": "success", "msg": ""}
        interface = _zulip_upload_interface(server.origin)

        token = current_interface.set("zulip")
        try:
            result = await interface.zulip_upload_file(str(server_file))
        finally:
            current_interface.reset(token)

        await interface._client.aclose()

    assert result == "Error: the Zulip upload failed; try again later."


# ---------------------------------------------------------------------------
# spctr-39 — turn-scope registration mechanics (refcounted, real registry)
# ---------------------------------------------------------------------------


async def test_overlapping_turns_share_one_registration() -> None:
    """Overlapping turns of one interface share the registry entry; it
    leaves the registry only when the LAST turn ends — a turn that
    outlives another never loses its tool mid-flight."""
    registry = ToolRegistry()
    owner = _discord_interface()[0]

    first = register_interface_tools(registry, "discord", owner)
    # Trigger-6 amendment: both Discord tools while registered.
    assert set(registry.list_names()) == {"discord_send_file", "discord_send"}
    assert len(registry.list_names()) == 2

    second = register_interface_tools(registry, "discord", owner)
    assert set(registry.list_names()) == {"discord_send_file", "discord_send"}
    assert len(registry.list_names()) == 2

    unregister_interface_tools(first)
    # Overlapping turns keep EACH tool until its last turn ends.
    assert set(registry.list_names()) == {"discord_send_file", "discord_send"}
    assert len(registry.list_names()) == 2

    unregister_interface_tools(second)
    assert registry.list_names() == []


async def test_registration_after_turn_reuses_the_registry_cleanly() -> None:
    """A later turn registers again (fresh callable, same contract)."""
    registry = ToolRegistry()
    interface, _adapter = _discord_interface()

    token = register_interface_tools(registry, "discord", interface)
    assert "discord_send_file" in registry.list_names()
    unregister_interface_tools(token)
    assert registry.list_names() == []

    token = register_interface_tools(registry, "discord", interface)
    assert "discord_send_file" in registry.list_names()
    unregister_interface_tools(token)
    assert registry.list_names() == []


async def test_overlapping_registration_never_blocks_the_loop() -> None:
    """Two concurrent turns registering and tearing down do not deadlock
    or corrupt the registry — the refcount is plain dict arithmetic."""
    registry = ToolRegistry()
    interface, _adapter = _discord_interface()

    async def _turn() -> None:
        token = register_interface_tools(registry, "discord", interface)
        await asyncio.sleep(0)
        unregister_interface_tools(token)

    await asyncio.gather(_turn(), _turn(), _turn())
    assert registry.list_names() == []


# ---------------------------------------------------------------------------
# spctr-68 — AC1-r1/r2: discord_send turn-scoped advertisement
# ---------------------------------------------------------------------------


async def test_discord_turn_advertises_discord_send() -> None:
    """AC1-r1: during a Discord turn ``discord_send`` is advertised through
    the normal tool registry with the minimal schema {channel_id,
    thread_name, content, file_path}; when the turn ends it is gone."""
    interface, _adapter = _discord_interface()
    agent = _registry_agent()
    interface._agent = agent
    registry = agent.registry
    captured: dict[str, Any] = {}

    async def _drive(*args: Any, **kwargs: Any) -> tuple[list[str], None]:
        captured["names"] = registry.list_names()
        captured["definitions"] = {
            d.name: d.input_schema for d in registry.to_sr2_definitions()
        }
        return ["Hello!"], None

    with patch.object(interface, "_drive_agent_stream", side_effect=_drive):
        await interface._process_through_agent("hi", 12345, None)

    assert "discord_send" in captured["names"]
    schema = captured["definitions"]["discord_send"]
    assert set(schema["properties"]) == {
        "channel_id", "thread_name", "content", "file_path"
    }
    assert "discord_send" not in registry.list_names()


def test_discord_send_is_not_advertised_on_other_interfaces() -> None:
    """AC1-r2: a repl turn advertises no ``discord_send`` — the tool is
    Discord-turn-scoped only. The Discord contract (once registered)
    carries interface='discord', so registering tools for repl/tui/
    single_shot adds nothing to the registry, even alongside a live
    Discord registration."""
    interface, _adapter = _discord_interface()
    registry = ToolRegistry()

    # A live Discord turn registration — the contract must exist for this
    # to be meaningful (fails pre-implementation: no discord_send contract).
    discord_token = register_interface_tools(registry, "discord", interface)
    assert discord_token is not None
    assert "discord_send" in registry.list_names()

    # Registering for any other interface is a no-op — discord_send is not
    # advertised there and the Discord registration is untouched.
    for interface_name in ("repl", "tui", "single_shot", None):
        token = register_interface_tools(registry, interface_name, object())
        assert token is None
        assert "discord_send" in registry.list_names()

    unregister_interface_tools(discord_token)
    assert registry.list_names() == []


# ---------------------------------------------------------------------------
# spctr-68 — AC2: text send to an explicit channel
# ---------------------------------------------------------------------------


async def test_discord_send_posts_text_to_explicit_channel() -> None:
    """AC2-r1 / AC2-r4: channel_id=123, content='hi' → the adapter's
    try_send_message(123, 'hi') posts the text and the success string
    contains the sent message's ID."""
    interface, adapter = _discord_interface()
    adapter.try_send_message = AsyncMock(
        return_value=(MagicMock(id=4242), None)
    )

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(channel_id=123, content="hi")
    finally:
        current_interface.reset(token)

    adapter.try_send_message.assert_awaited_once_with(123, "hi")
    adapter.send_image.assert_not_awaited()
    assert "4242" in result


async def test_discord_send_without_target_is_an_error() -> None:
    """AC2-r2: neither channel_id nor thread_name → a clear error string,
    no adapter call (no channel discovery — the target is explicit)."""
    interface, adapter = _discord_interface()

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(content="hi")
    finally:
        current_interface.reset(token)

    assert result.startswith("Error:")
    adapter.try_send_message.assert_not_awaited()
    adapter.send_image.assert_not_awaited()
    adapter.resolve_thread_by_name.assert_not_awaited()


async def test_discord_send_with_both_targets_is_an_error() -> None:
    """AC2-r3: both channel_id and thread_name → a clear error string
    (mutually exclusive), no adapter call."""
    interface, adapter = _discord_interface()

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(
            channel_id=123, thread_name="df-asset-1", content="hi"
        )
    finally:
        current_interface.reset(token)

    assert result.startswith("Error:")
    adapter.try_send_message.assert_not_awaited()
    adapter.send_image.assert_not_awaited()
    adapter.resolve_thread_by_name.assert_not_awaited()


# ---------------------------------------------------------------------------
# spctr-68 — AC3: file send to an explicit channel
# ---------------------------------------------------------------------------


async def test_discord_send_file_to_explicit_channel(tmp_path) -> None:
    """AC3-r1: channel_id=123, file_path=/abs/a.png → the adapter's
    send_image(123, path, '') posts the file with an empty caption."""
    interface, adapter = _discord_interface()
    adapter.send_image = AsyncMock(return_value=MagicMock(id=5150))
    image = tmp_path / "a.png"
    image.write_bytes(b"\x89PNG")

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(
            channel_id=123, file_path=str(image)
        )
    finally:
        current_interface.reset(token)

    adapter.send_image.assert_awaited_once_with(123, image, "")
    adapter.try_send_message.assert_not_awaited()
    assert "5150" in result


async def test_discord_send_file_with_content_caption(tmp_path) -> None:
    """AC3-r2: file_path + content='caption' → send_image(123, path,
    'caption') — the content rides as the caption."""
    interface, adapter = _discord_interface()
    adapter.send_image = AsyncMock(return_value=MagicMock(id=5151))
    image = tmp_path / "a.png"
    image.write_bytes(b"\x89PNG")

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(
            channel_id=123, file_path=str(image), content="caption"
        )
    finally:
        current_interface.reset(token)

    adapter.send_image.assert_awaited_once_with(123, image, "caption")
    assert "5151" in result


async def test_discord_send_file_relative_path_rejected(tmp_path) -> None:
    """AC3-r3: a relative file_path is rejected with a clear error naming
    the absolute-path requirement, before any send."""
    interface, adapter = _discord_interface()
    (tmp_path / "a.png").write_bytes(b"\x89PNG")

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(
            channel_id=123, file_path="relative/a.png"
        )
    finally:
        current_interface.reset(token)

    assert result.startswith("Error:")
    assert "absolute" in result.lower()
    adapter.send_image.assert_not_awaited()
    adapter.try_send_message.assert_not_awaited()


async def test_discord_send_file_missing_file_rejected(tmp_path) -> None:
    """AC3-r4: file_path=/no/such/file → an error naming the path, no
    adapter call."""
    interface, adapter = _discord_interface()
    missing = tmp_path / "no" / "such" / "file.png"

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(
            channel_id=123, file_path=str(missing)
        )
    finally:
        current_interface.reset(token)

    assert result.startswith("Error:")
    assert str(missing) in result
    adapter.send_image.assert_not_awaited()
    adapter.try_send_message.assert_not_awaited()


# ---------------------------------------------------------------------------
# spctr-68 — AC4: thread_name resolution
# ---------------------------------------------------------------------------


async def test_discord_send_resolves_thread_by_name() -> None:
    """AC4-r1: thread_name='df-asset-1' matching an accessible thread →
    the resolved thread ID is the target and the success string contains
    the message ID. The resolution runs through the REAL adapter helper
    against a bot cache holding the thread (case-insensitive match)."""
    interface, adapter = _discord_interface()
    real = _adapter_with_guilds(_thread("DF-Asset-1", 606))
    adapter.resolve_thread_by_name = real.resolve_thread_by_name
    adapter.try_send_message = AsyncMock(
        return_value=(MagicMock(id=6060), None)
    )

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(
            thread_name="df-asset-1", content="preview"
        )
    finally:
        current_interface.reset(token)

    adapter.try_send_message.assert_awaited_once_with(606, "preview")
    assert "6060" in result


async def test_discord_send_unknown_thread_name_is_an_error() -> None:
    """AC4-r2: thread_name='nope' with no match → a clear error naming
    'nope', no send anywhere."""
    interface, adapter = _discord_interface()
    real = _adapter_with_guilds(_thread("df-asset-1", 606))
    adapter.resolve_thread_by_name = real.resolve_thread_by_name

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(
            thread_name="nope", content="hi"
        )
    finally:
        current_interface.reset(token)

    assert result.startswith("Error:")
    assert "nope" in result
    adapter.try_send_message.assert_not_awaited()
    adapter.send_image.assert_not_awaited()


async def test_discord_send_thread_name_does_not_match_text_channel() -> None:
    """AC4-r3: a name matching only a non-thread text channel does not
    resolve — thread_name resolution matches threads only; the channel is
    not a target of thread_name resolution."""
    interface, adapter = _discord_interface()
    real = _adapter_with_guilds(_text_channel("df-asset-1", 707))
    adapter.resolve_thread_by_name = real.resolve_thread_by_name

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(
            thread_name="df-asset-1", content="hi"
        )
    finally:
        current_interface.reset(token)

    assert result.startswith("Error:")
    assert "df-asset-1" in result
    adapter.try_send_message.assert_not_awaited()
    adapter.send_image.assert_not_awaited()


# ---------------------------------------------------------------------------
# spctr-68 — AC5: adapter failure surfaces as an error string
# ---------------------------------------------------------------------------


async def test_discord_send_adapter_failure_names_the_channel() -> None:
    """AC5-r1: the adapter returns a failure (403 / unresolvable channel)
    for channel 999 → an error string naming channel 999; no exception
    escapes the tool."""
    interface, adapter = _discord_interface()
    adapter.try_send_message = AsyncMock(
        return_value=(None, PermissionError("403 Forbidden"))
    )

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(channel_id=999, content="hi")
    finally:
        current_interface.reset(token)

    assert result.startswith("Error:")
    assert "999" in result


async def test_discord_send_file_adapter_failure_names_the_channel(
    tmp_path,
) -> None:
    """AC5-r1 (file leg): send_image answering None (the adapter's failure
    shape) → an error string naming the channel, no exception."""
    interface, adapter = _discord_interface()
    adapter.send_image = AsyncMock(return_value=None)
    image = tmp_path / "a.png"
    image.write_bytes(b"\x89PNG")

    token = current_interface.set("discord")
    try:
        result = await interface.discord_send(
            channel_id=999, file_path=str(image)
        )
    finally:
        current_interface.reset(token)

    assert result.startswith("Error:")
    assert "999" in result


# ---------------------------------------------------------------------------
# spctr-68 — AC6: audit log on every successful send
# ---------------------------------------------------------------------------


async def test_discord_send_audit_log_names_actor_and_target(
    tmp_path, caplog
) -> None:
    """AC6-r1: a successful send with run-context actor='brokkr' logs
    'discord_send: actor=brokkr target=123' at INFO plus the message ID —
    and the audit line never carries the message text or file contents."""
    interface, adapter = _discord_interface()
    adapter.try_send_message = AsyncMock(
        return_value=(MagicMock(id=4243), None)
    )
    agent = _registry_agent()
    agent.config = SimpleNamespace(agent=SimpleNamespace(name="brokkr"))
    agent.run_context = RunContext(
        interface="discord", mode=RunMode.INTERACTIVE, source="discord:123"
    )
    interface._agent = agent

    with caplog.at_level(
        logging.INFO, logger="spctr.interfaces.discord.interface"
    ):
        token = current_interface.set("discord")
        try:
            result = await interface.discord_send(channel_id=123, content="hi")
        finally:
            current_interface.reset(token)

    assert "4243" in result
    audit = [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.INFO
        and "discord_send: actor=" in r.getMessage()
    ]
    assert len(audit) == 1
    line = audit[0]
    assert "actor=brokkr" in line
    assert "target=123" in line
    assert "4243" in line
    assert "hi" not in line


async def test_discord_send_audit_log_actor_unknown(caplog) -> None:
    """AC6-r2: a successful send with no actor available logs the audit
    line with actor=unknown."""
    interface, adapter = _discord_interface()
    adapter.try_send_message = AsyncMock(
        return_value=(MagicMock(id=4244), None)
    )
    interface._agent = None

    with caplog.at_level(
        logging.INFO, logger="spctr.interfaces.discord.interface"
    ):
        token = current_interface.set("discord")
        try:
            result = await interface.discord_send(channel_id=123, content="hi")
        finally:
            current_interface.reset(token)

    assert "4244" in result
    audit = [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.INFO
        and "discord_send: actor=" in r.getMessage()
    ]
    assert len(audit) == 1
    assert "actor=unknown" in audit[0]
    assert "target=123" in audit[0]


async def test_discord_send_audit_log_file_send_never_carries_contents(
    tmp_path, caplog
) -> None:
    """AC6 (file leg): a successful file send's audit line carries actor,
    target and message ID — never the file path or its contents."""
    interface, adapter = _discord_interface()
    adapter.send_image = AsyncMock(return_value=MagicMock(id=5152))
    agent = _registry_agent()
    agent.config = SimpleNamespace(agent=SimpleNamespace(name="brokkr"))
    agent.run_context = RunContext(
        interface="discord", mode=RunMode.INTERACTIVE, source="discord:123"
    )
    interface._agent = agent
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"\x89PNG-secret-contents")

    with caplog.at_level(
        logging.INFO, logger="spctr.interfaces.discord.interface"
    ):
        token = current_interface.set("discord")
        try:
            result = await interface.discord_send(
                channel_id=123, file_path=str(secret), content="caption text"
            )
        finally:
            current_interface.reset(token)

    assert "5152" in result
    audit = [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.INFO
        and "discord_send: actor=" in r.getMessage()
    ]
    assert len(audit) == 1
    line = audit[0]
    assert "actor=brokkr" in line
    assert "target=123" in line
    assert "5152" in line
    assert str(secret) not in line
    assert "secret-contents" not in line
    assert "caption text" not in line
