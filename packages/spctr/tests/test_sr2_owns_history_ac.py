"""spctr-47 AC 14-21 — spctr drives history through SR2's public surface.

Every test runs a real Runtime/Session/Agent over a real SR2 + real store;
only the LLM call is faked (the required real-producer seam).
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import patch

import pytest

from sr2.models import Message, TextBlock, ToolResultBlock, ToolUseBlock
from sr2.pipeline.provenance import Entry, EntryOrigin
from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore
from sr2.protocols.llm import CompletionRequest, StreamEvent

from spctr.agent import Agent
from spctr.config import AgentConfig, ModelConfig, SpctrConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_zulip_session_api import ScriptedLLM, _text, _tool_call  # noqa: E402
from test_discord_interface import _make_mock_adapter  # noqa: E402


SYSTEM_MARKER = "SYSMARK"


def _config(provenance_store_path: str = "", name: str = "miranda",
            **kw) -> SpctrConfig:
    return SpctrConfig(
        agent=AgentConfig(name=name),
        models={
            "default": ModelConfig(
                model="test-model", base_url="http://localhost:9999"
            )
        },
        pipeline={
            "layers": [
                {
                    "name": "system",
                    "target": "system",
                    "resolvers": [
                        {"type": "static", "config": {"text": SYSTEM_MARKER}}
                    ],
                },
                {
                    "name": "tools",
                    "target": "tools",
                    "resolvers": [],
                },
                {
                    "name": "conversation",
                    "target": "messages",
                    "resolvers": [{"type": "session"}, {"type": "input"}],
                },
            ]
        },
        provenance_store_path=provenance_store_path,
        memory_store_dsn="",
        **kw,
    )


def _agent(llm: ScriptedLLM, config: SpctrConfig | None = None,
           session_id: str = "miranda-default") -> Agent:
    with patch("spctr.live_llm.LiteLLMCallable", return_value=llm):
        return Agent(config=config or _config(), session_id=session_id)


def _flat_text(request: CompletionRequest) -> str:
    return "\n".join(
        getattr(b, "text", "")
        for m in request.messages for b in m.content
    )


# ---------------------------------------------------------------------------
# AC14 — Session.history is SR2's read-only conversation; tool rounds persist
# ---------------------------------------------------------------------------


async def test_ac14_history_is_readonly_sr2_conversation_and_keeps_tool_rounds():
    """AC14-r1: history returns sr2.conversation() (mutating the returned
    list touches nothing) and turn 3's request carries turn 1's tool
    result through a real Session."""
    llm = ScriptedLLM(
        [_tool_call("tu1", "echo", text="hello")],
        _text("wrapped"),
        _text("two"),
        _text("three"),
    )
    agent = _agent(llm)
    session = agent.create_session("ac14")
    agent.registry.register(
        "echo", "echoes", {"type": "object"}, lambda text="": f"echoed:{text}"
    )

    await session.handle_user_message("echo hello")
    await session.handle_user_message("second")

    view = session.history
    assert view == session.sr2.conversation(), (
        "Session.history must be exactly SR2's conversation view")
    view.clear()
    assert session.sr2.conversation() != [], (
        "clearing the returned list must not reach SR2")

    await session.handle_user_message("third")
    third_request = llm.requests[-1]
    tool_results = [
        b for m in third_request.messages for b in m.content
        if isinstance(b, ToolResultBlock)
    ]
    assert any("echoed:hello" in str(b.content) for b in tool_results), (
        "turn 3's request must carry turn 1's tool_result")


# ---------------------------------------------------------------------------
# AC15 — an SR2 rebuild keeps earlier tool rounds on both store kinds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("store_path", ["", "db"], ids=["in_memory", "sqlite"])
async def test_ac15_sr2_rebuild_keeps_tool_rounds(store_path, tmp_path):
    """AC15-r1: apply_config(rebuild_sr2=True) between turns preserves the
    earlier tool round-trip — on the shared in-memory store and on a
    persistent SQLite store alike."""
    db = str(tmp_path / "prov.db") if store_path == "db" else ""
    llm = ScriptedLLM(
        [_tool_call("tu1", "echo", text="hello")],
        _text("wrapped"),
        _text("continued"),
    )
    agent = _agent(llm, config=_config(provenance_store_path=db))
    if db:
        # The persistent store is connected in initialize(); sessions get it
        # attached there.
        await agent._runtime.initialize()
    agent.registry.register(
        "echo", "echoes", {"type": "object"}, lambda text="": f"echoed:{text}"
    )

    await agent.handle_user_message("echo hello")
    agent._session.apply_config(agent.config, rebuild_sr2=True)
    await agent.handle_user_message("continue")

    request = llm.requests[-1]
    flat = "\n".join(
        str(getattr(b, "content", getattr(b, "text", "")))
        for m in request.messages for b in m.content
    )
    assert "echoed:hello" in flat, (
        "a rebuilt SR2 must reload the earlier tool round-trip "
        f"(store={store_path!r})")


# ---------------------------------------------------------------------------
# AC16 — a failing store read runs on with the restore-failed notice once
# ---------------------------------------------------------------------------


async def test_ac16_failing_store_read_emits_notice_once():
    """AC16-r1: when the store read fails, the restore-failed notice leads
    the next reply exactly once."""
    from unittest.mock import AsyncMock

    llm = ScriptedLLM(_text("reply-1"), _text("reply-2"))
    agent = _agent(llm)
    session = agent.create_session("ac16")
    session.sr2.provenance_store.get_session = AsyncMock(
        side_effect=OSError("store down"))
    session.sr2.provenance_store.conversation_head = AsyncMock(
        side_effect=OSError("store down"))

    r1 = await session.handle_user_message("one")
    r2 = await session.handle_user_message("two")

    notice = agent.config.agent.resume.restore_failed_notice
    assert r1.text.startswith(notice), (
        f"first reply must lead with the restore-failed notice: {r1.text!r}")
    assert not r2.text.startswith(notice), "the notice must fire once"
    history_flat = "\n".join(
        getattr(b, "text", "")
        for m in session.history for b in m.content
    )
    assert notice not in history_flat, "the notice stays out of history"


# ---------------------------------------------------------------------------
# AC21 — migrate-conversations copies legacy ids once
# ---------------------------------------------------------------------------


def _legacy_entry(entry_id: str, session_id: str, turn: int, seq: int) -> Entry:
    return Entry(
        id=entry_id,
        content=Message(role="user", content=[TextBlock(text=entry_id)]),
        sources=(),
        origin=EntryOrigin(kind="resolver", name="turn_archivist"),
        layer="turn_archive",
        session_id=session_id,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        meta={"turn_seq": turn, "seq": seq},
    )


async def test_ac21_migration_copies_to_agent_agnostic_ids_once(tmp_path):
    """AC21-r1: the migration copies each legacy per-agent archive to the
    agent-agnostic id in order, leaves originals, and a second run copies
    nothing."""
    from spctr.cli import _migrate_conversations

    db = tmp_path / "prov.db"
    store = SQLiteProvenanceStore(db_path=db)
    await store.connect()
    legacy = "zulip:miranda:http://x#42#topic"
    for i, eid in enumerate(("e0", "e1", "e2")):
        await store.write(_legacy_entry(eid, legacy, 0, i))
    await store.write(_legacy_entry("other", "zulip:http://x#42#already", 0, 0))
    await store.close()

    rc = await _migrate_conversations(str(db), {"miranda"})
    assert rc == 0

    store = SQLiteProvenanceStore(db_path=db)
    await store.connect()
    target = "zulip:http://x#42#topic"
    copied = await store.get_session(target, layer="turn_archive")
    copied_texts = [e.content.content[0].text for e in copied]
    assert copied_texts == ["e0", "e1", "e2"], (
        "entries must be copied in archive order (new ids are minted)")
    originals = await store.get_session(legacy, layer="turn_archive")
    assert [e.id for e in originals] == ["e0", "e1", "e2"], (
        "the legacy session stays intact")
    await store.close()

    # Second run: the target exists — nothing new is written.
    rc = await _migrate_conversations(str(db), {"miranda"})
    assert rc == 0
    store = SQLiteProvenanceStore(db_path=db)
    await store.connect()
    copied_again = await store.get_session(target, layer="turn_archive")
    assert len(copied_again) == 3, "a re-run must not duplicate entries"
    await store.close()


# ---------------------------------------------------------------------------
# AC17 — a Zulip topic is one shared conversation (real producer)
# ---------------------------------------------------------------------------


async def test_ac17_zulip_topic_shared_conversation_renders_for_the_other_agent(tmp_path):
    """AC17 (real SR2 + real store): miranda runs a turn with a tool round
    in a Zulip topic; edi computes the same ``topic_frame_id`` and its
    FIRST request carries ``miranda: …`` text and the compact tool line."""
    from spctr.interfaces.zulip.interface import topic_frame_id

    db = str(tmp_path / "prov.db")
    frame = topic_frame_id("https://zulip.test", 42, "shared-topic")

    miranda_llm = ScriptedLLM(
        [_tool_call("tu1", "echo", text="ping")],
        _text("miranda answer"),
    )
    miranda = _agent(miranda_llm, config=_config(provenance_store_path=db))
    await miranda._runtime.initialize()
    miranda.registry.register(
        "echo", "echoes", {"type": "object"}, lambda text="": f"echoed:{text}"
    )
    session_m = miranda.create_session(frame)
    await session_m.handle_user_message("diego: ping me")
    await miranda.aclose()

    edi_llm = ScriptedLLM(_text("edi answer"))
    edi = _agent(edi_llm, config=_config(provenance_store_path=db, name="edi"))
    await edi._runtime.initialize()
    session_e = edi.create_session(frame)
    await session_e.handle_user_message("diego: next")

    first_request = edi_llm.requests[0]
    flat = _flat_text(first_request)
    assert "miranda: miranda answer" in flat, (
        "edi's first request must render miranda's answer attributed: "
        f"{flat!r}")
    assert "miranda ran echo(" in flat, (
        "edi's first request must carry miranda's compact tool line: "
        f"{flat!r}")
    # AC 4 / dec-1227 item 9: no two adjacent messages share a role over
    # the WHOLE request — miranda's turn renders user-side, and edi's
    # fresh input must continue it, not ride as a second user message.
    request_roles = [m.role for m in first_request.messages]
    assert all(
        request_roles[i] != request_roles[i + 1]
        for i in range(len(request_roles) - 1)
    ), f"adjacent same-role messages in edi's first request: {request_roles}"
    await edi.aclose()


# ---------------------------------------------------------------------------
# AC19 — Discord channels are separate conversations (real producer)
# ---------------------------------------------------------------------------


async def test_ac19_discord_channels_stay_separate_across_restart_retry_cancel(tmp_path):
    """AC19 (real SR2 + real store): two Discord-channel sessions with
    interleaved tool rounds stay separate; a fresh Runtime on the same
    store (restart) restores each; /retry re-runs the retracted input
    including an ImageBlock; a cancel leaves the marker."""
    db = str(tmp_path / "prov.db")
    agents: list = []
    try:
        await _ac19_body(db, agents)
    finally:
        # spctr-53: a failing assertion must not leak the agents.
        for agent in agents:
            await agent.aclose()


async def _ac19_body(db: str, agents: list) -> None:
    import asyncio
    from sr2.models import ImageBlock

    llm = ScriptedLLM(
        [_tool_call("t1", "echo", text="chan-1")],
        _text("chan-1 answer"),
        [_tool_call("t2", "echo", text="chan-2")],
        _text("chan-2 answer"),
        _text("chan-1 again"),
        _text("chan-2 again"),
    )
    agent = _agent(llm, config=_config(provenance_store_path=db))
    agents.append(agent)
    await agent._runtime.initialize()
    agent.registry.register(
        "echo", "echoes", {"type": "object"}, lambda text="": f"echoed:{text}"
    )
    s1 = agent.create_session("discord:chan-1")
    s2 = agent.create_session("discord:chan-2")

    # Interleaved turns, one tool round per channel.
    await s1.handle_user_message("chan-1 input")
    await s2.handle_user_message("chan-2 input")

    flat1 = "\n".join(
        getattr(b, "text", "")
        for m in s1.history for b in m.content
    )
    flat2 = "\n".join(
        getattr(b, "text", "")
        for m in s2.history for b in m.content
    )
    assert "chan-1 answer" in flat1 and "chan-2" not in flat1
    assert "chan-2 answer" in flat2 and "chan-1" not in flat2

    # Restart: a fresh Agent on the same store restores each channel.
    llm2 = ScriptedLLM(_text("after restart"))
    agent2 = _agent(llm2, config=_config(provenance_store_path=db))
    agents.append(agent2)
    await agent2._runtime.initialize()
    r1 = agent2.create_session("discord:chan-1")
    r2 = agent2.create_session("discord:chan-2")
    await r1.handle_user_message("chan-1 next")
    await r2.handle_user_message("chan-2 next")
    req1 = _flat_text(llm2.requests[-2])
    req2 = _flat_text(llm2.requests[-1])
    assert "chan-1 answer" in req1 and "chan-2" not in req1
    assert "chan-2 answer" in req2 and "chan-1" not in req2

    # Tool rounds stay inside their channel: each request replays its own
    # channel's tool_use/tool_result pair, never the other channel's.
    def _round_ids(request: CompletionRequest) -> tuple[set, set]:
        uses = {
            b.id for m in request.messages for b in m.content
            if isinstance(b, ToolUseBlock)
        }
        results = {
            b.tool_use_id for m in request.messages for b in m.content
            if isinstance(b, ToolResultBlock)
        }
        return uses, results

    uses1, results1 = _round_ids(llm2.requests[-2])
    uses2, results2 = _round_ids(llm2.requests[-1])
    assert "t1" in uses1 and "t1" in results1, (
        "chan-1's request must replay its own tool round")
    assert "t2" not in uses1 and "t2" not in results1, (
        "chan-1's request must not leak chan-2's tool round")
    assert "t2" in uses2 and "t2" in results2, (
        "chan-2's request must replay its own tool round")
    assert "t1" not in uses2 and "t1" not in results2, (
        "chan-2's request must not leak chan-1's tool round")

    # ChannelSession holds no history: the dataclass surface is exactly
    # routing state, and no instance carries a history attribute.
    import dataclasses
    from spctr.interfaces.discord.session_map import ChannelSession

    assert {
        f.name for f in dataclasses.fields(ChannelSession)
    } == {"channel_id", "session_id", "session", "pending_message_id"}, (
        "ChannelSession must not grow a history field")
    assert not hasattr(ChannelSession(channel_id=9, session_id="x"), "history")

    # /retry: retracting the last turn returns the user's blocks —
    # ImageBlock included — and re-running lands the turn again.
    img = ImageBlock(data="aGk=", media_type="image/png")
    session_r = agent2.create_session("discord:chan-3")
    async for _ in session_r.stream_message("look at this", images=[img]):
        pass
    returned = await session_r.sr2.retract_last_turn()
    assert returned is not None
    assert any(isinstance(b, ImageBlock) for b in returned), (
        "/retry must re-run the retracted input including its ImageBlock")
    flat3 = "\n".join(
        getattr(b, "text", "")
        for m in session_r.history for b in m.content
    )
    assert "look at this" not in flat3

    # A cancel leaves the cancelled marker in the channel's conversation:
    # a turn cancelled mid tool-loop closes with the configured marker.
    class _HangingLLM:
        model = "test-model"

        def __init__(self):
            self.stream_calls: list = []

        async def complete(self, request):
            raise NotImplementedError

        async def stream(self, request):
            self.stream_calls.append(request)
            if len(self.stream_calls) == 1:
                yield StreamEvent(
                    type="tool_use", tool_use_id="tc",
                    tool_name="echo", tool_input={"text": "x"})
                yield StreamEvent(type="end")
            else:
                await asyncio.Event().wait()
                yield  # pragma: no cover

    hang = _HangingLLM()
    agent3 = _agent(hang, config=_config(provenance_store_path=db))
    agents.append(agent3)
    await agent3._runtime.initialize()
    agent3.registry.register(
        "echo", "echoes", {"type": "object"}, lambda text="": f"echoed:{text}"
    )
    session_c = agent3.create_session("discord:chan-4")

    async def _consume():
        async for _ in session_c.stream_message("cancel me"):
            pass

    task = asyncio.create_task(_consume())
    for _ in range(200):
        if len(hang.stream_calls) >= 2:
            break
        await asyncio.sleep(0.005)
    assert len(hang.stream_calls) == 2, "the second round never started"
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    flat4 = "\n".join(
        getattr(b, "text", "")
        for m in session_c.history for b in m.content
    )
    assert "[This turn was cancelled before it finished.]" in flat4, (
        "the cancelled marker must close the interrupted turn")


async def test_ac19_retry_reruns_imageblock_through_discord_interface(tmp_path):
    """AC19 (real SR2 + real store + real DiscordInterface): /retry through
    the interface's command path re-runs the retracted turn WITH its
    ImageBlock — the recalled user blocks, not just the text."""
    from sr2.models import ImageBlock
    from spctr.interfaces.discord.config import DiscordConfig
    from spctr.interfaces.discord.interface import DiscordInterface

    db = str(tmp_path / "prov.db")
    llm = ScriptedLLM(
        _text("saw it"),
        _text("second look"),
    )
    agent = _agent(llm, config=_config(provenance_store_path=db))
    await agent._runtime.initialize()
    try:
        interface = DiscordInterface(DiscordConfig())
        interface._agent = agent
        interface._adapter = _make_mock_adapter()

        channel_id = 910
        img = ImageBlock(data="aGk=", media_type="image/png")
        await interface._run_agent("look at this", channel_id, [img])

        # /retry through the text-command path: retract + re-run the turn.
        await interface._handle_command("retry", "", channel_id)

        assert len(llm.requests) == 2, "the retry must re-run the agent once"
        images = [
            b
            for m in llm.requests[-1].messages for b in m.content
            if isinstance(b, ImageBlock)
        ]
        assert any(
            b.data == "aGk=" and b.media_type == "image/png" for b in images
        ), "the retried request must carry the original ImageBlock verbatim"
    finally:
        await agent.aclose()
