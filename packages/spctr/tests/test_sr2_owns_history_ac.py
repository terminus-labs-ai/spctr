"""spctr-47 AC 14-21 — spctr drives history through SR2's public surface.

Every test runs a real Runtime/Session/Agent over a real SR2 + real store;
only the LLM call is faked (the required real-producer seam).
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, patch

import pytest

from sr2 import LoadResult
from sr2.models import Message, TextBlock, ToolResultBlock, ToolUseBlock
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
    try:
        if db:
            await agent._runtime.initialize()
        agent.registry.register(
            "echo", "echoes", {"type": "object"}, lambda text="": f"echoed:{text}"
        )
        await agent.handle_user_message("echo hello")
        agent._session.apply_config(agent.config, rebuild_sr2=True)
        await agent.handle_user_message("continue")
    finally:
        await agent.aclose()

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


async def test_session_checks_head_once_and_explicit_restore_reflects_live_state():
    agent = _agent(ScriptedLLM(_text("one"), _text("two")))
    store = agent.provenance_store
    assert await agent.restore_history() == LoadResult(0, interrupted=False, failed=False)
    await agent.import_history([
        Message(role="user", content=[TextBlock(text="question")]),
        Message(role="assistant", content=[TextBlock(text="answer")]),
    ])
    assert await agent.restore_history() == LoadResult(2, interrupted=False, failed=False)
    await agent.handle_user_message("first")
    store.conversation_head = AsyncMock(wraps=store.conversation_head)
    store.get_session = AsyncMock(wraps=store.get_session)
    await agent.handle_user_message("second")
    store.conversation_head.assert_awaited_once_with(agent.session_id)
    assert await agent.restore_history() == LoadResult(6, interrupted=False, failed=False)
    assert store.conversation_head.await_count == 2
    store.get_session.assert_not_awaited()
    await agent.aclose()


async def test_ac16_failing_store_read_emits_notice_once():
    """AC16-r1: when the store read fails, the restore-failed notice leads
    the next reply exactly once."""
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


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("action", ["reset", "append"])
@pytest.mark.parametrize("failure", ["conversation_head", "get_session"])
async def test_ac16_failed_refresh_after_foreign_change(tmp_path, backend, action, failure):
    """One failed read must neither replay stale text nor hide a missed rebuild."""
    db = str(tmp_path / "history.db") if backend == "sqlite" else ""
    prior = ["old", "old answer", "other", "other answer"] if action == "append" else []
    replies = ["old answer", *prior[3:], "outage answer", "healthy answer"]
    llm = ScriptedLLM(*(_text(reply) for reply in replies))
    agent = _agent(llm, config=_config(provenance_store_path=db))
    try:
        if db:
            await agent._runtime.initialize()
        await agent.handle_user_message("old")
        other = agent.create_session(agent.session_id)
        try:
            if action == "reset":
                await other.sr2.reset()
            else:
                await other.handle_user_message("other")
        finally:
            other.close()

        store = agent.provenance_store
        with patch.object(store, failure, side_effect=OSError("read unavailable")):
            reply = await agent.handle_user_message("outage")
        assert _flat_text(llm.requests[-1]) == "outage"
        assert [b.text for m in agent.history for b in m.content] == ["outage", "outage answer"]
        assert reply.text == agent.config.agent.resume.restore_failed_notice + "\n\noutage answer"

        assert (await agent.handle_user_message("healthy")).text == "healthy answer"
        expected = [*prior, "outage", "outage answer", "healthy", "healthy answer"]
        assert _flat_text(llm.requests[-1]) == "\n".join(expected[:-1])
        assert [b.text for m in agent.history for b in m.content] == expected
        fresh = agent.create_session(agent.session_id)
        try:
            assert await fresh.restore_history() == LoadResult(len(expected), False, False)
            assert fresh.history == agent.history
        finally:
            fresh.close()

        archive = await store.get_session(agent.session_id, layer="turn_archive")
        assert [(e.meta["turn_seq"], e.meta["seq"]) for e in archive] == [
            (i // 2, i) for i in range(6 if action == "reset" else 8)
        ]
        assert [e.sources for e in archive] == [(), *((e.id,) for e in archive[:-1])]
    finally:
        await agent.aclose()


@pytest.mark.parametrize("failure", ["read", "write"])
async def test_pending_reset_survives_archive_failure_until_recovery(failure):
    llm = ScriptedLLM(_text("old answer"), _text("fresh answer"))
    agent = _agent(llm)
    try:
        await agent.handle_user_message("old")
        agent.new_session(agent.session_id)
        store = agent.provenance_store
        if failure == "read":
            with (
                patch.object(store, "conversation_head", side_effect=OSError("unavailable")),
                patch.object(store, "conversation_index", side_effect=OSError("unavailable")),
                pytest.raises(RuntimeError, match="reset"),
            ):
                await agent.handle_user_message("blocked")
        else:
            with (
                patch.object(store, "write", side_effect=OSError("rewind write failed")),
                pytest.raises(OSError, match="rewind write failed"),
            ):
                await agent.handle_user_message("blocked")
        assert len(llm.requests) == 1
        assert await store.get_session(agent.session_id, layer="session_rewind") == []
        await agent.handle_user_message("fresh")
        assert _flat_text(llm.requests[-1]) == "fresh"
        assert len(await store.get_session(agent.session_id, layer="session_rewind")) == 1
    finally:
        await agent.aclose()


@pytest.mark.parametrize(("layer", "meta"), [
    ("turn_archive", {"turn_seq": True}),
    ("turn_archive", {"turn_seq": "5", "seq": 0}),
    ("turn_archive", {"seq": 0}),
    ("session_rewind", {"keep_through_turn_seq": False, "through_turn_seq": 1}),
    ("session_rewind", {"keep_through_turn_seq": -1, "through_turn_seq": None}),
    ("session_rewind", {"keep_through_turn_seq": 2, "through_turn_seq": 1}),
])
async def test_malformed_archive_metadata_fails_without_partial_history(layer, meta, caplog):
    llm = ScriptedLLM(_text("reply-1"), _text("reply-2"))
    agent = _agent(llm)
    await agent.import_history([
        Message(role="user", content=[TextBlock(text="old question")]),
        Message(role="assistant", content=[TextBlock(text="old answer")]),
    ])
    store = agent.provenance_store
    original = await store.get_session(agent.session_id, layer="turn_archive")
    await store.write(replace(original[0], id="bad", layer=layer, meta=meta))
    assert (await agent.restore_history()).failed
    assert agent.history == []
    session = agent.create_session(agent.session_id)
    assert await session.restore_history() == LoadResult(0, interrupted=False, failed=True)
    assert session.history == []
    assert f"session={agent.session_id}" in caplog.text
    first = await session.handle_user_message("new question")
    second = await session.handle_user_message("another")
    assert _flat_text(llm.requests[0]) == "new question"
    notice = agent.config.agent.resume.restore_failed_notice
    assert first.text == notice + "\n\nreply-1"
    assert second.text == "reply-2"
    await agent.aclose()


# ---------------------------------------------------------------------------
# AC17 — Zulip topic IDs and archives stay per agent. AC21 uses test_handoff.py.
# ---------------------------------------------------------------------------


async def test_ac17_zulip_topic_resumes_existing_agent_only(tmp_path):
    from spctr.interfaces.zulip.interface import topic_frame_id

    db = str(tmp_path / "prov.db")
    topic = ("https://zulip.test", 42, "test / topic")
    frame = "zulip:miranda:https://zulip.test#42#test%20%2F%20topic"
    assert topic_frame_id("miranda", *topic) == frame
    other = topic_frame_id("edi", *topic)
    assert other == "zulip:edi:https://zulip.test#42#test%20%2F%20topic"

    llm = ScriptedLLM([_tool_call("tu1", "echo", text="ping")], _text("first answer"))
    original = _agent(llm, config=_config(provenance_store_path=db))
    try:
        await original._runtime.initialize()
        original.registry.register(
            "echo", "echoes", {"type": "object"}, lambda text="": f"echoed:{text}"
        )
        await original.create_session(frame).handle_user_message("ping me")
    finally:
        await original.aclose()

    other_llm = ScriptedLLM(_text("second answer"))
    edi = _agent(other_llm, config=_config(provenance_store_path=db, name="edi"))
    try:
        await edi._runtime.initialize()
        await edi.create_session(other).handle_user_message("different question")
        assert _flat_text(other_llm.requests[0]) == "different question"
    finally:
        await edi.aclose()

    returning_llm = ScriptedLLM(_text("resumed"))
    returning = _agent(returning_llm, config=_config(provenance_store_path=db))
    try:
        await returning._runtime.initialize()
        session = returning.create_session(topic_frame_id("miranda", *topic))
        await session.handle_user_message("continue")
        messages = returning_llm.requests[0].messages
        assert [m.role for m in messages] == ["user", "assistant", "user", "assistant", "user"]
        assert [messages[i].content[0].text for i in (0, 3, 4)] == [
            "ping me", "first answer", "continue"
        ]
        assert messages[1].content[0].id == messages[2].content[0].tool_use_id == "tu1"
        assert "echoed:ping" in messages[2].content[0].content
    finally:
        await returning.aclose()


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
