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


SYSTEM_MARKER = "SYSMARK"


def _config(provenance_store_path: str = "", **kw) -> SpctrConfig:
    return SpctrConfig(
        agent=AgentConfig(name="miranda"),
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
