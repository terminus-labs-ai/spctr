"""spctr-47 AC 1-13 — SR2 owns conversation history (increment 1).

Every test drives a real SR2 + real provenance store with only the LLM
(and where needed the tool executor) faked — the seam the contract
requires for both sides of the interface.

AC case-table rows are transcribed one-for-one: the test name carries the
AC number and the assertion text is the expected outcome, not a value
read back from the code under test.
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
import yaml

from conftest import (
    MockLLM,
    SequentialMockLLM,
    make_minimal_config,
    make_user_input,
    stub_executor,
    tool_use_event,
)
from sr2.config.models import (
    HistoryConfig,
    LayerConfig,
    PipelineConfig,
    ResolverConfig,
    TransformerConfig,
)
from sr2.models import Message, TextBlock, ToolResultBlock, ToolUseBlock
from sr2.orchestrator import (
    CONVERSATION_CHECKPOINT_LAYER,
    ConversationNotEmptyError,
    SR2,
    SESSION_REWIND_LAYER,
)
from sr2.pipeline.provenance import (
    Entry,
    EntryOrigin,
    InMemoryProvenanceStore,
)
from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.protocols.llm import CompletionRequest, StreamEvent


def _text_events(text: str = "answer") -> list[StreamEvent]:
    return [StreamEvent(type="text", text=text), StreamEvent(type="end")]


def _tool_turn_llm() -> SequentialMockLLM:
    """Two scripted rounds: tool_use, then (after the result) final text."""
    return SequentialMockLLM(
        [
            [
                tool_use_event("tu1", "lookup", {"q": "alpha"}),
                tool_use_event("tu2", "lookup", {"q": "beta"}),
            ],
            _text_events("final answer"),
        ],
        repeat_last=True,
    )


def _make_sr2(
    llm,
    *,
    store=None,
    session_id: str = "s",
    agent_name: str = "",
    config: PipelineConfig | None = None,
    tool_executor=stub_executor,
    **kwargs,
) -> SR2:
    return SR2(
        pipeline_config=config or make_minimal_config(),
        llm=llm,
        token_counter=CharacterTokenCounter(),
        session_id=session_id,
        agent_name=agent_name,
        provenance_store=store if store is not None else InMemoryProvenanceStore(),
        tool_executor=tool_executor,
        **kwargs,
    )


async def _run_turn(sr2: SR2, text: str) -> list[StreamEvent]:
    events = [event async for event in sr2.turn(make_user_input(text))]
    assert events[-1].type == "end"
    assert not any(e.type == "error" for e in events)
    return events


def _request_messages(request: CompletionRequest) -> list[Message]:
    return list(request.messages)


def _block_types(message: Message) -> list[str]:
    return [type(block).__name__ for block in message.content]


# ---------------------------------------------------------------------------
# AC1 — turn 2's request holds turn 1's tool_use/tool_result blocks
# ---------------------------------------------------------------------------


async def test_ac1_second_turn_request_replays_first_turn_tool_rounds():
    """AC1-r1: two tool rounds in turn 1 replay verbatim into turn 2."""
    llm = _tool_turn_llm()
    sr2 = _make_sr2(llm)

    await _run_turn(sr2, "first")
    await _run_turn(sr2, "second")

    request = llm.stream_calls[-1]
    messages = _request_messages(request)
    tool_uses = [
        block
        for message in messages
        for block in message.content
        if isinstance(block, ToolUseBlock)
    ]
    tool_results = [
        block
        for message in messages
        for block in message.content
        if isinstance(block, ToolResultBlock)
    ]
    assert [b.id for b in tool_uses] == ["tu1", "tu2"]
    assert [b.tool_use_id for b in tool_results] == ["tu1", "tu2"]
    assert not hasattr(sr2, "seed_session"), "the seed seam must be gone"
    await sr2.aclose()


# ---------------------------------------------------------------------------
# AC2 — a second SR2 instance on the same store continues the conversation
# ---------------------------------------------------------------------------


async def test_ac2_new_instance_replays_turns_and_continues_numbering():
    """AC2-r1: SR2 B holds A's turns in order and seats turn_seq above A's."""
    store = InMemoryProvenanceStore()
    llm_a = _tool_turn_llm()
    a = _make_sr2(llm_a, store=store)
    for text in ("one", "two", "three"):
        await _run_turn(a, text)
    await a.aclose()

    llm_b = MockLLM()
    b = _make_sr2(llm_b, store=store)
    await _run_turn(b, "four")

    request = llm_b.stream_calls[-1]
    messages = _request_messages(request)
    tool_results = [
        block
        for message in messages
        for block in message.content
        if isinstance(block, ToolResultBlock)
    ]
    # Turn 0 scripted two tool rounds; turns 1-2 were plain text. All of
    # A's turns replay into B's request in order.
    assert [b.tool_use_id for b in tool_results] == ["tu1", "tu2"]
    flat = "\n".join(
        getattr(b2, "text", "") for m in messages for b2 in m.content
    )
    assert flat.index("one") < flat.index("two") < flat.index("three")
    # B's turn is archived above A's highest turn_seq.
    entries = await store.get_session("s", layer="turn_archive")
    max_turn = max(e.meta["turn_seq"] for e in entries)
    assert max_turn == 3  # A wrote turns 0-2; B's fresh entries are turn 3
    await b.aclose()


# ---------------------------------------------------------------------------
# AC3 — cross-agent append + head-only freshness check
# ---------------------------------------------------------------------------


async def test_ac3_foreign_turn_reaches_the_next_request_via_rebuild():
    """AC3-r1: B's appended turn lands in A's next compiled request."""
    store = InMemoryProvenanceStore()
    llm_a = MockLLM()
    a = _make_sr2(llm_a, store=store, agent_name="miranda")
    await _run_turn(a, "a-one")

    llm_b = MockLLM()
    b = _make_sr2(llm_b, store=store, agent_name="edi")
    await _run_turn(b, "b-one")
    await b.aclose()

    await _run_turn(a, "a-two")
    final_text = " ".join(
        getattr(block, "text", "")
        for message in llm_a.stream_calls[-1].messages
        for block in message.content
    )
    assert "edi" in final_text, "B's turn must be attributed to its author"
    assert "b-one" in final_text
    await a.aclose()


async def test_ac3_unchanged_head_skips_the_full_session_read():
    """AC3-r2: a quiet second turn does only the head query, no get_session."""
    store = InMemoryProvenanceStore()
    sr2 = _make_sr2(MockLLM(), store=store)
    await _run_turn(sr2, "one")

    get_session = AsyncMock(wraps=store.get_session)
    store.get_session = get_session
    conversation_head = AsyncMock(wraps=store.conversation_head)
    store.conversation_head = conversation_head

    await _run_turn(sr2, "two")

    get_session.assert_not_awaited()
    conversation_head.assert_awaited()
    await sr2.aclose()


# ---------------------------------------------------------------------------
# AC4 — rendering: own native, other-agent per templates, unauthored as own
# ---------------------------------------------------------------------------


async def test_ac4_rebuild_renders_other_agent_text_and_tools_by_template():
    """AC4-r1: a rebuild renders each authorship class in its own shape."""
    store = InMemoryProvenanceStore()
    other = _make_sr2(MockLLM(), store=store, agent_name="edi")
    await _run_turn(other, "edi-user")
    await other.aclose()

    # Handcraft a complete turn 1: an unauthored user+assistant pair and an
    # edi-authored tool round, closed by edi's assistant text. Text entries
    # archive as Message payloads; tool rounds archive as bare blocks.
    def _entry(entry_id, content, seq, author=None, origin="resolver",
               sources=()):
        meta = {"turn_seq": 1, "seq": seq}
        if author is not None:
            meta["author"] = author
        return Entry(
            id=entry_id,
            content=content,
            sources=sources,
            origin=EntryOrigin(kind=origin, name="turn_archivist"),
            layer="turn_archive",
            session_id="s",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            meta=meta,
        )

    def _msg(role: str, text: str) -> Message:
        return Message(role=role, content=[TextBlock(text=text)])

    await store.write(_entry("u1", _msg("user", "hand-typed"), 0))
    await store.write(_entry("orphan", _msg("assistant", "orphan reply"), 1))
    await store.write(_entry(
        "edi-tool", ToolUseBlock(id="tx", name="search", input={"q": "xyzw"}),
        2, author="edi"))
    await store.write(_entry(
        "edi-result", ToolResultBlock(tool_use_id="tx", content="found x"),
        3, author="edi", origin="transformer", sources=("edi-tool",)))
    await store.write(_entry(
        "edi-close", _msg("assistant", "done"), 4, author="edi"))

    # Non-default templates + truncation lengths small enough to bite:
    # json.dumps({"q": "xyzw"})[:5] == '{"q":' and "found x"[:4] == "foun".
    config = make_minimal_config().model_copy(
        update={"history": HistoryConfig(
            other_agent_text="##{author} says: {text}##",
            other_agent_tool="@@{author}::{tool} in={input} out={result}@@",
            other_agent_tool_input_chars=5,
            other_agent_tool_result_chars=4,
        )}
    )
    llm = MockLLM()
    mine = _make_sr2(llm, store=store, agent_name="miranda", config=config)
    await mine.load()
    history = mine.conversation()

    texts = [
        block.text
        for message in history
        for block in message.content
        if isinstance(block, TextBlock)
    ]
    text_blob = "\n".join(texts)
    # edi's own turn 0 renders foreign to miranda through the text template.
    assert "##edi says: Hello world##" in text_blob
    # The handcrafted foreign tool round and closing text, exact strings.
    assert '@@edi::search in={"q": out=foun@@' in text_blob
    assert "##edi says: done##" in text_blob
    assert "orphan reply" in text_blob, "unauthored entries render as own"
    # No two adjacent messages share a role: turn 0 packs a foreign text
    # line between two user-role blocks, which only merge away cleanly if
    # the adjacent same-role merge runs.
    roles = [m.role for m in history]
    assert all(
        roles[i] != roles[i + 1] for i in range(len(roles) - 1)
    ), f"adjacent same-role messages in rebuilt history: {roles}"

    # The same alternation must hold over the WHOLE compiled request —
    # the fresh input continues the rebuilt span's trailing user-side
    # message instead of riding as a second adjacent user message —
    # and over conversation() afterwards (AC 4, dec-1227 item 9).
    await _run_turn(mine, "fresh input")
    request_roles = [m.role for m in llm.stream_calls[-1].messages]
    assert all(
        request_roles[i] != request_roles[i + 1]
        for i in range(len(request_roles) - 1)
    ), f"adjacent same-role messages in request: {request_roles}"
    convo_roles = [m.role for m in mine.conversation()]
    assert all(
        convo_roles[i] != convo_roles[i + 1]
        for i in range(len(convo_roles) - 1)
    ), f"adjacent same-role messages in conversation(): {convo_roles}"
    await mine.aclose()


# ---------------------------------------------------------------------------
# AC5 — cancelled turn closed with the configured marker
# ---------------------------------------------------------------------------


async def test_ac5_cancel_mid_tool_loop_closes_with_marker():
    """AC5-r1: cancel during round 2 — user input, round-1 pair and the
    cancelled marker land in history and archive; next request pairs roles."""
    class _HangingLLM:
        """Round 1: one tool call. Round 2: hangs until cancelled."""

        def __init__(self):
            self.stream_calls: list[CompletionRequest] = []

        async def stream(self, request: CompletionRequest):
            self.stream_calls.append(request)
            if len(self.stream_calls) == 1:
                yield tool_use_event("tu1", "lookup", {"q": "x"})
                yield StreamEvent(type="end")
            elif len(self.stream_calls) == 2:
                await asyncio.Event().wait()
                yield  # pragma: no cover
            else:
                yield StreamEvent(type="text", text="resumed")
                yield StreamEvent(type="end")

    llm = _HangingLLM()
    marker = "[CANCELLED MID-TOOL-LOOP — configured by the test]"
    config = make_minimal_config().model_copy(
        update={"history": HistoryConfig(cancelled_marker=marker)}
    )
    sr2 = _make_sr2(llm, config=config)

    task = asyncio.create_task(_collect(sr2.turn(make_user_input("go"))))
    for _ in range(200):
        if len(llm.stream_calls) >= 2:
            break
        await asyncio.sleep(0.005)
    assert len(llm.stream_calls) == 2, "round 2 never started"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    history = sr2.conversation()
    texts = [
        block.text
        for message in history
        for block in message.content
        if isinstance(block, TextBlock)
    ]
    assert any("go" == t for t in texts)
    assert marker in texts, (
        "history must carry the configured cancelled_marker verbatim")
    # Round 1's tool_use AND its tool_result both survive in history.
    tool_uses = [
        b for m in history for b in m.content if isinstance(b, ToolUseBlock)
    ]
    tool_results = [
        b for m in history for b in m.content if isinstance(b, ToolResultBlock)
    ]
    assert [b.id for b in tool_uses] == ["tu1"]
    assert [b.tool_use_id for b in tool_results] == ["tu1"], (
        "round 1's tool pair must survive the cancel")
    # The marker is the turn's final ASSISTANT message.
    marker_messages = [
        m for m in history
        if any(isinstance(b, TextBlock) and b.text == marker for b in m.content)
    ]
    assert [m.role for m in marker_messages] == ["assistant"]

    entries = await sr2.provenance_store.get_session("s", layer="turn_archive")
    marker_entries = [
        e for e in entries
        if isinstance(e.content, Message)
        and any(getattr(b, "text", "") == marker for b in e.content.content)
    ]
    assert [e.content.role for e in marker_entries] == ["assistant"], (
        "the archived marker entry is an assistant-role message")

    # The next request must not run two user messages together.
    await _run_turn(sr2, "after")
    roles = [m.role for m in llm.stream_calls[-1].messages]
    for prev, cur in zip(roles, roles[1:]):
        assert not (prev == "user" and cur == "user"), (
            f"adjacent user messages in rebuilt request: {roles}")
    await sr2.aclose()


async def test_ac5_cancel_before_input_archived_writes_nothing():
    """AC5-r2 (spctr-47 corrective): a cancel landing before this turn's
    user input reached the archive closes nothing — appending the marker
    would corrupt the previous turn with a second assistant message."""
    store = InMemoryProvenanceStore()
    llm = MockLLM()
    sr2 = _make_sr2(llm, store=store)
    await _run_turn(sr2, "done turn")

    archived_before = await store.get_session("s", layer="turn_archive")
    history_before = [
        (m.role, [getattr(b, "text", "") for b in m.content])
        for m in sr2.conversation()
    ]

    # Turn 2's archive write never lands: CancelledError reaches turn()'s
    # handler while nothing of this turn is in the archive yet.
    original = sr2._turn_archivist.archive

    async def _cancelled_archive(*args, **kwargs):
        raise asyncio.CancelledError

    sr2._turn_archivist.archive = _cancelled_archive
    try:
        with pytest.raises(asyncio.CancelledError):
            async for _ in sr2.turn(make_user_input("never archived")):
                pass
    finally:
        sr2._turn_archivist.archive = original

    archived_after = await store.get_session("s", layer="turn_archive")
    assert [e.id for e in archived_after] == [e.id for e in archived_before], (
        "no marker entry and no partial turn may reach the archive")
    history_after = [
        (m.role, [getattr(b, "text", "") for b in m.content])
        for m in sr2.conversation()
    ]
    assert history_after == history_before, (
        "the cancelled marker must not appear after the previous turn")
    await sr2.aclose()


async def _collect(aiter) -> list:
    return [e async for e in aiter]


# ---------------------------------------------------------------------------
# AC6 — crashed turn closed with the interrupted marker at rebuild
# ---------------------------------------------------------------------------


async def test_ac6_dangling_tool_use_closed_with_interrupted_marker():
    """AC6-r1: a last turn ending in tool_use without result gets the
    interrupted marker; the dangling call is dropped; no new rows."""
    store = InMemoryProvenanceStore()
    await store.write(
        Entry(
            id="u1",
            content=Message(role="user", content=[TextBlock(text="crash turn input")]),
            sources=(),
            origin=EntryOrigin(kind="resolver", name="turn_archivist"),
            layer="turn_archive",
            session_id="s",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            meta={"turn_seq": 0, "seq": 0, "role": "user"},
        )
    )
    await store.write(
        Entry(
            id="dangling",
            content=ToolUseBlock(id="tx9", name="probe", input={}),
            sources=("u1",),
            origin=EntryOrigin(kind="transformer", name="turn_archivist"),
            layer="turn_archive",
            session_id="s",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            meta={"turn_seq": 0, "seq": 1, "role": "assistant"},
        )
    )
    before = len(await store.get_session("s"))

    sr2 = _make_sr2(MockLLM(), store=store)
    result = await sr2.load()

    assert result.interrupted is True
    after = len(await store.get_session("s"))
    assert after == before, (
        "the close is a render artifact — no archive row is written")
    history = sr2.conversation()
    flat = [
        block
        for message in history
        for block in message.content
    ]
    assert not any(isinstance(b, ToolUseBlock) for b in flat), (
        "the dangling tool_use must be dropped")
    assert any(
        isinstance(b, TextBlock)
        and "[This turn was interrupted by a restart before it finished.]" in b.text
        for m in history[-1:] for b in m.content
    ), "the closed turn must end with the interrupted marker"
    await sr2.aclose()


# ---------------------------------------------------------------------------
# AC7 — summarize writes one conversation_checkpoint
# ---------------------------------------------------------------------------


def _summarizing_config(token_budget: int = 200,
                        keep_tokens: int = 30) -> PipelineConfig:
    raw = yaml.safe_load(
        f"""
layers:
  - name: system
    target: system
    resolvers:
      - type: static
        config: {{text: "sys"}}
  - name: conversation
    target: messages
    token_budget: {token_budget}
    token_threshold_pct: 0.5
    resolvers:
      - type: session
      - type: input
        subscriptions: [{{event: user_input, phase: completed}}]
    transformers:
      - name: compact
        type: summarize
        subscriptions: [{{event: turn_end}}]
        config:
          keep_strategy: keep_within_tokens
          keep_tokens: {keep_tokens}
"""
    )
    return PipelineConfig.model_validate(raw)


class _SummaryLLM(SequentialMockLLM):
    """Streams the scripted text and answers summarize() calls."""

    async def complete(self, request: CompletionRequest):
        from conftest import make_completion_response

        return make_completion_response("SUMMARY TEXT")


async def test_ac7_summarize_appends_one_checkpoint_entry():
    """AC7-r1: one checkpoint whose covers_through is the archive position
    of the LAST summarized message, with based_on/author set; every
    pre-existing entry is unchanged by id and content."""
    store = InMemoryProvenanceStore()
    llm = _SummaryLLM([_text_events("a1")], repeat_last=True)
    sr2 = _make_sr2(llm, store=store, agent_name="miranda",
                    config=_summarizing_config())

    # Two small turns stay under threshold; turn 2 crosses it and the
    # turn_end summarize writes the checkpoint.
    await _run_turn(sr2, "turn-0 " + "x" * 60)
    await _run_turn(sr2, "turn-1 " + "x" * 60)
    before = {e.id: e for e in await store.get_session("s")}
    await _run_turn(sr2, "turn-2 " + "x" * 60)

    after = await store.get_session("s")
    new_ids = set(e.id for e in after) - set(before)
    new_checkpoint_ids = {
        e.id for e in after
        if e.id in new_ids and e.layer == CONVERSATION_CHECKPOINT_LAYER
    }
    assert len(new_checkpoint_ids) == 1, (
        f"exactly one new entry is the checkpoint: {new_checkpoint_ids!r}")
    checkpoint_entries = [
        e for e in after if e.layer == CONVERSATION_CHECKPOINT_LAYER
    ]
    assert len(checkpoint_entries) == 1
    cp = checkpoint_entries[0]
    assert cp.meta["author"] == "miranda"
    assert cp.meta.get("based_on") is None

    # covers_through is the position of the LAST message in the
    # summarized span — here the turn-1 user input: the 30-token kept
    # window starts at the turn-1 answer. Stated as a literal position
    # AND as that entry's own (turn_seq, seq).
    turn1_input = next(
        e for e in after
        if isinstance(e.content, Message)
        and any(getattr(b, "text", "").startswith("turn-1")
                for b in e.content.content)
    )
    assert cp.meta["covers_through"] == [
        turn1_input.meta["turn_seq"], turn1_input.meta["seq"],
    ] == [1, 2]

    # Every pre-existing entry is unchanged — by id set and full dump,
    # never by positional zip.
    by_id = {e.id: e for e in after}
    for eid, old in before.items():
        assert eid in by_id, f"pre-existing entry {eid} is gone"
        assert by_id[eid] == old, (
            f"entry {eid} changed: the checkpoint must be a pure append")
    await sr2.aclose()


# ---------------------------------------------------------------------------
# AC10 — reset() and retract_last_turn() (image turn included)
# ---------------------------------------------------------------------------


async def test_ac10_reset_and_retract_hold_in_a_new_instance():
    """AC10-r1: retract returns the user's blocks incl. ImageBlock and drops
    the turn; reset empties the next request; a fresh instance agrees."""
    from sr2.models import ImageBlock

    store = InMemoryProvenanceStore()
    llm = MockLLM()
    sr2 = _make_sr2(llm, store=store)
    await _run_turn(sr2, "first")

    img = ImageBlock(data="aGk=", media_type="image/png")
    async for _ in sr2.turn([img, TextBlock(text="look")]):
        pass

    returned = await sr2.retract_last_turn()
    assert returned is not None
    assert any(isinstance(b, ImageBlock) for b in returned), (
        "the retracted user input must include its ImageBlock")
    assert len(sr2.conversation()) == 2, "only the first turn survives"

    fresh = _make_sr2(MockLLM(), store=store)
    await fresh.load()
    assert len(fresh.conversation()) == 2, "retraction holds in a new instance"
    await fresh.aclose()

    await sr2.reset()
    assert sr2.conversation() == []
    await _run_turn(sr2, "after-reset")
    flat_texts = [
        getattr(b, "text", "")
        for m in llm.stream_calls[-1].messages
        for b in m.content
    ]
    assert "first" not in flat_texts

    fresh2 = _make_sr2(MockLLM(), store=store)
    await fresh2.load()
    assert "first" not in "\n".join(
        getattr(b, "text", "")
        for m in fresh2.conversation() for b in m.content
    )
    await sr2.aclose()
    await fresh2.aclose()


# ---------------------------------------------------------------------------
# AC11 — import_history on empty / non-empty conversations
# ---------------------------------------------------------------------------


async def test_ac11_import_on_empty_then_refused_on_non_empty():
    """AC11-r1: import into an empty conversation lands in the next request
    with assistant messages treated as own; a second import raises
    ConversationNotEmptyError and writes nothing."""
    store = InMemoryProvenanceStore()
    llm = MockLLM()
    sr2 = _make_sr2(llm, store=store, agent_name="miranda")

    await sr2.import_history([
        Message(role="user", content=[TextBlock(text="backlog-q")]),
        Message(role="assistant", content=[TextBlock(text="backlog-a")]),
    ])
    await _run_turn(sr2, "now")

    messages = llm.stream_calls[-1].messages
    flat = "\n".join(
        getattr(b, "text", "") for m in messages for b in m.content
    )
    assert "backlog-q" in flat and "backlog-a" in flat
    # Imported assistant text is rendered as own — no author prefix.
    assert "miranda: backlog-a" not in flat

    with pytest.raises(ConversationNotEmptyError):
        await sr2.import_history([
            Message(role="user", content=[TextBlock(text="late")])
        ])
    assert "late" not in "\n".join(
        getattr(b, "text", "")
        for m in sr2.conversation() for b in m.content
    )
    await sr2.aclose()


# ---------------------------------------------------------------------------
# AC12 — public surface: no seed_session / continue_archive
# ---------------------------------------------------------------------------


def test_ac12_public_surface_drops_seed_and_continuation():
    """AC12-r1: the seed/continuation seams are gone from the public API."""
    assert not hasattr(SR2, "seed_session")
    assert not hasattr(SR2, "continue_archive")
    for name in ("load", "conversation", "reset", "retract_last_turn",
                 "import_history", "drain_load_records"):
        assert callable(getattr(SR2, name, None)), name


# ---------------------------------------------------------------------------
# AC13 — SQLite store: WAL, busy timeout, index, conversation_head, sharing
# ---------------------------------------------------------------------------


async def test_ac13_sqlite_store_wal_index_head_and_two_writers(
    tmp_path, monkeypatch
):
    """AC13-r1: WAL + busy timeout set, (session_id, layer) index exists,
    conversation_head returns the newest conversation-layer id, and two
    connections both append."""
    import aiosqlite

    # busy_timeout is per-connection and aiosqlite's connect timeout
    # already lands 5000 on the handle, so READING the pragma can't tell
    # whether the store set it — record the statements each store
    # connection executes instead, then read the value back on that same
    # connection (AC 13).
    statements: list[list[str]] = []
    real_connect = aiosqlite.connect

    class _RecordingConn:
        def __init__(self, real):
            self._real = real
            self.seen: list[str] = []
            statements.append(self.seen)

        def execute(self, sql, *args, **kwargs):
            self.seen.append(sql)
            return self._real.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._real, name)

    async def _spy(*args, **kwargs):
        return _RecordingConn(await real_connect(*args, **kwargs))

    monkeypatch.setattr(aiosqlite, "connect", _spy)

    db = tmp_path / "prov.db"
    a = SQLiteProvenanceStore(path=db)
    await a.connect()
    b = SQLiteProvenanceStore(path=db)
    await b.connect()
    try:
        await _ac13_body(db, a, b, statements)
    finally:
        # sr2-199: a failing assertion must not leak the connections.
        await a.close()
        await b.close()


async def _ac13_body(db, a, b, statements):
    # WAL is persisted — visible from any connection.
    conn = sqlite3.connect(db)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    # The store issued PRAGMA busy_timeout on EACH of its connections.
    assert len(statements) == 2
    for seen in statements:
        assert any(
            "busy_timeout" in s for s in seen
        ), f"store connection never set busy_timeout: {seen}"
    store_cur = await a._db.execute("PRAGMA busy_timeout")
    row = await store_cur.fetchone()
    assert row[0] == 5000, "store connection must carry the busy timeout"
    indexes = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        )
    }
    assert any(
        "session" in name and "layer" in name for name in indexes
    ), f"no (session_id, layer) index: {indexes}"
    conn.close()

    def _entry(entry_id: str, layer: str, seq: int) -> Entry:
        return Entry(
            id=entry_id,
            content=TextBlock(text=entry_id),
            sources=(),
            origin=EntryOrigin(kind="resolver", name="turn_archivist"),
            layer=layer,
            session_id="s",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            meta={"turn_seq": 0, "seq": seq},
        )

    await a.write(_entry("e1", "turn_archive", 0))
    await b.write(_entry("e2", "turn_archive", 1))
    await b.write(_entry("e3", CONVERSATION_CHECKPOINT_LAYER, 2))

    head = await a.conversation_head("s")
    assert head == "e3", "conversation_head is the newest conversation-layer id"
    assert (await a.get_session("s")) is not None


# ---------------------------------------------------------------------------
# AC8 — a stored checkpoint leads the next request and survives instances
# ---------------------------------------------------------------------------


async def test_ac8_checkpoint_leads_request_and_fresh_instance_reuses_it():
    """AC8-r1: after a checkpoint the next request leads with the summary
    then the kept tail then the new input; a below-threshold turn makes NO
    summarization call; a fresh instance (other agent_name) rebuilds the
    same checkpoint plus the same tail — including messages the
    never-rebuilt first instance had kept live."""
    store = InMemoryProvenanceStore()

    class _CountingLLM(_SummaryLLM):
        def __init__(self, seqs, **kw):
            super().__init__(seqs, **kw)
            self.complete_calls = 0

        async def complete(self, request):
            self.complete_calls += 1
            return await super().complete(request)

    llm = _CountingLLM([_text_events("a1")], repeat_last=True)
    sr2 = _make_sr2(llm, store=store, agent_name="miranda",
                    config=_summarizing_config(token_budget=2000))

    for i in range(4):
        await _run_turn(sr2, f"turn-{i} " + "x" * 300)
    cps = [e for e in await store.get_session("s", layer=CONVERSATION_CHECKPOINT_LAYER)]
    assert cps, "expected a checkpoint before the consume assertions"

    # A short turn stays under threshold: no summarize() call at all.
    calls_before = llm.complete_calls
    await _run_turn(sr2, "q?")
    assert llm.complete_calls == calls_before, (
        "a below-threshold turn must not call the summarization LLM")

    # The request's message sequence is exactly: prompt, the checkpoint
    # summary, the kept tail, the new input — nothing else.
    request = llm.stream_calls[-1]
    texts = [
        getattr(b, "text", "")
        for m in request.messages for b in m.content
        if isinstance(b, TextBlock)
    ]
    assert texts == [
        "turn-0 " + "x" * 300,
        "[Summary of 3 earlier messages]\n\nSUMMARY TEXT",
        "a1",
        "q?",
    ], f"request sequence must be summary + kept tail + input: {texts!r}"

    # The kept tail of this never-rebuilt instance is a live message
    # (the turn-3 answer) the checkpoint does NOT cover: a fresh
    # instance must still see it (covers_through is the last
    # *summarized* message, not the archive tail).
    fresh = _make_sr2(MockLLM(), store=store, agent_name="edi")
    await fresh.load()
    fresh_texts = [
        getattr(b, "text", "")
        for m in fresh.conversation() for b in m.content
        if isinstance(b, TextBlock)
    ]
    assert fresh_texts[0] == (
        "[Summary of 3 earlier messages]\n\nSUMMARY TEXT"
    ), "a fresh instance starts with the same checkpoint text"
    assert fresh_texts[1] == "miranda: a1", (
        "the kept tail the first instance never rebuilt must follow "
        "the checkpoint — here rendered for edi as other-agent text")
    assert "q?" in fresh_texts
    await fresh.aclose()
    await sr2.aclose()


# ---------------------------------------------------------------------------
# AC9 — checkpoint selection: further wins, rewound-covering skipped
# ---------------------------------------------------------------------------


async def test_ac9_further_checkpoint_wins_and_rewound_one_is_skipped():
    """AC9-r1: the checkpoint with the greatest covers_through leads; a
    checkpoint covering a retracted turn is skipped for the earlier one."""
    store = InMemoryProvenanceStore()

    def _text_entry(entry_id, role, text, turn, seq):
        return Entry(
            id=entry_id,
            content=Message(role=role, content=[TextBlock(text=text)]),
            sources=(),
            origin=EntryOrigin(kind="resolver", name="turn_archivist"),
            layer="turn_archive",
            session_id="s",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            meta={"turn_seq": turn, "seq": seq},
        )

    # Two complete turns in the archive.
    for turn, (u, a) in enumerate((("u0", "a0"), ("u1", "a1"))):
        await store.write(_text_entry(f"u{turn}", "user", u, turn, turn * 2))
        await store.write(_text_entry(f"a{turn}", "assistant", a, turn, turn * 2 + 1))

    def _checkpoint(cp_id, covers, based_on=None,
                    created_at=datetime(2026, 1, 1, tzinfo=timezone.utc)):
        return Entry(
            id=cp_id,
            content=TextBlock(text=f"CP {cp_id}"),
            sources=(),
            origin=EntryOrigin(kind="resolver", name="conversation_checkpoint"),
            layer=CONVERSATION_CHECKPOINT_LAYER,
            session_id="s",
            created_at=created_at,
            meta={"covers_through": list(covers), "based_on": based_on,
                  "author": "miranda"},
        )

    # Two competing checkpoints; the further-covering one wins.
    await store.write(_checkpoint("cp-early", (0, 1)))
    await store.write(_checkpoint("cp-late", (1, 1), based_on="cp-early"))

    sr2 = _make_sr2(MockLLM(), store=store, agent_name="miranda")
    await sr2.load()
    flat = "\n".join(
        getattr(b, "text", "")
        for m in sr2.conversation() for b in m.content
    )
    assert "CP cp-late" in flat
    assert "CP cp-early" not in flat
    await sr2.aclose()

    # A tie on covers_through: the most recently appended wins.
    await store.write(_checkpoint(
        "cp-tie", (1, 1), based_on="cp-early",
        created_at=datetime(2026, 1, 2, tzinfo=timezone.utc)))
    tied = _make_sr2(MockLLM(), store=store, agent_name="miranda")
    await tied.load()
    flat = "\n".join(
        getattr(b, "text", "")
        for m in tied.conversation() for b in m.content
    )
    assert "CP cp-tie" in flat, "the newest of tied checkpoints wins"
    assert "CP cp-late" not in flat
    await tied.aclose()

    # Retract turn 1: cp-tie and cp-late cover a rewound turn and are
    # skipped for the earlier one.
    sr2b = _make_sr2(MockLLM(), store=store, agent_name="miranda")
    await sr2b.load()
    await sr2b.retract_last_turn()
    flat = "\n".join(
        getattr(b, "text", "")
        for m in sr2b.conversation() for b in m.content
    )
    assert "CP cp-early" in flat, "the rewound-covering checkpoint is skipped"
    assert "CP cp-late" not in flat
    assert "CP cp-tie" not in flat
    await sr2b.aclose()


async def test_ac9_second_checkpoint_is_built_on_the_first():
    """AC9-r2: a second checkpoint's ``based_on`` is the first checkpoint's
    id, and the summarizer's input for it contains the first checkpoint's
    summary text."""
    store = InMemoryProvenanceStore()

    class _RecordingLLM(_SummaryLLM):
        def __init__(self, seqs, **kw):
            super().__init__(seqs, **kw)
            self.complete_requests: list[CompletionRequest] = []

        async def complete(self, request):
            self.complete_requests.append(request)
            return await super().complete(request)

    llm = _RecordingLLM([_text_events("a1")], repeat_last=True)
    sr2 = _make_sr2(llm, store=store, agent_name="miranda",
                    config=_summarizing_config())

    for i in range(4):
        await _run_turn(sr2, f"turn-{i} " + "x" * 60)

    cps = await store.get_session("s", layer=CONVERSATION_CHECKPOINT_LAYER)
    assert len(cps) == 2, "four 60-char turns produce two checkpoints"
    first, second = cps
    assert second.meta["based_on"] == first.id, (
        "the second checkpoint is based_on the first")

    assert len(llm.complete_requests) == 2
    second_input = "\n".join(
        getattr(b, "text", "")
        for m in llm.complete_requests[1].messages
        for b in m.content
    )
    assert "SUMMARY TEXT" in second_input, (
        "the second summarize call receives the first checkpoint's text")
    await sr2.aclose()


async def test_ac9_checkpoint_cut_never_splits_a_tool_pair():
    """AC9-r3: a kept-window boundary that would land between an
    assistant tool_use and its user tool_result moves so the pair stays
    together — here both stay in the kept window."""
    store = InMemoryProvenanceStore()
    # keep_tokens=18 covers the trailing a1/u2/a2 text plus the
    # tool_result message (1+15 tokens) but not the tool_use message
    # before it (5 tokens) — the naive cut would split the pair.
    config = _summarizing_config(token_budget=80, keep_tokens=18)
    llm = _SummaryLLM(
        [
            _text_events("a0"),
            [tool_use_event("tu1", "lookup", {"q": "alpha"}),
             StreamEvent(type="end")],
            _text_events("a1"),
            _text_events("a2"),
        ],
        repeat_last=True,
    )
    sr2 = _make_sr2(llm, store=store, agent_name="miranda", config=config)

    for i in range(3):
        await _run_turn(sr2, f"u{i} " + "x" * 60)

    cps = await store.get_session("s", layer=CONVERSATION_CHECKPOINT_LAYER)
    assert len(cps) == 2, f"expected two checkpoints: {[c.meta for c in cps]}"
    # Turn 1's summarize ended its span at the u1 input: the boundary
    # that would have put the tool_result at the head of the kept window
    # moved so the pair stayed together on one side of the cut.
    assert cps[0].meta["covers_through"] == [1, 2]
    # Turn 2's summarize absorbed the whole pair into the span —
    # covers_through lands on the result, never between use and result.
    assert cps[1].meta["covers_through"] == [1, 4]

    # The turn-2 request (compiled right after the first checkpoint)
    # carried the pair intact and adjacent in the kept window.
    request = llm.stream_calls[-1]
    pair = [
        (m.role, type(b).__name__)
        for m in request.messages for b in m.content
        if isinstance(b, (ToolUseBlock, ToolResultBlock))
    ]
    assert pair == [("assistant", "ToolUseBlock"),
                    ("user", "ToolResultBlock")], (
        f"the kept tail must hold the pair unseparated: {pair!r}")
    tool_uses = [
        b for m in request.messages for b in m.content
        if isinstance(b, ToolUseBlock)
    ]
    tool_results = [
        b for m in request.messages for b in m.content
        if isinstance(b, ToolResultBlock)
    ]
    assert [b.id for b in tool_uses] == ["tu1"]
    assert [b.tool_use_id for b in tool_results] == ["tu1"], (
        "a tool_result without its tool_use must never survive the cut")
    await sr2.aclose()
