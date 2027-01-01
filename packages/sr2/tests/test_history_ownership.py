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
from copy import deepcopy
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
    strip_history_pos,
    stub_executor,
    tool_use_event,
)
from sr2.config.models import (
    HistoryConfig,
    LayerConfig,
    PipelineConfig,
    ResolverConfig,
    ToolLoopLimitError,
    TransformerConfig,
)
from sr2.integrations.litellm import LiteLLMCallable
from sr2.models import Message, TextBlock, ToolResultBlock, ToolUseBlock
from sr2.orchestrator import (
    CONVERSATION_CHECKPOINT_LAYER,
    ConversationNotEmptyError,
    LoadResult,
    SR2,
    SESSION_REWIND_LAYER,
)
from sr2.pipeline.provenance import (
    TURN_ARCHIVE_LAYER,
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
    llm = SequentialMockLLM([
        [tool_use_event("tu1", "alpha")],
        [tool_use_event("tu2", "beta")],
        _text_events("done"),
        _text_events("continued"),
    ])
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
    assert [b.content for b in tool_results] == ["result_for_alpha", "result_for_beta"]
    assert [m.role for m in messages] == [
        "user", "assistant", "user", "assistant", "user", "assistant", "user"
    ]
    assert not hasattr(sr2, "seed_session"), "the seed seam must be gone"
    await sr2.aclose()


# ---------------------------------------------------------------------------
# AC2 — a second SR2 instance on the same store continues the conversation
# ---------------------------------------------------------------------------


async def test_ac2_new_instance_replays_turns_and_continues_numbering(tmp_path):
    """A second SQLite connection after restart reads complete turns in order."""
    path = tmp_path / "history.db"
    store = SQLiteProvenanceStore(db_path=path)
    await store.connect()
    try:
        a = _make_sr2(_tool_turn_llm(), store=store)
        for text in ("one", "two", "three"):
            await _run_turn(a, text)
        await a.aclose()
    finally:
        await store.close()

    reopened = SQLiteProvenanceStore(db_path=path)
    await reopened.connect()
    try:
        llm = MockLLM()
        b = _make_sr2(llm, store=reopened)
        await _run_turn(b, "four")
        messages = llm.stream_calls[-1].messages
        assert [m.role for m in messages] == ["user", "assistant"] * 4 + ["user"]
        assert [block.id for block in messages[1].content] == ["tu1", "tu2"]
        assert [block.tool_use_id for block in messages[2].content] == ["tu1", "tu2"]
        assert [block.text for m in messages for block in m.content if isinstance(block, TextBlock)] == [
            "one", "final answer", "two", "final answer", "three", "final answer", "four"
        ]
        entries = await reopened.get_session("s", layer="turn_archive")
        assert [e.meta["turn_seq"] for e in entries] == [0] * 6 + [1, 1, 2, 2, 3, 3]
        await b.aclose()
    finally:
        await reopened.close()


# ---------------------------------------------------------------------------
# AC3 — another instance advances the same conversation
# ---------------------------------------------------------------------------


async def test_ac3_second_instance_reaches_the_next_request_via_rebuild():
    """AC3-r1: B's appended turn lands in A's next compiled request."""
    store = InMemoryProvenanceStore()
    llm_a = MockLLM()
    a = _make_sr2(llm_a, store=store, agent_name="miranda")
    await _run_turn(a, "a-one")

    llm_b = MockLLM()
    b = _make_sr2(llm_b, store=store, agent_name="miranda")
    await _run_turn(b, "b-one")
    await b.aclose()

    await _run_turn(a, "a-two")
    final_text = " ".join(
        getattr(block, "text", "")
        for message in llm_a.stream_calls[-1].messages
        for block in message.content
    )
    assert final_text == "a-one Hello world b-one Hello world a-two"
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
    store.conversation_index = AsyncMock(wraps=store.conversation_index)

    await _run_turn(sr2, "two")

    get_session.assert_not_awaited()
    conversation_head.assert_awaited_once_with("s")
    assert await sr2.load() == LoadResult(4, interrupted=False, failed=False)
    get_session.assert_not_awaited()
    store.conversation_index.assert_not_awaited()
    await sr2.aclose()


@pytest.mark.parametrize("with_resolver", [True, False])
@pytest.mark.parametrize("unreadable_tail", [True, False])
async def test_reset_between_failed_reads_invalidates_even_outage_history(
    monkeypatch, with_resolver, unreadable_tail
):
    config = make_minimal_config()
    if not with_resolver:
        config.layers[1].resolvers = [config.layers[1].resolvers[1]]
    store = InMemoryProvenanceStore()
    llm = MockLLM()
    sr2 = _make_sr2(llm, store=store, config=config)
    other = _make_sr2(MockLLM(), store=store)
    outage = AsyncMock(side_effect=OSError("head unavailable"))
    with monkeypatch.context() as fault:
        fault.setattr(store, "conversation_head", outage)
        if unreadable_tail:
            fault.setattr(store, "conversation_index", AsyncMock(side_effect=OSError("no tail")))
        await _run_turn(sr2, "before reset")
    await other.reset()
    with monkeypatch.context() as fault:
        fault.setattr(store, "conversation_head", outage)
        assert await sr2.load() == LoadResult(0, interrupted=False, failed=True)
        assert sr2.conversation() == []
        await _run_turn(sr2, "after reset")
    assert [b.text for m in llm.stream_calls[-1].messages for b in m.content] == ["after reset"]
    assert await sr2.load() == LoadResult(2, interrupted=False, failed=False)
    assert [b.text for m in sr2.conversation() for b in m.content] == ["after reset", "Hello world"]
    await other.aclose()
    await sr2.aclose()


async def test_unknown_archive_position_prevents_writes_and_rewinds(monkeypatch):
    store = InMemoryProvenanceStore()
    llm = MockLLM()
    sr2 = _make_sr2(llm, store=store)
    await _run_turn(sr2, "old")
    head = await store.conversation_head("s")
    with monkeypatch.context() as fault:
        fault.setattr(store, "conversation_head", AsyncMock(side_effect=OSError("head unavailable")))
        fault.setattr(store, "conversation_index", AsyncMock(side_effect=OSError("tail unavailable")))
        await _run_turn(sr2, "outage")
        assert [b.text for m in llm.stream_calls[-1].messages for b in m.content] == ["outage"]
        assert [b.text for m in sr2.conversation() for b in m.content] == ["outage", "Hello world"]
        assert await sr2.retract_last_turn() is None
        with pytest.raises(RuntimeError, match="reset"):
            await sr2.reset()
    assert await store.conversation_head("s") == head
    await _run_turn(sr2, "healthy")
    assert [b.text for m in llm.stream_calls[-1].messages for b in m.content] == [
        "old", "Hello world", "healthy"
    ]
    entries = await store.get_session("s", layer="turn_archive")
    assert [(e.meta["turn_seq"], e.meta["seq"]) for e in entries] == [
        (0, 0), (0, 1), (1, 2), (1, 3)
    ]
    await sr2.aclose()


async def test_retry_does_not_return_input_when_rewind_cannot_be_written(monkeypatch):
    store = InMemoryProvenanceStore()
    sr2 = _make_sr2(MockLLM(), store=store)
    await _run_turn(sr2, "old")
    head = await store.conversation_head("s")
    with monkeypatch.context() as fault:
        fault.setattr(store, "write", AsyncMock(side_effect=OSError("rewind write failed")))
        with pytest.raises(OSError, match="rewind write failed"):
            await sr2.retract_last_turn()
    assert await store.conversation_head("s") == head
    assert await sr2.load() == LoadResult(2, False, False)
    await sr2.aclose()


async def test_reset_uses_verified_numbering_even_when_head_read_fails(monkeypatch):
    store = InMemoryProvenanceStore()
    sr2 = _make_sr2(MockLLM(), store=store)
    await _run_turn(sr2, "local")
    other = _make_sr2(MockLLM(), store=store)
    await _run_turn(other, "foreign")
    with monkeypatch.context() as fault:
        fault.setattr(store, "conversation_head", AsyncMock(side_effect=OSError("head unavailable")))
        await sr2.reset()
    rewind, = await store.get_session("s", layer=SESSION_REWIND_LAYER)
    assert rewind.meta["through_turn_seq"] == 1
    assert await other.load() == LoadResult(0, interrupted=False, failed=False)
    assert other.conversation() == sr2.conversation() == []
    await other.aclose()
    await sr2.aclose()


@pytest.mark.parametrize("action", ["reset", "retract_last_turn"])
async def test_failed_rebuild_after_rewind_invalidates_loaded_history(action, monkeypatch):
    store = InMemoryProvenanceStore()
    llm = MockLLM()
    sr2 = _make_sr2(llm, store=store)
    await _run_turn(sr2, "rewound")
    read_session = store.get_session

    async def fail_after_rewind(session):
        if await read_session(session, layer=SESSION_REWIND_LAYER):
            raise OSError("rewind refresh unavailable")
        return await read_session(session)

    with monkeypatch.context() as fault:
        fault.setattr(store, "get_session", fail_after_rewind)
        with pytest.raises(OSError, match="rewind refresh unavailable"):
            await getattr(sr2, action)()
    assert sr2.conversation() == []
    await _run_turn(sr2, "healthy")
    assert [b.text for m in llm.stream_calls[-1].messages for b in m.content] == ["healthy"]
    await sr2.aclose()


# ---------------------------------------------------------------------------
# AC4 — native messages and post-failure provider requests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_sequence", [True, False])
async def test_ac4_native_and_legacy_messages_retain_order_and_boundaries(with_sequence):
    store = InMemoryProvenanceStore()
    inputs = [
        Message(role="user", content=[TextBlock(text="first")]),
        Message(role="user", content=[TextBlock(text="next")]),
        Message(role="assistant", content=[TextBlock(text="one")]),
        Message(role="assistant", content=[TextBlock(text="two")]),
    ]
    for seq, message in enumerate(inputs):
        await store.write(Entry(
            id=str(seq), content=message, sources=(),
            origin=EntryOrigin(kind="resolver", name="turn_archivist"),
            layer="turn_archive", session_id="s",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            meta={"turn_seq": 0, "seq": seq} if with_sequence else {"turn_seq": 0},
        ))
    first = _make_sr2(_tool_turn_llm(), store=store, agent_name="miranda")
    await _run_turn(first, "look up")
    assert strip_history_pos(first.conversation()[:4]) == inputs
    entries = await store.get_session("s", layer="turn_archive")
    assert [e.meta["author"] for e in entries[4:]] == ["user"] + ["miranda"] * 5
    await first.aclose()

    llm = MockLLM()
    fresh = _make_sr2(llm, store=store, agent_name="miranda")
    await _run_turn(fresh, "again")
    messages = strip_history_pos(llm.stream_calls[-1].messages)
    assert messages[:4] == inputs
    assert [m.role for m in messages[4:]] == ["user", "assistant", "user", "assistant", "user"]
    assert [b.id for b in messages[5].content] == ["tu1", "tu2"]
    assert [(b.tool_use_id, b.content) for b in messages[6].content] == [
        ("tu1", "result_for_lookup"), ("tu2", "result_for_lookup")
    ]
    assert [messages[i].content[0].text for i in (4, 7, 8)] == [
        "look up", "final answer", "again"
    ]
    await fresh.aclose()


@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError, ToolLoopLimitError])
async def test_ac4_next_question_reaches_litellm_after_tool_work(failure):
    class ScriptedModel:
        def __init__(self):
            self.requests = []

        async def stream(self, request):
            self.requests.append(request)
            if len(self.requests) == 1:
                yield tool_use_event("first", "alpha")
                yield tool_use_event("second", "beta")
            elif len(self.requests) == 2:
                if failure is RuntimeError:
                    raise RuntimeError("model unavailable")
                if failure is TimeoutError:
                    await asyncio.Event().wait()
                yield tool_use_event("never-ran", "over-limit")
            else:
                yield StreamEvent(type="text", text="resumed")
            yield StreamEvent(type="end")

    model = ScriptedModel()
    config = make_minimal_config()
    config.llm_timeout_seconds = 0.1
    config.max_tool_iterations = 1
    sr2 = _make_sr2(model, config=config)
    try:
        with pytest.raises(failure):
            await _run_turn(sr2, "run tools")
        await _run_turn(sr2, "fresh question")
        wire = LiteLLMCallable("test")._build_messages(model.requests[2])
        assert [m["role"] for m in wire] == [
            "system", "user", "assistant", "tool", "tool", "user"
        ]
        assert [call["id"] for call in wire[2]["tool_calls"]] == ["first", "second"]
        assert wire[3:] == [
            {"role": "tool", "tool_call_id": "first", "content": "result_for_alpha"},
            {"role": "tool", "tool_call_id": "second", "content": "result_for_beta"},
            {"role": "user", "content": "fresh question"},
        ]
        assert strip_history_pos(sr2.conversation())[-2].content == make_user_input("fresh question")
    finally:
        await sr2.aclose()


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
    assert [(e.meta["turn_seq"], e.meta["seq"]) for e in entries] == [
        (0, 0), (0, 1), (0, 2), (0, 3)
    ]
    user = Message(role="user", content=[TextBlock(text="go")])
    use = ToolUseBlock(id="tu1", name="lookup", input={"q": "x"})
    result = ToolResultBlock(tool_use_id="tu1", content="result_for_lookup")
    cancelled = Message(role="assistant", content=[TextBlock(text=marker)])
    assert [e.content for e in entries] == [user, use, result, cancelled]
    assert strip_history_pos(history) == [
        user,
        Message(role="assistant", content=[use]),
        Message(role="user", content=[result]),
        cancelled,
    ]

    # The next request must not run two user messages together.
    await _run_turn(sr2, "after")
    roles = [m.role for m in llm.stream_calls[-1].messages]
    for prev, cur in zip(roles, roles[1:]):
        assert not (prev == "user" and cur == "user"), (
            f"adjacent user messages in rebuilt request: {roles}")
    await sr2.aclose()


@pytest.mark.parametrize("stage", ["head", "archive"])
async def test_ac5_cancel_before_input_archived_writes_nothing(stage, monkeypatch):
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

    entered = asyncio.Event()

    async def pause(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as scoped:
        if stage == "head":
            scoped.setattr(store, "conversation_head", pause)
        else:
            scoped.setattr(store, "write", pause)
        task = asyncio.create_task(_collect(sr2.turn(make_user_input("never archived"))))
        await asyncio.wait_for(entered.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    archived_after = await store.get_session("s", layer="turn_archive")
    assert archived_after == archived_before, (
        "no marker entry and no partial turn may reach the archive")
    history_after = [
        (m.role, [getattr(b, "text", "") for b in m.content])
        for m in sr2.conversation()
    ]
    assert history_after == history_before, (
        "the cancelled marker must not appear after the previous turn")
    await _run_turn(sr2, "next")
    assert [(m.role, m.content[0].text) for m in llm.stream_calls[-1].messages] == [
        ("user", "done turn"), ("assistant", "Hello world"), ("user", "next")
    ]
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
    assert await sr2.load() == LoadResult(2, interrupted=True, failed=False)
    await _run_turn(sr2, "continue")
    assert await sr2.load() == LoadResult(4, interrupted=False, failed=False)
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
    before = {e.id: deepcopy(e) for e in await store.get_session("s")}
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
    assert cp.meta["based_on"] is None
    assert cp.meta["prompt_position"] == [0, 0]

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


async def test_ac10_retry_and_history_views_never_mutate_the_original_archive():
    store = InMemoryProvenanceStore()
    sr2 = _make_sr2(MockLLM(), store=store)
    try:
        await _run_turn(sr2, "retry me")
        original = (await store.get_session("s", layer="turn_archive"))[0]
        snapshot = original.content.model_dump()

        view = sr2.conversation()
        view[0].content[0].text = "edited"
        view[0].content[0].meta["history_pos"][0] = 99
        untouched = sr2.conversation()[0].content[0]
        assert untouched.text == "retry me"
        assert untouched.meta["history_pos"] == [0, 0]

        blocks = await sr2.retract_last_turn()
        assert blocks is not None
        await _collect(sr2.turn(blocks))
        assert sr2.conversation()[0].content[0].meta["history_pos"] == [1, 2]
        assert (await store.get(original.id)).content.model_dump() == snapshot
    finally:
        await sr2.aclose()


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
    assert await sr2.load() == LoadResult(2, interrupted=False, failed=False)
    await _run_turn(sr2, "now")

    messages = llm.stream_calls[-1].messages
    flat = "\n".join(
        getattr(b, "text", "") for m in messages for b in m.content
    )
    assert "backlog-q" in flat and "backlog-a" in flat
    # Imported assistant text is rendered as own — no author prefix.
    assert "miranda: backlog-a" not in flat

    before = await store.get_session("s")
    assert [e.meta["author"] for e in before if e.layer == "turn_archive"] == [
        "user", "miranda", "user", "miranda"
    ]
    with pytest.raises(ConversationNotEmptyError):
        await sr2.import_history([
            Message(role="user", content=[TextBlock(text="late")])
        ])
    assert await store.get_session("s") == before
    assert "late" not in "\n".join(
        getattr(b, "text", "")
        for m in sr2.conversation() for b in m.content
    )
    await sr2.aclose()


async def test_best_effort_archive_failures_keep_backlog_and_live_turn(caplog):
    store = InMemoryProvenanceStore()
    store.write = AsyncMock(side_effect=OSError("unavailable"))
    sr2 = _make_sr2(MockLLM(), store=store)
    await sr2.import_history([Message(role="assistant", content=[TextBlock(text="backlog")])])
    await _run_turn(sr2, "live")
    assert [(m.role, m.content[0].text) for m in sr2.conversation()] == [
        ("assistant", "backlog"), ("user", "live"), ("assistant", "Hello world")
    ]
    assert "turn archive write failed" in caplog.text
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
    await b.write(_entry("a3", CONVERSATION_CHECKPOINT_LAYER, 2))
    await a.write(_entry("z4", "unrelated", 3))

    head = await a.conversation_head("s")
    assert head == "a3", "conversation_head follows append order at equal timestamps"
    assert [e.id for e in await a.get_session("s")] == ["e1", "e2", "a3", "z4"]


# ---------------------------------------------------------------------------
# AC8 — live and restored requests reuse the same protected prompt and summary
# ---------------------------------------------------------------------------


def _pressure_config():
    config = _summarizing_config(token_budget=110, keep_tokens=36)
    config.layers[1].transformers[0].subscriptions[0].event = "token_threshold"
    return config


class _RecordingSummaryLLM(_SummaryLLM):
    def __init__(self, *answers, summary="summary one"):
        super().__init__([_text_events(a) for a in answers], repeat_last=True)
        self.summary = summary
        self.summary_inputs = []

    async def complete(self, request):
        from conftest import make_completion_response

        text = request.messages[0].content[0].text
        transcript = text.split("<transcript>\n", 1)[1].rsplit("\n</transcript>", 1)[0]
        self.summary_inputs.append(transcript)
        return make_completion_response(self.summary)


async def test_failed_refresh_discards_summary_backoff_and_never_checkpoints_partial_history(monkeypatch):
    store = InMemoryProvenanceStore()
    llm = _RecordingSummaryLLM("a" * 180, "tail", "b" * 180, "reply", summary="")
    sr2 = _make_sr2(llm, store=store, config=_pressure_config())
    await _run_turn(sr2, "original")
    await _run_turn(sr2, "x" * 60)
    assert llm.summary_inputs == ["assistant: " + "a" * 180]
    llm.summary = "partial summary"
    with monkeypatch.context() as fault:
        fault.setattr(store, "conversation_head", AsyncMock(side_effect=OSError("head unavailable")))
        await _run_turn(sr2, "fresh")
        await _run_turn(sr2, "y" * 60)
    assert llm.summary_inputs == ["assistant: " + "a" * 180, "assistant: " + "b" * 180]
    assert await store.get_session("s", layer=CONVERSATION_CHECKPOINT_LAYER) == []
    assert await sr2.load() == LoadResult(8, interrupted=False, failed=False)
    assert [b.text for m in sr2.conversation() for b in m.content] == [
        "original", "a" * 180, "x" * 60, "tail", "fresh", "b" * 180, "y" * 60, "reply"
    ]
    await sr2.aclose()


@pytest.mark.parametrize("strategy", ["keep_within_tokens", "keep_last_n"])
async def test_ac8_live_and_rebuilt_requests_keep_prompt_summary_and_tail_once(strategy):
    store = InMemoryProvenanceStore()
    llm = _RecordingSummaryLLM("a" * 180, "answer")
    config = _pressure_config()
    config.layers[1].transformers[0].config.update(keep_strategy=strategy, keep_last_n=1)
    live = _make_sr2(llm, store=store, agent_name="miranda", config=config)
    await _run_turn(live, "prompt")
    await _run_turn(live, "b" * 60)
    assert len(llm.summary_inputs) == 1
    expected = [
        ("user", "prompt"),
        ("user", "[Summary of 1 earlier messages]\n\nsummary one"),
        ("user", "b" * 60),
        ("assistant", "answer"),
    ]
    await _run_turn(live, "short")
    assert len(llm.summary_inputs) == 1
    assert [(m.role, b.text) for m in llm.stream_calls[-1].messages for b in m.content] == (
        expected + [("user", "short")]
    )
    await live.aclose()

    second = _RecordingSummaryLLM("reply")
    fresh = _make_sr2(second, store=store, agent_name="miranda", config=config)
    await _run_turn(fresh, "next")
    assert second.summary_inputs == []
    assert [(m.role, b.text) for m in second.stream_calls[-1].messages for b in m.content] == (
        expected + [("user", "short"), ("assistant", "answer"), ("user", "next")]
    )
    await fresh.aclose()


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
        "cp-first-alphabetically", (1, 1), based_on="cp-early"))
    tied = _make_sr2(MockLLM(), store=store, agent_name="miranda")
    await tied.load()
    flat = "\n".join(
        getattr(b, "text", "")
        for m in tied.conversation() for b in m.content
    )
    assert "CP cp-first-alphabetically" in flat, "latest append wins even at equal timestamps"
    assert "CP cp-late" not in flat
    await tied.aclose()

    # Retract turn 1: both tied checkpoints cover a rewound turn and are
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
    assert "CP cp-first-alphabetically" not in flat
    await sr2b.aclose()


# ---------------------------------------------------------------------------
# sr2-196 — resolver bookkeeping never edits a stored entry nor leaks into a
# persisted layer payload (charter: the provenance store is append-only)
# ---------------------------------------------------------------------------


def _stored_history_pos_hits(entries) -> list[tuple[str, str]]:
    """(entry_id, layer) for every stored entry whose payload carries
    ``history_pos`` in a block's meta. The expected outcome of AC1/AC2 is
    that this list stays empty."""
    hits: list[tuple[str, str]] = []
    for entry in entries:
        payload = entry.content
        blocks = (
            payload.content
            if isinstance(payload, Message)
            else [payload]
        )
        if any("history_pos" in getattr(block, "meta", {}) for block in blocks):
            hits.append((entry.id, entry.layer))
    return hits


async def test_sr2_196_ac1_r1_rebuild_leaves_stored_entries_byte_identical():
    """AC1-r1: one text turn, snapshot, ``SR2.load()``, snapshot again —
    equal entry-for-entry by id, and no stored block meta carries
    ``history_pos``."""
    store = InMemoryProvenanceStore()
    sr2 = _make_sr2(MockLLM(), store=store)
    try:
        await _run_turn(sr2, "pin me")
        before = {e.id: deepcopy(e) for e in await store.get_session("s")}
        assert before, "the turn must have archived something"

        assert await sr2.load() == LoadResult(2, interrupted=False, failed=False)

        after = {e.id: e for e in await store.get_session("s")}
        assert set(after) == set(before), "rebuild must append nothing"
        for eid, old in before.items():
            assert after[eid] == old, (
                f"stored entry {eid} was edited by the rebuild resolver")
        assert _stored_history_pos_hits(await store.get_session("s")) == []
    finally:
        await sr2.aclose()


async def test_sr2_196_ac1_r2_bare_tool_block_entries_gain_no_history_pos():
    """AC1-r2: a tool-loop turn archives bare ToolUseBlock/ToolResultBlock
    entries; a rebuild leaves them byte-identical and unstamped."""
    store = InMemoryProvenanceStore()
    llm = _tool_turn_llm()
    sr2 = _make_sr2(llm, store=store, tool_executor=stub_executor)
    try:
        await _run_turn(sr2, "look up alpha and beta")
        bare = [
            e for e in await store.get_session("s")
            if isinstance(e.content, (ToolUseBlock, ToolResultBlock))
        ]
        assert [type(e.content).__name__ for e in bare] == [
            "ToolUseBlock", "ToolUseBlock", "ToolResultBlock", "ToolResultBlock"
        ], "the tool loop must archive bare tool blocks"
        before = {e.id: deepcopy(e) for e in await store.get_session("s")}

        # 4 rendered messages: the 6 bare entries regroup as
        # user input, assistant(tool_use x2), user(tool_result x2), final text.
        assert await sr2.load() == LoadResult(4, interrupted=False, failed=False)

        after = {e.id: e for e in await store.get_session("s")}
        assert set(after) == set(before)
        for eid, old in before.items():
            assert after[eid] == old, (
                f"bare tool-block entry {eid} was edited by the rebuild")
        assert _stored_history_pos_hits(await store.get_session("s")) == []
    finally:
        await sr2.aclose()


async def test_sr2_196_ac1_r3_head_changed_rebuild_writes_nothing_to_store():
    """AC1-r3: another instance appends, so the next turn rebuilds from a
    changed head; the rebuild leaves every stored entry unchanged."""
    store = InMemoryProvenanceStore()
    llm_a = MockLLM()
    a = _make_sr2(llm_a, store=store, agent_name="miranda")
    await _run_turn(a, "a-one")

    b = _make_sr2(MockLLM(), store=store, agent_name="miranda")
    await _run_turn(b, "b-one")
    await b.aclose()

    before = {e.id: deepcopy(e) for e in await store.get_session("s")}
    await _run_turn(a, "a-two")

    # The AC3 shape really did run: B's turn reached A's request via rebuild.
    final_text = " ".join(
        getattr(block, "text", "")
        for message in llm_a.stream_calls[-1].messages
        for block in message.content
    )
    assert final_text == "a-one Hello world b-one Hello world a-two"

    after = {e.id: e for e in await store.get_session("s")}
    # B's appended entries are the only difference; nothing pre-existing moved.
    for eid, old in before.items():
        assert eid in after, f"entry {eid} vanished across the rebuild"
        assert after[eid] == old, (
            f"entry {eid} was edited by the head-changed rebuild")
    assert _stored_history_pos_hits(
        [e for e in after.values() if e.id in before]
    ) == []
    await a.aclose()


async def test_sr2_196_ac1_r4_interrupted_render_touches_no_stored_entry():
    """AC1-r4: rebuilding a dangling tool_use turn adds the interrupted
    marker to history only — no stored entry gains ``history_pos`` and the
    entry count is unchanged."""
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
    before = {e.id: deepcopy(e) for e in await store.get_session("s")}

    sr2 = _make_sr2(MockLLM(), store=store)
    try:
        result = await sr2.load()
        assert result.interrupted is True, "fixture must still be the dangling case"

        after = {e.id: e for e in await store.get_session("s")}
        assert set(after) == set(before), "the interrupted close writes nothing"
        for eid, old in before.items():
            assert after[eid] == old, (
                f"interrupted-marker render edited stored entry {eid}")
        assert _stored_history_pos_hits(await store.get_session("s")) == []
    finally:
        await sr2.aclose()


async def test_sr2_196_ac2_r1_no_history_pos_outside_the_checkpoint_layer():
    """AC2-r1: a live turn fires the summarizer (checkpoint appended), then
    a fresh instance rebuilds — no persisted entry outside
    ``conversation_checkpoint`` carries ``history_pos``, and the
    checkpoint's own meta keys are unchanged.

    The frame provider is what gives the pipeline layers' entries this session
    id (``Engine.set_session_frame``); without one they land under "default"
    and this bead's session-scoped read could not see them at all.
    """
    def frame(_origin: str) -> str:
        return "s"

    store = InMemoryProvenanceStore()
    live = _make_sr2(
        _RecordingSummaryLLM("a" * 180, "tail"),
        store=store,
        agent_name="miranda",
        config=_pressure_config(),
        active_frame_provider=frame,
    )
    await _run_turn(live, "prompt")
    await _run_turn(live, "b" * 60)
    checkpoints = await store.get_session("s", layer=CONVERSATION_CHECKPOINT_LAYER)
    assert len(checkpoints) == 1, "the summarizer must have appended a checkpoint"
    # The frame really is active: the session/input layers wrote into "s".
    pipeline_layers = {
        e.layer for e in await store.get_session("s")
        if e.layer not in (TURN_ARCHIVE_LAYER, CONVERSATION_CHECKPOINT_LAYER)
    }
    assert {"session", "input"} <= pipeline_layers, (
        f"the session/input layers must persist into this session: "
        f"{sorted(pipeline_layers)}")
    await live.aclose()

    fresh = _make_sr2(MockLLM(), store=store, agent_name="miranda",
                      config=_pressure_config(), active_frame_provider=frame)
    try:
        await fresh.load()
        offenders = _stored_history_pos_hits(await store.get_session("s"))
        assert offenders == [], (
            f"resolver bookkeeping leaked into persisted payloads: {offenders}")
        for cp in await store.get_session("s",
                                          layer=CONVERSATION_CHECKPOINT_LAYER):
            assert cp.content.meta == {}, (
                "rendering must not stamp the stored checkpoint block")
            assert set(cp.meta) == {
                "covers_through", "prompt_position", "based_on", "author",
            }, f"checkpoint meta keys changed: {cp.meta!r}"
    finally:
        await fresh.aclose()


async def test_sr2_196_ac2_r2_post_checkpoint_turn_writes_clean_entries():
    """AC2-r2: after the checkpoint, a further turn re-synthesizes session
    entries from live blocks; those freshly written entries carry no
    ``history_pos`` either."""
    def frame(_origin: str) -> str:
        return "s"

    store = InMemoryProvenanceStore()
    live = _make_sr2(
        _RecordingSummaryLLM("a" * 180, "tail", "c" * 144, "reply"),
        store=store,
        agent_name="miranda",
        config=_pressure_config(),
        active_frame_provider=frame,
    )
    try:
        await _run_turn(live, "prompt")
        await _run_turn(live, "b" * 60)
        checkpoint_ids = {
            e.id for e in await store.get_session("s",
                                                  layer=CONVERSATION_CHECKPOINT_LAYER)
        }
        assert checkpoint_ids, "the summarizer must have appended a checkpoint"

        await _run_turn(live, "c" * 144)

        written_after = [
            e for e in await store.get_session("s") if e.id not in checkpoint_ids
        ]
        session_written = [
            e for e in written_after
            if e.layer in ("session", "input", "summarization")
        ]
        assert session_written, (
            "the post-checkpoint turn must write session-layer entries")
        offenders = _stored_history_pos_hits(written_after)
        assert offenders == [], (
            f"live stamped blocks leaked into the session-layer payload: {offenders}")
    finally:
        await live.aclose()


async def test_sr2_196_ac2_r3_tool_loop_persists_no_history_pos():
    """AC2-r3: a tool-loop turn archives bare tool blocks and re-synthesizes
    session entries from the live stamped blocks; no persisted entry carries
    ``history_pos`` while the live conversation still does."""
    def frame(_origin: str) -> str:
        return "s"

    store = InMemoryProvenanceStore()
    sr2 = _make_sr2(_tool_turn_llm(), store=store, tool_executor=stub_executor,
                    active_frame_provider=frame)
    try:
        await _run_turn(sr2, "look up alpha and beta")
        offenders = _stored_history_pos_hits(await store.get_session("s"))
        assert offenders == [], (
            f"resolver bookkeeping leaked into persisted payloads: {offenders}")
        # Not vacuous: the live view still carries the positions a later
        # summarize reads back (FR 7).
        assert any(
            "history_pos" in block.meta
            for message in sr2.conversation() for block in message.content
        ), "the live conversation must still carry history_pos"
    finally:
        await sr2.aclose()


async def test_ac9_second_checkpoint_after_restart_uses_actual_parent():
    from dataclasses import replace

    store = InMemoryProvenanceStore()
    llm = _RecordingSummaryLLM("a" * 180, "tail")
    first = _make_sr2(llm, store=store, agent_name="miranda", config=_pressure_config())
    await _run_turn(first, "prompt")
    await _run_turn(first, "b" * 60)
    await first.aclose()
    parent, = await store.get_session("s", layer=CONVERSATION_CHECKPOINT_LAYER)
    assert parent.meta["covers_through"] == [0, 1]
    # Latest append covers less, so it must neither render nor become the parent.
    await store.write(replace(
        parent, id="shorter", created_at=datetime.now(timezone.utc),
        content=TextBlock(text="shorter summary"),
        meta={**parent.meta, "covers_through": [0, 0]},
    ))
    restart = _RecordingSummaryLLM("answer", summary="summary two")
    second = _make_sr2(restart, store=store, agent_name="miranda", config=_pressure_config())
    await _run_turn(second, "c" * 144)
    assert restart.summary_inputs == [
        "user: [Summary of 1 earlier messages]\n\nsummary one\n\nuser: " +
        "b" * 60 + "\n\nassistant: tail"
    ]
    checkpoints = await store.get_session("s", layer=CONVERSATION_CHECKPOINT_LAYER)
    assert len(checkpoints) == 3
    assert checkpoints[-1].meta["based_on"] == parent.id
    assert checkpoints[-1].meta["covers_through"] == [1, 3]
    await second.aclose()

    last = _RecordingSummaryLLM("done")
    third = _make_sr2(last, store=store, agent_name="miranda", config=_pressure_config())
    await _run_turn(third, "?")
    assert last.summary_inputs == []
    assert [(m.role, b.text) for m in last.stream_calls[-1].messages for b in m.content] == [
        ("user", "prompt"),
        ("user", "[Summary of 3 earlier messages]\n\nsummary two"),
        ("user", "c" * 144),
        ("assistant", "answer"),
        ("user", "?"),
    ]
    await third.aclose()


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
