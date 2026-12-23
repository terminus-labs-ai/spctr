"""sr2-93 / AC2 — Exact durable turn archive (unit layer).

Cage for FR3 ("SR2 MUST append the complete event sequence it receives for
each turn: user input, assistant outputs, tool calls, and tool results in
order", "Exact means the payload received by SR2") and AC2 ("the ordered
user, assistant, tool-use, and SR2-visible tool-result payloads survive
store close/reopen and reproduce the turn event sequence exactly, including
truncation markers").

Case-table rows covered here: AC2-r1, r2, r3, r4, r7, r8, r9, plus the
sr2-138 received-payload rows (AC2-r7-recv-r1..r4, TW-r1, RG-r1).
Rows AC2-r5 (causal fields) and AC2-r6 (lineage) live in
tests/pipeline/test_provenance_lineage.py.

Read surface FIXED by the orchestrator amendment (design decision c):

    from sr2.pipeline.provenance import read_turn_archive
    read_turn_archive(store, session_id, turn_seq) -> list[Entry]

    Filters layer == "turn_archive" and meta["turn_seq"], returns the
    entries ordered by the durable per-turn meta["seq"]. There is no
    ProvenanceStore protocol change.

Entry-shape facts fixed by the amendment that these tests assert:

    layer == "turn_archive"; session_id == SR2.session_id;
    meta["turn_seq"], monotonic meta["seq"];
    reason USER_INPUT / ASSISTANT_OUTPUT / TOOL_USE / TOOL_RESULT;
    one Entry per payload item — user input -> Message(role="user"),
    each assistant iteration and the final output -> Message(role=
    "assistant"), each ToolUseBlock / ToolResultBlock -> the block itself
    (payload verbatim, upstream truncation markers included). Iterations with no
    SR2-visible text may be omitted (the archive holds what SR2 saw — an
    iteration that produced no text has no text payload to record).

Control events (retry, finish_reason, iteration_complete, repeat_guard,
layer truncation warnings, error) are NOT archived (spec R1); guard-stop
and forced-final-answer endings still archive their executed tool calls/
results and the forced final assistant output.

Grounding rules honored here:
  - Tests drive only public APIs: SR2.turn(), the provenance store, and
    read_turn_archive as fixed above. conftest helpers are reused unedited.
  - Mechanism is NOT pinned: how seq is persisted in SQLite, private class
    names, and the writing component's location are the implementer's
    choice. Only the read-back sequence, payload equality, durability, and
    ordering are asserted.
  - ``read_turn_archive`` is resolved through module attribute access, so
    the helper stays green once implemented and a missing helper fails
    per-test instead of breaking collection.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Import the shared helpers the same way sibling test modules do
# (``from conftest import ...``): the tests/ root must be importable even
# when pytest is invoked with only these test paths.
_TESTS_ROOT = Path(__file__).resolve().parents[1]
if str(_TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TESTS_ROOT))

from ulid import ULID as _ULID

import sr2.pipeline.provenance as prov
from sr2.config.models import PipelineConfig
from sr2.models import (
    Message,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.protocols.llm import StreamEvent
from conftest import (
    SequentialMockLLM,
    make_minimal_config,
    make_user_input,
    strip_history_pos,
    tool_use_event,
)


# ---------------------------------------------------------------------------
# Read-surface accessor — module attribute access, NOT a module-level import,
# so the missing helper fails per-test instead of breaking collection.
# ---------------------------------------------------------------------------


def read_turn_archive(store, session_id: str, turn_seq: int) -> list:
    """The amendment-fixed read surface (see module docstring)."""
    fn = prov.read_turn_archive
    return fn(store, session_id, turn_seq)


# ---------------------------------------------------------------------------
# Payload comparison — content equality tolerant of pydantic models and of
# the SQLite JSON round-trip (which may return list-typed content).
# ---------------------------------------------------------------------------


def _content_equal(a, b) -> bool:
    # ``history_pos`` is live-history bookkeeping stamped on the
    # SR2-visible objects after the archive write; the stored payload
    # stays clean, so normalize both sides before comparing.
    a = strip_history_pos(a)
    b = strip_history_pos(b)
    if a == b:
        return True
    try:
        return a.model_dump() == b.model_dump()
    except (AttributeError, TypeError, ValueError):
        return False


def _assert_payload_equal(archived, expected, *, where: str) -> None:
    assert _content_equal(archived, expected), (
        f"{where}: archived content {archived!r} does not equal the "
        f"SR2-visible payload item {expected!r}"
    )


def _assert_message_text(entry, role: str, expected_text: str, *, where: str) -> None:
    """Assert an archived assistant/user entry: a Message with the given role
    carrying the concatenated SR2-visible text for that event.

    Whether the archived Message holds a single TextBlock or (after the
    SQLite round-trip) an equivalent text payload is not pinned — text
    equality is what AC2 fixes.
    """
    content = entry.content
    assert isinstance(content, Message), (
        f"{where}: expected a Message content, got {content!r}"
    )
    assert content.role == role, (
        f"{where}: expected role {role!r}, got {content.role!r}"
    )
    blocks = content.content if isinstance(content.content, list) else []
    text = "".join(b.text for b in blocks if isinstance(b, TextBlock))
    assert text == expected_text, (
        f"{where}: expected archived text {expected_text!r}, got {text!r}"
    )


# ---------------------------------------------------------------------------
# SR2 drivers — turn-driven through the public orchestrator API only
# ---------------------------------------------------------------------------


def _config(**pipeline_kwargs: Any) -> PipelineConfig:
    """Minimal two-layer config, optionally overridden (e.g. repeat_guard=).

    Built via model_copy: PipelineConfig does not accept a round-tripped
    dump (RepeatGuardConfig has no public alias), and copy keeps every
    untouched field exactly as make_minimal_config() defines it.
    """
    base: PipelineConfig = make_minimal_config()
    if pipeline_kwargs:
        base = base.model_copy(update=pipeline_kwargs)
    return base


def _build_sr2(
    *,
    llm,
    store,
    tool_executor=None,
    session_id: str | None = None,
    pipeline_config: PipelineConfig | None = None,
    **pipeline_kwargs,
):
    """SR2 wired to the minimal config; *llm* may be a factory called with
    the turn's scripted executor (for drivers that build both together).

    ``pipeline_config`` takes precedence over *pipeline_kwargs* when given
    (needed for fields like ``tripwire`` where a dict through
    ``model_copy(update=...)`` skips validation and stays a dict)."""
    from sr2.orchestrator import SR2

    resolved = llm(tool_executor) if callable(llm) else llm
    return SR2(
        pipeline_config=pipeline_config if pipeline_config is not None else _config(**pipeline_kwargs),
        llm={"default": resolved},
        token_counter=CharacterTokenCounter(),
        provenance_store=store,
        session_id=session_id,
        tool_executor=tool_executor,
    )


def _visible_results(events: list[StreamEvent]) -> list[ToolResultBlock]:
    """The SR2-visible tool-result blocks, in occurrence order.

    These are the blocks carried on the ``tool_result_received`` StreamEvents
    — i.e. AFTER ``_stamp_block``, AFTER ``_RepeatGuard.observe`` may have
    replaced ``result.content`` with the repeat note, and AFTER the
    tripwire (spc-1062) may have appended its note (all three mutate the
    executor's block in place). They are the *model-visible /
    caller-visible* stream payload. Per the charter ruling on AC2-r7(ii),
    the ARCHIVE's TOOL_RESULT target is the payload RECEIVED by SR2
    (FR3: "Exact means the payload received by SR2") — the guard/tripwire
    note is control substitution, not received payload, and is NOT archived.
    """
    visible: list[ToolResultBlock] = []
    for event in events:
        if event.type == "tool_result_received" and event.tool_results:
            visible.extend(event.tool_results)
    return visible


def _iter(text: str | None, *calls: StreamEvent) -> list[StreamEvent]:
    events: list[StreamEvent] = []
    if text:
        events.append(StreamEvent(type="text", text=text))
    events.extend(calls)
    events.append(StreamEvent(type="end"))
    return events


def _text_reply(text: str) -> list[StreamEvent]:
    return [StreamEvent(type="text", text=text), StreamEvent(type="end")]


def _guard(**overrides: Any):
    """Enabled repeat guard as a RepeatGuardConfig instance (pass the real
    model, not a dict; model_copy(update=...) bypasses validation).

    Defaults are ``notes_before_stop=1`` and ``max_identical_calls=3``, so
    the guard stops via max_identical_calls on the 3rd identical call
    whatever the results. Each keyword argument overrides the matching
    default."""
    from sr2.config.models import RepeatGuardConfig

    params = {"enabled": True, "notes_before_stop": 1, "max_identical_calls": 3}
    params.update(overrides)
    return RepeatGuardConfig(**params)


class RecordingExecutor:
    """Async executor returning scripted contents per tool_use id.

    The archived TOOL_RESULT must equal exactly the tool-result payload *as
    SR2 received it*. ``pristine`` keeps a fresh block rebuilt from the
    scripted content for every call — the value as received, never the
    object handed to SR2 — and the drivers that assert archived payload
    content compare against it. ``returned`` holds the live objects the
    guard (sr2-122) and tripwire (spc-1062) mutate in place, so it proves
    the executor ran and backs the guard-off rows where pristine ==
    returned.

    sr2-201: the scripted value may also be a ``list[TextBlock]`` — the
    list branch of ``ToolResultBlock.content``. For a list payload the
    pristine block gets its OWN rebuilt list (never the object handed to
    SR2), so an in-place append on the live block's list stays visible to
    the pristine/returned comparison — a shared list would hide it. ``str``
    scripts behave exactly as before; strings are immutable.
    """

    def __init__(self, contents: dict[str, str | list[TextBlock]]) -> None:
        self._contents = contents
        self.returned: list[ToolResultBlock] = []
        self.pristine: list[ToolResultBlock] = []

    async def __call__(self, block: ToolUseBlock) -> ToolResultBlock:
        content = self._contents[block.id]
        result = ToolResultBlock(tool_use_id=block.id, content=content)
        self.returned.append(result)
        # A separate block from ``result``: the recorded value must not share
        # the object SR2 is handed, or the fixture would reintroduce the
        # aliasing defect the production snapshot rejects. A list payload is
        # rebuilt per call so pristine never aliases the live list. No
        # ``meta`` copy — RecordingExecutor has no frame to model
        # (``_stamp_block`` is a no-op without an active-frame provider).
        pristine_content = (
            [TextBlock(text=b.text) for b in content] if isinstance(content, list) else content
        )
        self.pristine.append(
            ToolResultBlock(tool_use_id=block.id, content=pristine_content)
        )
        return result


async def _drain(sr2, text: str) -> None:
    events = [e async for e in sr2.turn(make_user_input(text), origin="")]
    assert any(e.type == "end" for e in events), (
        "turn did not complete — the archive contract is about completed turns"
    )


def _tool_turn_package(tool_executor):
    """LLM script for one tool-loop turn: iter0 streams text+tool_use, the
    (already-wired) executor returns a result, the second LLM call streams
    the final text."""
    return SequentialMockLLM(
        [_iter("Let me check", tool_use_event(tool_use_id="tc_1")), _text_reply("All sunny.")]
    )


_TURN0 = 0  # SR2's first turn is engine turn_seq 0


# ===========================================================================
# AC2-r1 — One tool-loop turn archives the exact ordered payload sequence.
# ===========================================================================


class TestAC2R1ExactOrderedSequence:
    async def test_tool_loop_turn_archives_ordered_payload_sequence(self):
        """AC2-r1: after one tool-loop turn, read_turn_archive(sid, 0) returns
        exactly [USER_INPUT, ASSISTANT_OUTPUT, TOOL_USE, TOOL_RESULT,
        ASSISTANT_OUTPUT] and each entry's content equals the SR2-visible
        payload item it records."""
        store = prov.InMemoryProvenanceStore()
        executor = RecordingExecutor({"tc_1": "sunny, 15C"})
        sr2 = _build_sr2(
            llm=_tool_turn_package, store=store, tool_executor=executor
        )
        await _drain(sr2, "weather please")

        entries = await read_turn_archive(store, sr2.session_id, _TURN0)
        reasons = [e.reason for e in entries]
        assert reasons == [
            prov.ContextReason.USER_INPUT,
            prov.ContextReason.ASSISTANT_OUTPUT,
            prov.ContextReason.TOOL_USE,
            prov.ContextReason.TOOL_RESULT,
            prov.ContextReason.ASSISTANT_OUTPUT,
        ], f"archive reasons must reproduce the turn event sequence exactly: {reasons!r}"

        # user input -> Message(role="user") with the SR2-visible input text
        _assert_message_text(entries[0], "user", "weather please", where="USER_INPUT")

        # intermediate assistant iteration (iter0 streamed text before the call)
        _assert_message_text(entries[1], "assistant", "Let me check", where="iter0 ASSISTANT_OUTPUT")

        # tool call -> the ToolUseBlock itself
        _assert_payload_equal(
            entries[2].content,
            ToolUseBlock(
                id="tc_1", name="get_weather", input={"location": "Oslo"}
            ),
            where="TOOL_USE",
        )

        # tool result -> the ToolResultBlock SR2 received, verbatim
        assert executor.returned, "executor never returned a result"
        _assert_payload_equal(entries[3].content, executor.returned[0], where="TOOL_RESULT")

        # final assistant output
        _assert_message_text(entries[4], "assistant", "All sunny.", where="final ASSISTANT_OUTPUT")


# ===========================================================================
# AC2-r2 — Close/reopen: the sequence and payloads survive durably.
# ===========================================================================


class TestAC2R2CloseReopenDurability:
    async def test_archive_survives_sqlite_close_and_reopen(self, tmp_path):
        """AC2-r2: turn on a connected SQLiteProvenanceStore; after close()
        and reopen on the same file, read_turn_archive returns an identical
        ordered sequence of (reason, content) pairs, block-equal to what was
        received before close."""
        from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore

        db_path = tmp_path / "turn_archive_r2.db"
        store = SQLiteProvenanceStore(db_path=str(db_path))
        await store.connect()

        executor = RecordingExecutor({"tc_1": "sunny, 15C"})
        sr2 = _build_sr2(
            llm=_tool_turn_package, store=store, tool_executor=executor
        )
        await _drain(sr2, "weather please")
        await sr2.aclose()

        before = await read_turn_archive(store, sr2.session_id, _TURN0)
        before_pairs = [(e.reason, e.content) for e in before]

        await store.close()

        store2 = SQLiteProvenanceStore(db_path=str(db_path))
        await store2.connect()
        after = await read_turn_archive(store2, sr2.session_id, _TURN0)
        after_pairs = [(e.reason, e.content) for e in after]

        try:
            assert len(after_pairs) == len(before_pairs), (
                f"entry count changed across close/reopen: "
                f"{len(before_pairs)} -> {len(after_pairs)}"
            )
            for (r_before, c_before), (r_after, c_after) in zip(
                before_pairs, after_pairs
            ):
                assert r_before == r_after, f"reason drifted: {r_before!r} -> {r_after!r}"
                assert _content_equal(c_before, c_after), (
                    f"content for {r_before!r} did not survive close/reopen: "
                    f"{c_before!r} vs {c_after!r}"
                )

            # ...and the reopened archive still equals what SR2 received.
            entries = after
            assert [e.reason for e in entries] == [
                prov.ContextReason.USER_INPUT,
                prov.ContextReason.ASSISTANT_OUTPUT,
                prov.ContextReason.TOOL_USE,
                prov.ContextReason.TOOL_RESULT,
                prov.ContextReason.ASSISTANT_OUTPUT,
            ]
            _assert_payload_equal(
                entries[3].content, executor.returned[0], where="TOOL_RESULT after reopen"
            )
        finally:
            await store2.close()


# ===========================================================================
# AC2-r3 — Upstream truncation markers survive verbatim.
# ===========================================================================


class TestAC2R3TruncationMarker:
    async def test_truncation_marker_archived_verbatim(self):
        """AC2-r3: a ToolResultBlock whose content ends with an upstream
        truncation marker is archived exactly, marker included; nothing
        strips the marker and no additional raw payload appears. The
        comparison target is the SR2-visible result block (post-stamping,
        post-guard), per the "SR2-visible ... exactly" contract."""
        truncated = "alpha beta gamma ... [truncated]"
        executor = RecordingExecutor({"tc_1": truncated})
        # iter0 carries text so its assistant iteration is transcribed like
        # every other iteration (amendment 4a); the row under test fixes the
        # tool-result payload, not the iteration's text shape.
        llm = SequentialMockLLM(
            [
                _iter(
                    "Reading the long output",
                    tool_use_event(tool_use_id="tc_1"),
                ),
                _text_reply("Done."),
            ]
        )
        store = prov.InMemoryProvenanceStore()
        sr2 = _build_sr2(llm=llm, store=store, tool_executor=executor)
        events = [e async for e in sr2.turn(make_user_input("go"), origin="")]
        assert any(e.type == "end" for e in events), "turn must complete"
        # The SR2-visible result block, post-stamping and post-guard: this is
        # the payload the TOOL_RESULT entry must equal (see _visible_results).
        visible = _visible_results(events)
        assert len(visible) == 1, (
            f"precondition: one executed tool call must produce exactly one "
            f"SR2-visible tool result, got {visible!r}"
        )

        entries = await read_turn_archive(store, sr2.session_id, _TURN0)
        tool_results = [
            e for e in entries if e.reason == prov.ContextReason.TOOL_RESULT
        ]
        assert len(tool_results) == 1, (
            "the turn made exactly one tool call — exactly one TOOL_RESULT entry "
            f"is expected, got {len(tool_results)}"
        )
        # Exactly the block SR2 received, marker included.
        _assert_payload_equal(tool_results[0].content, visible[0], where="TOOL_RESULT")
        archived_content = tool_results[0].content
        assert isinstance(archived_content, ToolResultBlock)
        assert archived_content.content.endswith("... [truncated]"), (
            f"truncation marker must survive in the archived payload, got "
            f"{archived_content.content!r}"
        )
        # Nothing strips the marker and no additional raw payload appears:
        # the turn's whole archive is exactly the 5-item SR2-visible
        # sequence.
        assert len(entries) == 5, (
            "the archive must contain exactly the SR2-visible sequence "
            "(user, assistant, tool_use, tool_result, assistant); got "
            f"{[e.reason for e in entries]!r}"
        )
        assert [e.reason for e in entries] == [
            prov.ContextReason.USER_INPUT,
            prov.ContextReason.ASSISTANT_OUTPUT,
            prov.ContextReason.TOOL_USE,
            prov.ContextReason.TOOL_RESULT,
            prov.ContextReason.ASSISTANT_OUTPUT,
        ]
        assert len(entries) == len({e.id for e in entries})


# ===========================================================================
# AC2-r4 — Multi-iteration interleaving, order durable across close/reopen.
# ===========================================================================


class TestAC2R4MultiIterationOrder:
    async def test_two_tool_iterations_interleave_in_occurrence_order(self, tmp_path):
        """AC2-r4: two tool-loop iterations then a final text iteration ->
        the archive interleaves iter0 assistant, iter0 tool_use, iter0
        tool_result, iter1 assistant, iter1 tool_use, iter1 tool_result,
        final assistant; the order is preserved across SQLite close/reopen."""
        from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore

        db_path = tmp_path / "turn_archive_r4.db"
        store = SQLiteProvenanceStore(db_path=str(db_path))
        await store.connect()

        executor = RecordingExecutor({"t0": "r0", "t1": "r1"})
        llm = SequentialMockLLM(
            [
                _iter("i0", tool_use_event(tool_use_id="t0", tool_name="tool_a")),
                _iter("i1", tool_use_event(tool_use_id="t1", tool_name="tool_b")),
                _text_reply("final"),
            ]
        )
        sr2 = _build_sr2(llm=llm, store=store, tool_executor=executor)
        await _drain(sr2, "go")
        await sr2.aclose()

        expected = [
            (prov.ContextReason.USER_INPUT, "go"),
            (prov.ContextReason.ASSISTANT_OUTPUT, "i0"),
            (prov.ContextReason.TOOL_USE, ToolUseBlock(id="t0", name="tool_a", input={"location": "Oslo"})),
            (prov.ContextReason.TOOL_RESULT, executor.returned[0]),
            (prov.ContextReason.ASSISTANT_OUTPUT, "i1"),
            (prov.ContextReason.TOOL_USE, ToolUseBlock(id="t1", name="tool_b", input={"location": "Oslo"})),
            (prov.ContextReason.TOOL_RESULT, executor.returned[1]),
            (prov.ContextReason.ASSISTANT_OUTPUT, "final"),
        ]

        await store.close()
        store2 = SQLiteProvenanceStore(db_path=str(db_path))
        await store2.connect()
        try:
            entries = await read_turn_archive(store2, sr2.session_id, _TURN0)
            assert len(entries) == len(expected), (
                f"expected {len(expected)} archived entries, got {len(entries)}"
            )
            for pos, (entry, (reason, payload)) in enumerate(zip(entries, expected)):
                assert entry.reason == reason, (
                    f"position {pos}: expected reason {reason!r}, got {entry.reason!r}"
                )
                if isinstance(payload, str):
                    role = "user" if reason == prov.ContextReason.USER_INPUT else "assistant"
                    _assert_message_text(entry, role, payload, where=f"position {pos}")
                else:
                    _assert_payload_equal(entry.content, payload, where=f"position {pos}")
        finally:
            await store2.close()


# ===========================================================================
# AC2-r7 — Control events are not archived; guard-stop endings still archive.
# ===========================================================================


class TestAC2R7ControlEventsNotArchived:
    async def test_empty_response_retry_archives_only_payload_events(self):
        """AC2-r7(i): an empty first response triggers the one-shot retry,
        then a text final. The retry StreamEvent proves the control event
        fired; the archive contains only the payload events — the final
        assistant output — and nothing representing retry telemetry."""
        llm = SequentialMockLLM([_text_reply(""), _text_reply("retried answer")])
        store = prov.InMemoryProvenanceStore()
        sr2 = _build_sr2(llm=llm, store=store)
        events = [e async for e in sr2.turn(make_user_input("go"), origin="")]
        assert any(e.type == "retry" for e in events), (
            "precondition: the empty first response must have produced the "
            "one-shot retry control event"
        )
        assert any(e.type == "end" for e in events)

        entries = await read_turn_archive(store, sr2.session_id, _TURN0)
        reasons = [e.reason for e in entries]
        assert reasons == [
            prov.ContextReason.USER_INPUT,
            prov.ContextReason.ASSISTANT_OUTPUT,
        ], f"only payload events may be archived; got {reasons!r}"
        _assert_message_text(entries[0], "user", "go", where="USER_INPUT")
        _assert_message_text(entries[1], "assistant", "retried answer", where="final ASSISTANT_OUTPUT")

    async def test_repeat_guard_stop_archives_executed_calls_and_forced_final(self):
        """AC2-r7(ii) / case rows AC2-r7-recv-r1 + r2 (revised per the
        charter ruling on the stale "SR2-visible" wording): a repeat-guard
        stop after identical calls. The repeat_guard / final_answer
        StreamEvents prove the control path ran; the archive still holds the
        executed tool calls/results in order and the forced final assistant
        output — and no entry represents repeat_guard or finish_reason
        telemetry.

        FR3: "Exact means the payload received by SR2". The guard (sr2-122)
        mutates the executor's ToolResultBlock in place AFTER execution, so
        each TOOL_RESULT entry must hold the content SR2 *received* — here
        "same" for every call, as returned by the executor — and the repeat
        note is control substitution, NOT archived: no entry may carry the
        note text, the reason vocabulary stays the four payload reasons, and
        the caller-visible stream (which keeps the note) is what proves the
        guard actually substituted."""
        executor = RecordingExecutor({"c1": "same", "c2": "same", "c3": "same"})
        llm = SequentialMockLLM(
            [
                _iter(None, tool_use_event(tool_use_id="c1")),
                _iter(None, tool_use_event(tool_use_id="c2")),
                _iter(None, tool_use_event(tool_use_id="c3")),
                _text_reply("forced final"),
            ]
        )
        store = prov.InMemoryProvenanceStore()
        sr2 = _build_sr2(
            llm=llm, store=store, repeat_guard=_guard(), tool_executor=executor
        )
        events = [e async for e in sr2.turn(make_user_input("go"), origin="")]
        assert any(e.type == "repeat_guard" for e in events), (
            "precondition: the repeat guard must have stopped the run"
        )
        assert any(
            e.type == "final_answer" and (e.meta or {}).get("reason") == "repeat"
            for e in events
        ), "precondition: the forced final answer (reason=repeat) must have run"
        # The caller-visible results, as the guard path streamed them:
        # post-stamp AND post-guard (the guard mutated the executor's block
        # in place). The visible stream must still carry the repeat note —
        # the substitution stays out of the archive but not out of the
        # model-visible stream (spc-959 FR 10 separation).
        visible = _visible_results(events)
        assert len(visible) == 3, f"precondition: three executed calls, got {visible!r}"
        assert any("identical to call" in r.content for r in visible), (
            "precondition: the repeat guard must have substituted the note "
            f"on the caller-visible stream; visible contents: "
            f"{[r.content for r in visible]!r}"
        )

        entries = await read_turn_archive(store, sr2.session_id, _TURN0)
        reasons = [e.reason for e in entries]
        # Payload events only: user input; the executed iterations each
        # contribute tool_use then tool_result (their assistant messages
        # carry no SR2-visible text, so an ASSISTANT_OUTPUT entry for them
        # is permitted, not required — control-shaped entries are what is
        # forbidden); the forced final assistant output.
        assert reasons[0] == prov.ContextReason.USER_INPUT
        assert reasons[-1] == prov.ContextReason.ASSISTANT_OUTPUT
        _assert_message_text(entries[-1], "assistant", "forced final", where="forced final")
        # AC2-r7-recv-r1: the executed calls stay archived in order c1, c2,
        # c3 (USER_INPUT first, forced final last — asserted above).
        assert [r for r in reasons if r in (prov.ContextReason.TOOL_USE, prov.ContextReason.TOOL_RESULT)] == [
            prov.ContextReason.TOOL_USE,
            prov.ContextReason.TOOL_RESULT,
            prov.ContextReason.TOOL_USE,
            prov.ContextReason.TOOL_RESULT,
            prov.ContextReason.TOOL_USE,
            prov.ContextReason.TOOL_RESULT,
        ], f"every executed tool call/result must stay archived in order; got {reasons!r}"
        # AC2-r7-recv-r2: the four-reason vocabulary only — no control-event
        # encoding (repeat_guard / iteration_complete / finish_reason / retry)
        # and no side channel for the guard note.
        allowed = {
            prov.ContextReason.USER_INPUT,
            prov.ContextReason.ASSISTANT_OUTPUT,
            prov.ContextReason.TOOL_USE,
            prov.ContextReason.TOOL_RESULT,
        }
        assert all(r in allowed for r in reasons), f"unexpected archived reason: {reasons!r}"
        # AC2-r7-recv-r1: each TOOL_RESULT holds the content SR2 RECEIVED
        # (the executor's returned payload), not the guard's substitution.
        uses = [e.content for e in entries if e.reason == prov.ContextReason.TOOL_USE]
        assert [b.id for b in uses] == ["c1", "c2", "c3"]
        results = [e.content for e in entries if e.reason == prov.ContextReason.TOOL_RESULT]
        assert len(results) == 3, (
            f"each executed call archives one result; archived {len(results)} "
            f"against 3 received results"
        )
        for call_id, archived, returned in zip(
            ("c1", "c2", "c3"), results, executor.pristine, strict=True
        ):
            assert _content_equal(archived, returned), (
                f"TOOL_RESULT for {call_id}: archived {archived!r} does not "
                f"equal the received (executor-returned) result block {returned!r}"
            )
        # AC2-r7-recv-r2: no entry carries the repeat-note text anywhere.
        for entry in entries:
            content = entry.content
            if isinstance(content, ToolResultBlock) and isinstance(
                content.content, str
            ):
                assert "identical to call" not in content.content, (
                    f"control substitution leaked into the archive: "
                    f"{content.content!r}"
                )


# ===========================================================================
# sr2-138 received-payload rows (AC2) — the archive holds what SR2 received,
# not the guard's/tripwire's control substitution.
# ===========================================================================


class TestAC2R7RecvDurability:
    async def test_received_payloads_survive_sqlite_close_and_reopen(self, tmp_path):
        """AC2-r7-recv-r3: the guarded run of AC2-r7-recv-r1 (same driver,
        guard enabled, stop on the 3rd identical call), but on a SQLite
        store that is closed and reopened — FR3: "the archive MUST survive
        process restart". After reopen, every TOOL_RESULT entry still equals
        the received content "same"; the repeat note never reappears."""
        from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore

        db_path = tmp_path / "turn_archive_r7recv.db"
        store = SQLiteProvenanceStore(db_path=str(db_path))
        await store.connect()

        executor = RecordingExecutor({"c1": "same", "c2": "same", "c3": "same"})
        llm = SequentialMockLLM(
            [
                _iter(None, tool_use_event(tool_use_id="c1")),
                _iter(None, tool_use_event(tool_use_id="c2")),
                _iter(None, tool_use_event(tool_use_id="c3")),
                _text_reply("forced final"),
            ]
        )
        sr2 = _build_sr2(
            llm=llm, store=store, repeat_guard=_guard(), tool_executor=executor
        )
        await _drain(sr2, "go")
        await sr2.aclose()

        before = await read_turn_archive(store, sr2.session_id, _TURN0)
        await store.close()

        store2 = SQLiteProvenanceStore(db_path=str(db_path))
        await store2.connect()
        try:
            after = await read_turn_archive(store2, sr2.session_id, _TURN0)
        finally:
            await store2.close()

        assert [e.reason for e in after] == [e.reason for e in before], (
            "reason sequence drifted across close/reopen"
        )
        for entry_before, entry_after in zip(before, after, strict=True):
            assert _content_equal(entry_before.content, entry_after.content), (
                f"payload did not survive close/reopen unchanged: "
                f"{entry_before.content!r} vs {entry_after.content!r}"
            )

        # The received payloads survive reopen: each TOOL_RESULT is still
        # "same" — what the executor returned — never the repeat note.
        results = [
            e.content for e in after if e.reason == prov.ContextReason.TOOL_RESULT
        ]
        assert [
            b.content if isinstance(b.content, str) else None for b in results
        ] == ["same", "same", "same"], (
            f"received payloads after reopen: {[b.content for b in results]!r}"
        )
        for block in results:
            assert not isinstance(block.content, str) or (
                "identical to call" not in block.content
            ), f"repeat note reappeared after reopen: {block.content!r}"


# ===========================================================================
# sr2-201 — list-content tool results (AC2). The list branch of
# ToolResultBlock.content is pinned by exactly the same three rows as the
# string branch: (LC-r1) the guard-off archive holds the received list
# payload verbatim, block-for-block; (LC-r2) the tripwire note path does
# not leak the note into the archived list content while the
# caller-visible stream keeps it; (LC-r3) the list payload survives SQLite
# close/reopen with content and order intact.
# ===========================================================================


def _lc_list_payload() -> list[TextBlock]:
    """The scripted list payload for the LC rows: two TextBlocks, order
    significant (LC-r3 asserts the order survives the round-trip)."""
    return [TextBlock(text="first line"), TextBlock(text="second line")]


def _lc_tool_turn_package(tool_executor):
    """LLM script for one tool-loop turn with tool_use_id='lc_1' (the
    LC rows use 'lc_1' so the executor can key on it)."""
    return SequentialMockLLM(
        [_iter("Let me check", tool_use_event(tool_use_id="lc_1")), _text_reply("All sunny.")]
    )


class TestLCListContentReceivedPayload:
    async def test_list_content_guard_off_archived_received_verbatim(self):
        """LC-r1: one tool-loop turn with a list-valued result and the
        default (guard-off) config. The archive reproduces the turn
        sequence exactly, and its TOOL_RESULT content is the ToolResultBlock
        whose content list equals the received list exactly — the same
        TextBlocks in the same order — with received == visible (nothing
        mutates the result when the guard is off)."""
        executor = RecordingExecutor({"lc_1": _lc_list_payload()})
        store = prov.InMemoryProvenanceStore()
        sr2 = _build_sr2(llm=_lc_tool_turn_package, store=store, tool_executor=executor)
        events = [e async for e in sr2.turn(make_user_input("weather please"), origin="")]
        assert any(e.type == "end" for e in events), "turn must complete"

        visible = _visible_results(events)
        assert len(visible) == 1, f"one tool call, one visible result: {visible!r}"
        assert visible[0].tool_use_id == "lc_1"

        entries = await read_turn_archive(store, sr2.session_id, _TURN0)
        reasons = [e.reason for e in entries]
        assert reasons == [
            prov.ContextReason.USER_INPUT,
            prov.ContextReason.ASSISTANT_OUTPUT,
            prov.ContextReason.TOOL_USE,
            prov.ContextReason.TOOL_RESULT,
            prov.ContextReason.ASSISTANT_OUTPUT,
        ], f"guard-off archive must reproduce the turn sequence: {reasons!r}"

        archived = entries[3].content
        assert isinstance(archived, ToolResultBlock), (
            f"TOOL_RESULT entry must hold the ToolResultBlock, got {archived!r}"
        )
        # Content verbatim: the exact two TextBlocks, in the received order.
        assert isinstance(archived.content, list), (
            f"list content must round-trip as a list, got {archived.content!r}"
        )
        assert [b.text for b in archived.content] == ["first line", "second line"], (
            f"archived content list must equal the received list verbatim: "
            f"{[getattr(b, 'text', b) for b in archived.content]!r}"
        )
        # Block-for-block against the received payload, and with the guard
        # off, received == visible.
        _assert_payload_equal(archived, executor.returned[0], where="TOOL_RESULT (received)")
        _assert_payload_equal(archived, visible[0], where="TOOL_RESULT (visible == received)")

    async def test_list_content_tripwire_note_not_archived(self):
        """LC-r2: the TW-r1 tripwire config (enabled, min_span_calls=2,
        notes_before_stop=5, max_tool_iterations=50) with a list-valued
        result per call. The tripwire keys on the command, not the result
        shape, so the first same-failure detection appends its note to the
        list content of the triggering caller-visible result. Every one of
        the six archived TOOL_RESULT entries still equals the pristine
        received list payload block-for-block (including the noted call),
        and no archived entry carries the note text — while the visible
        stream kept it.

        The list content here is a two-TextBlock payload whose second block
        carries the failing test-run output (the same shape the tripwire
        needs to detect a same-failure run), so the tripwire fires on the
        same command pattern as TW-r1."""
        # Each call returns a list of two TextBlocks; the second one carries
        # the pytest failing output so the tripwire can match it.
        lc_payload = lambda: [
            TextBlock(text="first line"),
            TextBlock(text=_TW_FAILING_OUTPUT),
        ]
        contents = {f"lc{i}": lc_payload() for i in range(1, 7)}
        executor = RecordingExecutor(contents)
        sequences = [
            [
                tool_use_event(
                    tool_use_id=f"lc{i}", tool_name="terminal", tool_input=_tw_command(i)
                ),
                StreamEvent(type="end"),
            ]
            for i in range(1, 7)
        ]
        sequences.append(_text_reply("FINAL"))
        llm = SequentialMockLLM(sequences)
        store = prov.InMemoryProvenanceStore()
        raw = make_minimal_config().model_dump()
        raw["max_tool_iterations"] = 50
        raw["tripwire"] = {
            "enabled": True,
            "min_span_calls": 2,
            "notes_before_stop": 5,
        }
        sr2 = _build_sr2(
            llm=llm,
            store=store,
            tool_executor=executor,
            pipeline_config=PipelineConfig(**raw),
        )
        events = [e async for e in sr2.turn(make_user_input("go"), origin="")]
        assert any(e.type == "end" for e in events), "turn must complete"

        # Precondition: the note path fired on the caller-visible stream —
        # the tripwire appended its note as a new TextBlock to the
        # triggering result's list content.
        visible = _visible_results(events)
        noted = [
            r
            for r in visible
            if isinstance(r.content, list)
            and any(isinstance(b, TextBlock) and "Harness tripwire:" in b.text for b in r.content)
        ]
        assert noted, (
            "precondition: the tripwire must have appended its note to the "
            "list content of a caller-visible result; contents: "
            f"{[r.content for r in visible]!r}"
        )
        noted_id = noted[0].tool_use_id

        entries = await read_turn_archive(store, sr2.session_id, _TURN0)
        results = [e.content for e in entries if e.reason == prov.ContextReason.TOOL_RESULT]
        by_id = {b.tool_use_id: b for b in results}
        assert len(results) == 6, (
            f"every executed call archives one result; got {len(results)}"
        )
        # Every one of the six archived TOOL_RESULT entries equals the
        # pristine received list payload, block-for-block (same TextBlocks,
        # same order) — the noted call included: the tripwire note is
        # visible-stream-only control substitution (FR3 / AC2 received-
        # payload clause), never part of the archived received payload.
        received_by_id = {r.tool_use_id: r for r in executor.pristine}
        assert set(by_id) == set(received_by_id) == {
            f"lc{i}" for i in range(1, 7)
        }, (
            f"archived result ids must cover exactly the six executed calls: "
            f"archived {sorted(by_id)!r}, received {sorted(received_by_id)!r}"
        )
        for tool_use_id in received_by_id:
            archived = by_id[tool_use_id]
            assert isinstance(archived.content, list), (
                f"TOOL_RESULT {tool_use_id} must keep list content, "
                f"got {archived.content!r}"
            )
            _assert_payload_equal(
                archived,
                received_by_id[tool_use_id],
                where=f"TOOL_RESULT {tool_use_id}",
            )
        # The noted call's archived entry in particular is the pristine
        # received list payload — no appended note TextBlock.
        _assert_payload_equal(
            by_id[noted_id], received_by_id[noted_id], where="noted TOOL_RESULT"
        )
        # Every archived result is the received payload; no archived entry
        # carries the note text anywhere in its content.
        for b in results:
            if isinstance(b.content, str):
                assert "Harness tripwire:" not in b.content, (
                    f"tripwire note leaked into the archive: {b.content!r}"
                )
            elif isinstance(b.content, list):
                for block in b.content:
                    text = block.text if isinstance(block, TextBlock) else ""
                    assert "Harness tripwire:" not in text, (
                        f"tripwire note leaked into an archived list content: {text!r}"
                    )
        # ...while the visible stream kept the note (asserted via ``noted``).

    async def test_list_content_survives_sqlite_close_and_reopen(self, tmp_path):
        """LC-r3: the LC-r1 turn on a connected SQLiteProvenanceStore; after
        close() and reopen on the same file, read_turn_archive returns the
        identical ordered (reason, content) sequence, and the TOOL_RESULT
        content list survives with content and order intact — block-for-
        block equal to the received list."""
        from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore

        db_path = tmp_path / "turn_archive_lc_r3.db"
        store = SQLiteProvenanceStore(db_path=str(db_path))
        await store.connect()

        executor = RecordingExecutor({"lc_1": _lc_list_payload()})
        sr2 = _build_sr2(llm=_lc_tool_turn_package, store=store, tool_executor=executor)
        await _drain(sr2, "weather please")
        await sr2.aclose()

        before = await read_turn_archive(store, sr2.session_id, _TURN0)
        before_pairs = [(e.reason, e.content) for e in before]

        await store.close()

        store2 = SQLiteProvenanceStore(db_path=str(db_path))
        await store2.connect()
        after = await read_turn_archive(store2, sr2.session_id, _TURN0)
        after_pairs = [(e.reason, e.content) for e in after]

        try:
            assert len(after_pairs) == len(before_pairs), (
                f"entry count changed across close/reopen: "
                f"{len(before_pairs)} -> {len(after_pairs)}"
            )
            for (r_before, c_before), (r_after, c_after) in zip(before_pairs, after_pairs):
                assert r_before == r_after, f"reason drifted: {r_before!r} -> {r_after!r}"
                assert _content_equal(c_before, c_after), (
                    f"content for {r_before!r} did not survive close/reopen: "
                    f"{c_before!r} vs {c_after!r}"
                )

            # The reopened archive reproduces the turn sequence exactly and
            # the list payload is still what SR2 received: two TextBlocks,
            # same content, same order.
            entries = after
            assert [e.reason for e in entries] == [
                prov.ContextReason.USER_INPUT,
                prov.ContextReason.ASSISTANT_OUTPUT,
                prov.ContextReason.TOOL_USE,
                prov.ContextReason.TOOL_RESULT,
                prov.ContextReason.ASSISTANT_OUTPUT,
            ]
            archived = entries[3].content
            assert isinstance(archived, ToolResultBlock)
            assert isinstance(archived.content, list), (
                f"list content must survive the SQLite round-trip as a list, "
                f"got {archived.content!r}"
            )
            assert [b.text for b in archived.content] == ["first line", "second line"], (
                f"list content and order must survive close/reopen intact: "
                f"{[getattr(b, 'text', b) for b in archived.content]!r}"
            )
            _assert_payload_equal(
                archived, executor.returned[0], where="TOOL_RESULT after reopen"
            )
        finally:
            await store2.close()


class TestAC2R7RecvNotePath:
    async def test_note_path_archives_received_content_and_visible_keeps_note(self):
        """AC2-r7-recv-r4: the guard NOTE path (notes_before_stop=2,
        identical-call cap 10 — the run stops on the same-result chain,
        repeat 3, after the note at repeat 1 and the note+warning at
        repeat 2). FR3 / spc-959 FR 10 separation: the archived TOOL_RESULT
        entries hold the received content, while the model-visible /
        caller-visible stream still carries the note substitution."""
        executor = RecordingExecutor(
            {"n1": "same", "n2": "same", "n3": "same", "n4": "same"}
        )
        llm = SequentialMockLLM(
            [
                _iter(None, tool_use_event(tool_use_id="n1")),
                _iter(None, tool_use_event(tool_use_id="n2")),
                _iter(None, tool_use_event(tool_use_id="n3")),
                _iter(None, tool_use_event(tool_use_id="n4")),
                _text_reply("forced final"),
            ]
        )
        store = prov.InMemoryProvenanceStore()
        sr2 = _build_sr2(
            llm=llm,
            store=store,
            repeat_guard=_guard(notes_before_stop=2, max_identical_calls=10),
            tool_executor=executor,
        )
        events = [e async for e in sr2.turn(make_user_input("go"), origin="")]
        assert any(e.type == "repeat_guard" for e in events), (
            "precondition: the repeat guard must have stopped the run"
        )
        assert any(
            e.type == "final_answer" and (e.meta or {}).get("reason") == "repeat"
            for e in events
        ), "precondition: the forced final answer (reason=repeat) must have run"

        # The note path ran on the visible stream: the substituted note
        # reached the model-visible results.
        visible = _visible_results(events)
        assert len(visible) == 4, f"precondition: four executed calls, got {visible!r}"
        assert any("identical to call" in r.content for r in visible), (
            "precondition: the guard's NOTE path must have substituted on "
            f"the caller-visible stream; contents: {[r.content for r in visible]!r}"
        )

        entries = await read_turn_archive(store, sr2.session_id, _TURN0)
        uses = [e.content for e in entries if e.reason == prov.ContextReason.TOOL_USE]
        assert [b.id for b in uses] == ["n1", "n2", "n3", "n4"]
        results = [e.content for e in entries if e.reason == prov.ContextReason.TOOL_RESULT]
        assert len(results) == 4, (
            f"each executed call archives one result; got {len(results)}"
        )
        for call_id, archived, returned in zip(
            ("n1", "n2", "n3", "n4"), results, executor.pristine, strict=True
        ):
            assert _content_equal(archived, returned), (
                f"TOOL_RESULT for {call_id}: archived {archived!r} does not "
                f"equal the received (executor-returned) result block {returned!r}"
            )
        for entry in entries:
            content = entry.content
            if isinstance(content, ToolResultBlock) and isinstance(
                content.content, str
            ):
                assert "identical to call" not in content.content, (
                    f"guard note leaked into the archive: {content.content!r}"
                )


_TW_FAILING_ID = "tests/test_x.py::test_a"
_TW_FAILING_OUTPUT = (
    "F                                                                        [100%]\n"
    "E       assert 1 == 2\n"
    f"FAILED {_TW_FAILING_ID} - assert 1 == 2\n"
    "1 failed in 0.01s"
)


def _tw_command(i: int) -> dict[str, Any]:
    return {
        "command": f"cd /w && pytest tests/test_x.py::test_a -q 2>&1 | tail -5 --run {i}"
    }


class TestTWReceivedPayloadArchived:
    async def test_tripwire_note_not_archived_received_content_is(self):
        """TW-r1: tripwire enabled; identical failing test runs so detection
        1 appends the tripwire note (spc-1062, FR3). The archived TOOL_RESULT
        entry holds the PRE-note received content, while the
        caller-visible ``tool_result_received`` stream event still carries
        the note-appended block — control substitution is visible to the
        model but absent from the exact turn archive."""
        contents = {
            f"c{i}": _TW_FAILING_OUTPUT for i in (1, 2, 3, 4, 5, 6)
        }
        executor = RecordingExecutor(contents)
        sequences = [
            [
                tool_use_event(
                    tool_use_id=f"c{i}", tool_name="terminal", tool_input=_tw_command(i)
                ),
                StreamEvent(type="end"),
            ]
            for i in (1, 2, 3, 4, 5, 6)
        ]
        sequences.append(_text_reply("FINAL"))
        llm = SequentialMockLLM(sequences)
        store = prov.InMemoryProvenanceStore()
        # RepeatGuardConfig / TripwireConfig have no public aliases, so
        # model_copy(update=dict) would leave the field a plain dict
        # (validation is skipped) — build the config the way the working
        # tripwire driver does: dump, edit, re-validate.
        raw = make_minimal_config().model_dump()
        raw["max_tool_iterations"] = 50
        raw["tripwire"] = {
            "enabled": True,
            "min_span_calls": 2,
            "notes_before_stop": 5,
        }
        sr2 = _build_sr2(
            llm=llm,
            store=store,
            tool_executor=executor,
            pipeline_config=PipelineConfig(**raw),
        )
        events = [e async for e in sr2.turn(make_user_input("go"), origin="")]
        assert any(e.type == "end" for e in events), "turn must complete"

        # Precondition: the note path fired and the note appended to the
        # triggering result on the caller-visible stream (the turn continued
        # past it — no stop).
        visible = _visible_results(events)
        noted = [r for r in visible if isinstance(r.content, str) and r.content.startswith(_TW_FAILING_OUTPUT + "\n\n")]
        assert noted, (
            "precondition: the tripwire must have appended its note to a "
            f"caller-visible result; contents: {[r.content for r in visible]!r}"
        )
        noted_id = noted[0].tool_use_id
        note_text = noted[0].content[len(_TW_FAILING_OUTPUT):]
        assert note_text.strip().startswith("Harness tripwire:"), (
            f"note on the visible stream should be the tripwire note: {note_text!r}"
        )

        entries = await read_turn_archive(store, sr2.session_id, _TURN0)
        results = [e.content for e in entries if e.reason == prov.ContextReason.TOOL_RESULT]
        by_id = {b.tool_use_id: b for b in results}
        assert len(results) == 6, (
            f"every executed call archives one result; got {len(results)}"
        )
        # The triggering call's archived entry holds the received
        # (pre-note) content — the executor's returned payload, verbatim.
        received_by_id = {r.tool_use_id: r for r in executor.pristine}
        _assert_payload_equal(
            by_id[noted_id], received_by_id[noted_id], where="noted TOOL_RESULT"
        )
        # Every archived result is the received payload; no entry anywhere
        # carries the appended note.
        for b in results:
            assert not isinstance(b.content, str) or not b.content.endswith(note_text), (
                f"tripwire note leaked into the archive: {b.content!r}"
            )
        # ...while the visible stream kept it (already asserted via ``noted``).


class TestRGRegressionNoGuard:
    async def test_guard_disabled_archive_is_received_payload_unchanged(self):
        """RG-r1 (regression): guard disabled (the default config) tool turn —
        nothing mutates the results, so the archive is byte-identical to
        today: each payload equals what was received, and received ==
        visible."""
        executor = RecordingExecutor({"tc_1": "sunny, 15C"})
        store = prov.InMemoryProvenanceStore()
        sr2 = _build_sr2(llm=_tool_turn_package, store=store, tool_executor=executor)
        events = [e async for e in sr2.turn(make_user_input("weather please"), origin="")]
        assert any(e.type == "end" for e in events), "turn must complete"

        visible = _visible_results(events)
        entries = await read_turn_archive(store, sr2.session_id, _TURN0)
        reasons = [e.reason for e in entries]
        assert reasons == [
            prov.ContextReason.USER_INPUT,
            prov.ContextReason.ASSISTANT_OUTPUT,
            prov.ContextReason.TOOL_USE,
            prov.ContextReason.TOOL_RESULT,
            prov.ContextReason.ASSISTANT_OUTPUT,
        ], f"guard-off archive must be unchanged: {reasons!r}"
        _assert_payload_equal(entries[3].content, executor.returned[0], where="TOOL_RESULT (received)")
        # Received == visible with no guard: the visible block (post-stamp)
        # IS the archived payload.
        _assert_payload_equal(entries[3].content, visible[0], where="TOOL_RESULT (visible == received)")
        # The executor's raw return equals the received payload's content;
        # the archive carries exactly the received content.
        archived = entries[3].content
        assert isinstance(archived, ToolResultBlock)
        assert archived.content == "sunny, 15C", (
            f"received content must be archived verbatim, got {archived.content!r}"
        )


# ===========================================================================
# AC2-r8 — Two sequential turns: per-turn archives, no bleed or duplication.
# ===========================================================================


class TestAC2R8SequentialTurns:
    async def test_two_turns_archive_separately_without_bleed(self):
        """AC2-r8: two sequential turns on one SR2 instance (turn_seq 0 then
        1); read_turn_archive(sid, 0) and (sid, 1) each return exactly that
        turn's events in order — no duplication, no cross-turn bleed."""
        executor = RecordingExecutor({"tc_1": "sunny, 15C"})
        llm = SequentialMockLLM(
            [
                _iter("Let me check", tool_use_event(tool_use_id="tc_1")),
                _text_reply("All sunny."),
                _iter("Second check", tool_use_event(tool_use_id="tc_1")),
                _text_reply("Still sunny."),
            ]
        )
        store = prov.InMemoryProvenanceStore()
        sr2 = _build_sr2(llm=llm, store=store, tool_executor=executor)
        await _drain(sr2, "first question")
        await _drain(sr2, "second question")
        await sr2.aclose()

        t0 = await read_turn_archive(store, sr2.session_id, 0)
        t1 = await read_turn_archive(store, sr2.session_id, 1)

        assert [e.reason for e in t0] == [
            prov.ContextReason.USER_INPUT,
            prov.ContextReason.ASSISTANT_OUTPUT,
            prov.ContextReason.TOOL_USE,
            prov.ContextReason.TOOL_RESULT,
            prov.ContextReason.ASSISTANT_OUTPUT,
        ]
        assert [e.reason for e in t1] == [
            prov.ContextReason.USER_INPUT,
            prov.ContextReason.ASSISTANT_OUTPUT,
            prov.ContextReason.TOOL_USE,
            prov.ContextReason.TOOL_RESULT,
            prov.ContextReason.ASSISTANT_OUTPUT,
        ]

        # Each turn's own user input; no bleed in either direction.
        _assert_message_text(t0[0], "user", "first question", where="turn 0 USER_INPUT")
        _assert_message_text(t1[0], "user", "second question", where="turn 1 USER_INPUT")
        _assert_message_text(t0[-1], "assistant", "All sunny.", where="turn 0 final")
        _assert_message_text(t1[-1], "assistant", "Still sunny.", where="turn 1 final")

        # No duplication anywhere in the session's archive.
        ids = [e.id for e in t0] + [e.id for e in t1]
        assert len(ids) == len(set(ids)), "the same entry appears in both turns"


# ===========================================================================
# AC2-r9 — Ordering durability: durable per-turn seq, not created_at/ids.
# ===========================================================================


# 26-char ULID-shaped ids (the store convention). In r9 they are generated
# in the shuffled write order, so ids are NOT correlated with seq — neither
# an id tie-break nor the identical created_at stamps can reproduce seq
# order; only the durable per-turn meta["seq"] can.


class TestAC2R9DurableOrderingKey:
    async def test_read_order_follows_durable_seq_not_created_at_or_id(self, tmp_path):
        """AC2-r9: archive-shaped entries written through the store with
        identical created_at stamps, distinct meta["seq"], shuffled write
        order and ids uncorrelated with seq; after SQLite reopen,
        read_turn_archive returns append (seq) order — the ordering key is
        the durable per-turn seq."""
        from sr2.pipeline.stores.sqlite import SQLiteProvenanceStore

        db_path = tmp_path / "turn_archive_r9.db"

        # Build 5 archive-shaped entries: seq 0..4. genesis (seq 0) is
        # written first so every referenced source id exists when written
        # (FR5); the remaining entries chain to genesis but are written in
        # shuffled order — ids and timestamps carry no ordering information.
        write_order = [2, 0, 4, 1, 3]
        stamp = datetime.now(tz=timezone.utc)

        genesis = prov.Entry(
            id=str(_ULID()),
            content=TextBlock(text="archive-shaped payload 0"),
            sources=(),
            origin=prov.EntryOrigin(kind="resolver", name="turn_archivist"),
            layer="turn_archive",
            session_id="session-ac2r9",
            created_at=stamp,
            meta={"turn_seq": 7, "seq": 0},
        )
        entries_by_seq: dict[int, prov.Entry] = {0: genesis}
        for seq in (1, 2, 3, 4):
            entries_by_seq[seq] = prov.Entry(
                id=str(_ULID()),
                content=TextBlock(text=f"archive-shaped payload {seq}"),
                sources=(genesis.id,),
                origin=prov.EntryOrigin(kind="transformer", name="turn_archivist"),
                layer="turn_archive",
                session_id="session-ac2r9",
                created_at=stamp,
                meta={"turn_seq": 7, "seq": seq},
            )

        store = SQLiteProvenanceStore(db_path=str(db_path))
        await store.connect()
        # Durable writes through the store's public write path. SQLite
        # enforces the source FK per statement (sr2-92), so the genesis
        # entry is persisted first and every source reference already
        # exists when its referent is written — the same all-referenced-
        # ids-exist rule the archive itself must satisfy (FR5). The
        # ordering-relevant properties are untouched: write_order is
        # shuffled against seq, ids are uncorrelated, created_at identical.
        await store.write(genesis)
        for seq in write_order:
            if seq != 0:
                await store.write(entries_by_seq[seq])
        await store.close()

        store2 = SQLiteProvenanceStore(db_path=str(db_path))
        await store2.connect()
        try:
            entries = await read_turn_archive(store2, "session-ac2r9", 7)
            got = [e.meta.get("seq") for e in entries]
            assert got == [0, 1, 2, 3, 4], (
                "read_turn_archive must order by the durable per-turn seq; "
                f"got seqs {got!r} (write order was {write_order!r})"
            )
            # and the content follows the same order
            texts = [
                e.content.text if isinstance(e.content, TextBlock) else None
                for e in entries
            ]
            assert texts == [f"archive-shaped payload {s}" for s in (0, 1, 2, 3, 4)]
        finally:
            await store2.close()
