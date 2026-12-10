"""obsidian-1fmv — survive malformed tool-call arguments.

A model occasionally emits tool-call arguments that are not valid JSON (for
example a string value that is never closed, or a call cut off by the token
limit). Required behavior:

  1. Invalid tool-call arguments do not raise out of ``LiteLLMCallable.stream()``
     or ``LiteLLMCallable.complete()``. In a turn, the loop continues and the
     model receives a tool result stating the arguments were invalid JSON, so it
     can retry.
  2. On failure, the raw argument text (truncated to a bounded length), the tool
     name and the ``finish_reason`` are logged at WARNING.
  3. ``finish_reason == "length"`` with a pending tool call is reported as
     truncation.
  4. Valid tool calls behave exactly as before.

litellm.acompletion is the system boundary and is the only thing mocked. The
turn-level tests drive a real ``SR2`` orchestrator over a real
``LiteLLMCallable`` and inspect what the *next* LLM call receives — that is
what "the model receives a tool result" means observably.
"""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock, patch

import pytest

from conftest import make_minimal_config, make_user_input
from sr2.integrations.litellm import RAW_ARG_LOG_LIMIT, LiteLLMCallable
from sr2.models import (
  Message,
  TextBlock,
  ToolInputError,
  ToolResultBlock,
  ToolUseBlock,
  is_malformed,
)
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.protocols.llm import CompletionRequest, StreamEvent


# ---------------------------------------------------------------------------
# litellm boundary fakes
# ---------------------------------------------------------------------------


def _delta(*, content=None, tool_calls=None) -> MagicMock:
  delta = MagicMock()
  delta.content = content
  delta.tool_calls = tool_calls
  delta.reasoning_content = None
  delta.thinking_blocks = None
  return delta


def _chunk(delta: MagicMock, finish_reason: str | None = None) -> MagicMock:
  choice = MagicMock()
  choice.delta = delta
  choice.finish_reason = finish_reason
  chunk = MagicMock()
  chunk.choices = [choice]
  chunk.usage = None
  return chunk


def _tool_delta(index: int, id: str | None, name: str | None, arguments: str) -> MagicMock:
  tc = MagicMock()
  tc.index = index
  tc.id = id
  tc.function = MagicMock()
  tc.function.name = name
  tc.function.arguments = arguments
  return tc


def _tool_call_stream(
  calls: list[tuple[str, str, str]],
  finish_reason: str = "tool_calls",
) -> list[MagicMock]:
  """Stream chunks for the given (id, name, arguments) tool calls.

  Each call's arguments are split across two delta chunks, as real backends
  do. The final chunk carries ``finish_reason``.
  """
  chunks: list[MagicMock] = []
  for index, (call_id, name, arguments) in enumerate(calls):
    half = len(arguments) // 2
    chunks.append(_chunk(_delta(tool_calls=[_tool_delta(index, call_id, name, arguments[:half])])))
    chunks.append(_chunk(_delta(tool_calls=[_tool_delta(index, None, None, arguments[half:])])))
  chunks.append(_chunk(_delta(), finish_reason=finish_reason))
  return chunks


def _text_stream(text: str) -> list[MagicMock]:
  return [_chunk(_delta(content=text)), _chunk(_delta(), finish_reason="stop")]


async def _agen(items):
  for item in items:
    yield item


class _FakeLiteLLM:
  """Replaces litellm.acompletion; returns one scripted stream per call."""

  def __init__(self, streams: list[list[MagicMock]]) -> None:
    self._streams = streams
    self.calls: list[dict] = []

  async def __call__(self, *args, **kwargs):
    self.calls.append(kwargs)
    idx = min(len(self.calls) - 1, len(self._streams) - 1)
    return _agen(self._streams[idx])


def _completion_response(
  tool_calls: list[tuple[str, str, str]],
  finish_reason: str = "tool_calls",
) -> MagicMock:
  tcs = []
  for call_id, name, arguments in tool_calls:
    tc = MagicMock()
    tc.id = call_id
    tc.function = MagicMock()
    tc.function.name = name
    tc.function.arguments = arguments
    tcs.append(tc)
  choice = MagicMock()
  choice.message.content = None
  choice.message.tool_calls = tcs
  choice.finish_reason = finish_reason
  usage = MagicMock()
  usage.prompt_tokens = 10
  usage.completion_tokens = 5
  resp = MagicMock()
  resp.id = "resp-1"
  resp.choices = [choice]
  resp.usage = usage
  return resp


# ---------------------------------------------------------------------------
# Turn helpers
# ---------------------------------------------------------------------------


class _RecordingExecutor:
  def __init__(self) -> None:
    self.blocks: list[ToolUseBlock] = []

  async def __call__(self, block: ToolUseBlock) -> ToolResultBlock:
    self.blocks.append(block)
    return ToolResultBlock(tool_use_id=block.id, content=f"EXECUTED {block.name}")


async def _run_turn(fake: _FakeLiteLLM, executor: _RecordingExecutor):
  from sr2.orchestrator import SR2

  sr2 = SR2(
    pipeline_config=make_minimal_config(),
    llm=LiteLLMCallable("test-model"),
    token_counter=CharacterTokenCounter(),
    tool_executor=executor,
  )
  with patch("litellm.acompletion", new=fake):
    return [e async for e in sr2.turn(make_user_input("scan the vault"))]


def _tool_messages(call_kwargs: dict) -> dict[str, str]:
  """tool_call_id → content for every tool-role message sent to the LLM."""
  return {
    m["tool_call_id"]: m["content"]
    for m in call_kwargs["messages"]
    if m.get("role") == "tool"
  }


def _assistant_tool_call_ids(call_kwargs: dict) -> set[str]:
  ids: set[str] = set()
  for m in call_kwargs["messages"]:
    if m.get("role") == "assistant":
      for tc in m.get("tool_calls") or []:
        ids.add(tc["id"])
  return ids


def _warning_text(caplog) -> str:
  return "\n".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def _request() -> CompletionRequest:
  return CompletionRequest(messages=[Message(role="user", content=[TextBlock(text="hi")])])


UNTERMINATED = '{"path": "/vault/notes/unterminated'


# ---------------------------------------------------------------------------
# AC 1 — stream(): invalid arguments do not raise
# ---------------------------------------------------------------------------


class TestStreamDoesNotRaise:
  @pytest.mark.asyncio
  async def test_truncated_streamed_arguments_do_not_raise_and_stream_ends(self):
    fake = _FakeLiteLLM([_tool_call_stream([("tc_bad", "read_file", UNTERMINATED)])])

    with patch("litellm.acompletion", new=fake):
      events = [e async for e in LiteLLMCallable("m").stream(_request())]

    assert events, "stream() yielded nothing"
    assert events[-1].type == "end"


# ---------------------------------------------------------------------------
# AC 1 — turn continues and the model is told the arguments were invalid JSON
# ---------------------------------------------------------------------------


class TestTurnSurvivesTruncatedStreamedArguments:
  @pytest.mark.asyncio
  async def test_turn_completes_and_model_gets_invalid_json_tool_result(self):
    fake = _FakeLiteLLM([
      _tool_call_stream([("tc_bad", "read_file", UNTERMINATED)]),
      _text_stream("Retrying with valid arguments."),
    ])
    executor = _RecordingExecutor()

    events = await _run_turn(fake, executor)

    assert events[-1].type == "end"
    assert "Retrying with valid arguments." in "".join(e.text for e in events if e.type == "text")
    assert len(fake.calls) == 2, "the model must get a follow-up call after the malformed tool call"

    followup = fake.calls[1]
    assert "tc_bad" in _assistant_tool_call_ids(followup), (
      "the malformed call must stay in the assistant message so its tool result is paired"
    )
    tool_results = _tool_messages(followup)
    assert "tc_bad" in tool_results, f"no tool result for the malformed call: {tool_results!r}"
    result_text = tool_results["tc_bad"].lower()
    assert "invalid" in result_text and "json" in result_text, (
      f"tool result must state the arguments were invalid JSON, got {tool_results['tc_bad']!r}"
    )
    assert "truncat" not in result_text, (
      "a tool_calls finish is not a truncation and must not be reported to the model as one"
    )

  @pytest.mark.asyncio
  async def test_valid_call_alongside_malformed_call_still_executes_normally(self):
    fake = _FakeLiteLLM([
      _tool_call_stream([
        ("tc_good", "list_dir", '{"path": "/vault"}'),
        ("tc_bad", "read_file", UNTERMINATED),
      ]),
      _text_stream("done"),
    ])
    executor = _RecordingExecutor()

    await _run_turn(fake, executor)

    good = [b for b in executor.blocks if b.id == "tc_good"]
    assert len(good) == 1
    assert good[0].name == "list_dir"
    assert good[0].input == {"path": "/vault"}

    tool_results = _tool_messages(fake.calls[1])
    assert tool_results["tc_good"] == "EXECUTED list_dir"
    bad_text = tool_results["tc_bad"].lower()
    assert "invalid" in bad_text and "json" in bad_text


# ---------------------------------------------------------------------------
# AC 2 — WARNING log with raw arguments (bounded), tool name, finish_reason
# ---------------------------------------------------------------------------


class TestStreamWarningLog:
  @pytest.mark.asyncio
  async def test_warning_contains_raw_arguments_tool_name_and_finish_reason(self, caplog):
    fake = _FakeLiteLLM([_tool_call_stream([("tc_bad", "read_file", UNTERMINATED)], finish_reason="tool_calls")])

    with caplog.at_level(logging.WARNING):
      with patch("litellm.acompletion", new=fake):
        [e async for e in LiteLLMCallable("m").stream(_request())]

    logged = _warning_text(caplog)
    assert UNTERMINATED in logged, f"raw arguments missing from WARNING log: {logged!r}"
    assert "read_file" in logged
    assert "tool_calls" in logged, "finish_reason missing from WARNING log"

  @pytest.mark.asyncio
  async def test_logged_raw_arguments_are_truncated_to_a_bounded_length(self, caplog):
    huge = '{"content": "' + "x" * 100_000
    fake = _FakeLiteLLM([_tool_call_stream([("tc_bad", "write_file", huge)])])

    with caplog.at_level(logging.WARNING):
      with patch("litellm.acompletion", new=fake):
        [e async for e in LiteLLMCallable("m").stream(_request())]

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings, "no WARNING logged for malformed arguments"
    joined = "\n".join(warnings)
    assert '{"content": "xxxx' in joined, "the start of the raw arguments must be logged"
    assert len(joined) < 10_000, f"raw arguments not truncated: {len(joined)} chars logged"


# ---------------------------------------------------------------------------
# AC 3 — finish_reason "length" with a partial tool call is reported as truncation
# ---------------------------------------------------------------------------


class TestLengthFinishWithPartialToolCall:
  @pytest.mark.asyncio
  async def test_length_finish_turn_continues_and_truncation_is_reported(self, caplog):
    fake = _FakeLiteLLM([
      _tool_call_stream([("tc_cut", "write_file", '{"path": "a.md", "content": "partial')], finish_reason="length"),
      _text_stream("I will write a shorter file."),
    ])
    executor = _RecordingExecutor()

    with caplog.at_level(logging.WARNING):
      events = await _run_turn(fake, executor)

    assert events[-1].type == "end"
    assert len(fake.calls) == 2
    tool_results = _tool_messages(fake.calls[1])
    assert "tc_cut" in tool_results, "the cut-off call must receive a tool result"

    logged = _warning_text(caplog)
    assert "length" in logged, "finish_reason missing from WARNING log"
    assert "truncat" in tool_results["tc_cut"].lower(), (
      "the model must be told its tool call was truncated, "
      f"got tool result {tool_results['tc_cut']!r}"
    )

  @pytest.mark.asyncio
  async def test_length_finish_with_parseable_arguments_is_reported_as_truncation(self, caplog):
    fake = _FakeLiteLLM([_tool_call_stream([("tc_len", "write_file", '{"path": "a.md"}')], finish_reason="length")])

    with caplog.at_level(logging.WARNING):
      with patch("litellm.acompletion", new=fake):
        events = [e async for e in LiteLLMCallable("m").stream(_request())]

    assert events[-1].type == "end"
    logged = _warning_text(caplog)
    assert "length" in logged, f"finish_reason missing from WARNING log: {logged!r}"
    assert "truncat" in logged.lower(), f"truncation not reported in WARNING log: {logged!r}"


# ---------------------------------------------------------------------------
# AC 1 + AC 2 — complete(): invalid non-streamed arguments
# ---------------------------------------------------------------------------


class TestCompleteInvalidArguments:
  @pytest.mark.asyncio
  async def test_invalid_arguments_do_not_raise_and_call_is_returned(self):
    resp = _completion_response([("tc_bad", "read_file", UNTERMINATED)])

    with patch("litellm.acompletion", return_value=resp):
      result = await LiteLLMCallable("m").complete(_request())

    tool_blocks = [b for b in result.content if isinstance(b, ToolUseBlock)]
    assert [(b.id, b.name) for b in tool_blocks] == [("tc_bad", "read_file")], (
      "the malformed call must still be returned so the caller can answer it"
    )
    assert result.stop_reason == "tool_use"

  @pytest.mark.asyncio
  async def test_valid_call_alongside_invalid_call_is_parsed_normally(self):
    resp = _completion_response([
      ("tc_good", "list_dir", '{"path": "/vault"}'),
      ("tc_bad", "read_file", "{not json"),
    ])

    with patch("litellm.acompletion", return_value=resp):
      result = await LiteLLMCallable("m").complete(_request())

    by_id = {b.id: b for b in result.content if isinstance(b, ToolUseBlock)}
    assert by_id["tc_good"].input == {"path": "/vault"}
    assert "tc_bad" in by_id

  @pytest.mark.asyncio
  async def test_warning_contains_raw_arguments_tool_name_and_finish_reason(self, caplog):
    resp = _completion_response([("tc_bad", "read_file", UNTERMINATED)], finish_reason="content_filter")

    with caplog.at_level(logging.WARNING):
      with patch("litellm.acompletion", return_value=resp):
        await LiteLLMCallable("m").complete(_request())

    logged = _warning_text(caplog)
    assert UNTERMINATED in logged, f"raw arguments missing from WARNING log: {logged!r}"
    assert "read_file" in logged
    assert "content_filter" in logged, "finish_reason missing from WARNING log"


# ---------------------------------------------------------------------------
# AC 5 — valid tool calls behave exactly as before, end to end
# ---------------------------------------------------------------------------


class TestValidToolCallUnchanged:
  @pytest.mark.asyncio
  async def test_valid_streamed_call_executes_with_parsed_input_and_no_warning(self, caplog):
    args = {"path": "/vault", "depth": 2}
    fake = _FakeLiteLLM([
      _tool_call_stream([("tc_ok", "list_dir", json.dumps(args))]),
      _text_stream("Here is the listing."),
    ])
    executor = _RecordingExecutor()

    with caplog.at_level(logging.WARNING):
      await _run_turn(fake, executor)

    assert [(b.id, b.name, b.input) for b in executor.blocks] == [("tc_ok", "list_dir", args)]
    assert _tool_messages(fake.calls[1]) == {"tc_ok": "EXECUTED list_dir"}
    assert "list_dir" not in _warning_text(caplog)


# ---------------------------------------------------------------------------
# AC 1 + AC 5 — the conversation stays protocol-valid across turns
# ---------------------------------------------------------------------------


def _unpaired_tool_results(call_kwargs: dict) -> list[str]:
  """tool_call_ids of tool messages with no matching id in a PRECEDING assistant tool_calls."""
  seen: set[str] = set()
  orphans: list[str] = []
  for m in call_kwargs["messages"]:
    if m.get("role") == "assistant":
      for tc in m.get("tool_calls") or []:
        seen.add(tc["id"])
    elif m.get("role") == "tool" and m["tool_call_id"] not in seen:
      orphans.append(m["tool_call_id"])
  return orphans


def _unanswered_tool_calls(call_kwargs: dict) -> list[str]:
  """Assistant tool_calls ids with no LATER tool message carrying that tool_call_id."""
  pending: list[str] = []
  for m in call_kwargs["messages"]:
    if m.get("role") == "assistant":
      pending.extend(tc["id"] for tc in m.get("tool_calls") or [])
    elif m.get("role") == "tool" and m["tool_call_id"] in pending:
      pending.remove(m["tool_call_id"])
  return pending


async def _run_two_turns(fake: _FakeLiteLLM, executor: _RecordingExecutor) -> dict:
  """Run two user turns on one SR2 session; return the kwargs of the final LLM call."""
  from sr2.orchestrator import SR2

  sr2 = SR2(
    pipeline_config=make_minimal_config(),
    llm=LiteLLMCallable("test-model"),
    token_counter=CharacterTokenCounter(),
    tool_executor=executor,
  )
  with patch("litellm.acompletion", new=fake):
    turn1 = [e async for e in sr2.turn(make_user_input("scan the vault"))]
    assert turn1[-1].type == "end"
    turn2 = [e async for e in sr2.turn(make_user_input("now summarize"))]
    assert turn2[-1].type == "end"
  return fake.calls[-1]


class TestSessionHistoryStaysPairedAcrossTurns:
  @pytest.mark.asyncio
  async def test_mixed_batch_every_tool_result_in_next_turn_is_paired(self):
    fake = _FakeLiteLLM([
      _tool_call_stream([
        ("tc_good", "list_dir", '{"path": "/vault"}'),
        ("tc_bad", "read_file", UNTERMINATED),
      ]),
      _text_stream("Scanned."),
      _text_stream("Summary."),
    ])

    turn2_request = await _run_two_turns(fake, _RecordingExecutor())

    assert len(fake.calls) == 3
    assert _unpaired_tool_results(turn2_request) == [], (
      "every tool result in the next turn's history must follow an assistant tool_calls entry with its id"
    )
    assert _unanswered_tool_calls(turn2_request) == [], (
      "every assistant tool_calls entry in the next turn's history must have a later tool result"
    )
    assert {"tc_good", "tc_bad"} <= _assistant_tool_call_ids(turn2_request)

  @pytest.mark.asyncio
  async def test_all_malformed_batch_every_tool_result_in_next_turn_is_paired(self):
    fake = _FakeLiteLLM([
      _tool_call_stream([("tc_bad", "read_file", UNTERMINATED)]),
      _text_stream("Retried."),
      _text_stream("Summary."),
    ])

    turn2_request = await _run_two_turns(fake, _RecordingExecutor())

    assert len(fake.calls) == 3
    assert _unpaired_tool_results(turn2_request) == [], (
      "every tool result in the next turn's history must follow an assistant tool_calls entry with its id"
    )
    assert _unanswered_tool_calls(turn2_request) == [], (
      "every assistant tool_calls entry in the next turn's history must have a later tool result"
    )
    assert "tc_bad" in _assistant_tool_call_ids(turn2_request), (
      "the malformed call must remain in the assistant tool_calls history"
    )

  @pytest.mark.asyncio
  async def test_valid_batch_every_tool_result_in_next_turn_is_paired(self):
    fake = _FakeLiteLLM([
      _tool_call_stream([("tc_ok", "list_dir", '{"path": "/vault"}')]),
      _text_stream("Scanned."),
      _text_stream("Summary."),
    ])

    turn2_request = await _run_two_turns(fake, _RecordingExecutor())

    assert _unpaired_tool_results(turn2_request) == []
    assert _unanswered_tool_calls(turn2_request) == []
    assert _tool_messages(turn2_request) == {"tc_ok": "EXECUTED list_dir"}


# ---------------------------------------------------------------------------
# AC 5 — text alongside tool calls: history and tool_use_emitted unchanged
# ---------------------------------------------------------------------------


def _text_then_tool_calls(text: str, calls: list[tuple[str, str, str]]) -> list[MagicMock]:
  return [_chunk(_delta(content=text))] + _tool_call_stream(calls)


class TestTextWithToolCallsUnchanged:
  @pytest.mark.asyncio
  async def test_text_plus_valid_call_next_turn_history_matches_pre_change_behavior(self):
    fake = _FakeLiteLLM([
      _text_then_tool_calls("Let me look.", [("tc_ok", "list_dir", '{"path": "/vault"}')]),
      _text_stream("Scanned."),
      _text_stream("Summary."),
    ])

    turn2_request = await _run_two_turns(fake, _RecordingExecutor())

    # Captured from the pre-change code (aa7229e) for this exact scenario,
    # except the assistant tool-call message now keeps its text (dec-849).
    non_system = [m for m in turn2_request["messages"] if m["role"] != "system"]
    assert non_system == [
      {"role": "user", "content": "scan the vault"},
      {
        "role": "assistant",
        "content": "Let me look.",
        "tool_calls": [
          {
            "id": "tc_ok",
            "type": "function",
            "function": {"name": "list_dir", "arguments": '{"path": "/vault"}'},
          }
        ],
      },
      {"role": "tool", "tool_call_id": "tc_ok", "content": "EXECUTED list_dir"},
      {"role": "assistant", "content": "Scanned."},
      {"role": "user", "content": "now summarize"},
    ]


async def _tool_use_emitted_payloads(fake: _FakeLiteLLM) -> list[list]:
  """Run one turn and return the data of every tool_use_emitted engine-bus event."""
  from sr2.orchestrator import SR2

  sr2 = SR2(
    pipeline_config=make_minimal_config(),
    llm=LiteLLMCallable("test-model"),
    token_counter=CharacterTokenCounter(),
    tool_executor=_RecordingExecutor(),
  )
  collected: list = []
  sr2.bus.subscribe("tool_use_emitted", lambda e: collected.append(e))
  with patch("litellm.acompletion", new=fake):
    [e async for e in sr2.turn(make_user_input("scan the vault"))]
  return [e.data for e in collected]


class TestToolUseEmittedBusPayload:
  @pytest.mark.asyncio
  async def test_text_plus_valid_call_payload_holds_only_tool_use_blocks(self):
    fake = _FakeLiteLLM([
      _text_then_tool_calls("Let me look.", [("tc_ok", "list_dir", '{"path": "/vault"}')]),
      _text_stream("Scanned."),
    ])

    payloads = await _tool_use_emitted_payloads(fake)

    assert len(payloads) == 1
    payload = payloads[0]
    assert all(isinstance(b, ToolUseBlock) for b in payload), (
      f"tool_use_emitted data must be a list of ToolUseBlock only, got {[type(b).__name__ for b in payload]}"
    )
    assert [(b.id, b.name, b.input) for b in payload] == [("tc_ok", "list_dir", {"path": "/vault"})]

  @pytest.mark.asyncio
  async def test_text_plus_mixed_calls_payload_holds_only_tool_use_blocks_including_malformed(self):
    fake = _FakeLiteLLM([
      _text_then_tool_calls("Let me look.", [
        ("tc_good", "list_dir", '{"path": "/vault"}'),
        ("tc_bad", "read_file", UNTERMINATED),
      ]),
      _text_stream("Scanned."),
    ])

    payloads = await _tool_use_emitted_payloads(fake)

    assert len(payloads) == 1
    payload = payloads[0]
    assert all(isinstance(b, ToolUseBlock) for b in payload), (
      f"tool_use_emitted data must be a list of ToolUseBlock only, got {[type(b).__name__ for b in payload]}"
    )
    assert {b.id for b in payload} == {"tc_good", "tc_bad"}, (
      "every tool call, malformed ones included, must be in tool_use_emitted"
    )


# ---------------------------------------------------------------------------
# obsidian-2sr3 — the malformed signal is one typed contract (ToolInputError),
# built once by a helper shared by stream() and complete().
# ---------------------------------------------------------------------------

import inspect as _inspect
import sys

from sr2.integrations import litellm as _litellm_module


def _stream_malformed_event(events: list, call_id: str):
  """The tool_use StreamEvent for call_id, with a typed error pinned non-None."""
  matches = [
    e for e in events
    if e.type == "tool_use" and e.tool_use_id == call_id and e.tool_input_error is not None
  ]
  assert len(matches) == 1, (
    f"expected exactly one malformed tool_use event for {call_id}, got {matches!r}"
  )
  return matches[0]


class TestStreamCarriesTypedSignal:
  """Case r1/r2 (AC2): the event's malformed signal is the typed field; the
  generic meta channel never carries it."""

  @pytest.mark.asyncio
  async def test_unparseable_streamed_call_signals_typed_invalid_arguments(self):
    fake = _FakeLiteLLM([_tool_call_stream([("tc_bad", "read_file", UNTERMINATED)])])

    with patch("litellm.acompletion", new=fake):
      events = [e async for e in LiteLLMCallable("m").stream(_request())]

    event = _stream_malformed_event(events, "tc_bad")
    err = event.tool_input_error
    assert isinstance(err, ToolInputError)
    assert err.truncated is False, "a tool_calls finish is not a truncation"
    assert err.error, "the parse error text must be carried"
    assert err.raw_arguments == UNTERMINATED
    assert event.tool_input == {}
    # The old stringly-typed channel is gone from the event.
    assert not event.meta, (
      f"the malformed signal must not travel in meta anymore, got {event.meta!r}"
    )

  @pytest.mark.asyncio
  async def test_length_finish_unparseable_call_signals_typed_truncation(self):
    fake = _FakeLiteLLM([
      _tool_call_stream([("tc_cut", "write_file", UNTERMINATED)], finish_reason="length"),
    ])

    with patch("litellm.acompletion", new=fake):
      events = [e async for e in LiteLLMCallable("m").stream(_request())]

    event = _stream_malformed_event(events, "tc_cut")
    assert isinstance(event.tool_input_error, ToolInputError)
    assert event.tool_input_error.truncated is True
    assert event.tool_input_error.raw_arguments == UNTERMINATED
    assert not event.meta


class TestCompleteCarriesTypedSignal:
  """Case r3 (AC3): complete()'s block carries the typed field, not a meta dict."""

  @pytest.mark.asyncio
  async def test_unparseable_complete_call_carries_typed_field_not_meta(self):
    resp = _completion_response([("tc_bad", "read_file", "{not json")])

    with patch("litellm.acompletion", return_value=resp):
      result = await LiteLLMCallable("m").complete(_request())

    by_id = {b.id: b for b in result.content if isinstance(b, ToolUseBlock)}
    block = by_id["tc_bad"]
    assert isinstance(block.tool_input_error, ToolInputError)
    assert block.tool_input_error.truncated is False
    assert block.tool_input_error.error
    assert block.tool_input_error.raw_arguments == "{not json"
    assert block.input == {}
    # r3: the signal is the typed field — the generic meta channel is not it.
    assert block.meta == {}, (
      f"complete() must not rebuild the malformed signal as a meta dict, got {block.meta!r}"
    )

  @pytest.mark.asyncio
  async def test_valid_complete_call_has_no_error_field_and_no_meta(self):
    resp = _completion_response([("tc_good", "list_dir", '{"path": "/vault"}')])

    with patch("litellm.acompletion", return_value=resp):
      result = await LiteLLMCallable("m").complete(_request())

    by_id = {b.id: b for b in result.content if isinstance(b, ToolUseBlock)}
    assert by_id["tc_good"].tool_input_error is None
    assert by_id["tc_good"].meta == {}


class TestOneConstructionSiteShared:
  """Case r3/r4 (AC1, AC3): the warning and the signal come from ONE helper
  that both paths call, and the signal is built nowhere else."""

  def test_malformed_signal_is_constructed_in_exactly_one_source_location(self):
    src = _inspect.getsource(_litellm_module)
    # _malformed_tool_use is the single construction site; stream() may tag a
    # parsed-but-length-driven call with the same contract, but complete()
    # must go through _malformed_tool_use like stream() does — no second
    # builder.
    assert src.count("ToolInputError(") == 2, (
      "expected exactly two ToolInputError( sites: the shared _malformed_tool_use "
      "builder and the length-boundary tag on parsed stream calls"
    )
    assert src.count("_malformed_tool_use(") == 3, (
      "expected the definition plus exactly two call sites (stream and complete)"
    )
    complete_src = _inspect.getsource(LiteLLMCallable.complete)
    assert "_malformed_tool_use(" in complete_src, (
      "complete() must build malformed calls through the shared helper"
    )
    assert "ToolInputError(" not in complete_src, (
      "complete() must not construct the contract itself"
    )

  @pytest.mark.asyncio
  async def test_warning_text_is_identical_on_stream_and_complete_for_same_input(self, caplog):
    with caplog.at_level(logging.WARNING):
      with patch("litellm.acompletion", new=_FakeLiteLLM([
        _tool_call_stream([("tc_bad", "read_file", UNTERMINATED)]),
      ])):
        [e async for e in LiteLLMCallable("m").stream(_request())]
      with patch("litellm.acompletion", return_value=_completion_response([
        ("tc_bad", "read_file", UNTERMINATED),
      ])):
        await LiteLLMCallable("m").complete(_request())

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2, f"expected one WARNING per path, got {warnings!r}"
    assert warnings[0] == warnings[1], (
      "AC3: complete()'s warning must equal the stream-path format — one helper, no second format"
    )
    # And it is the message the orchestrator's tool result is built from.
    assert UNTERMINATED in warnings[0]
    assert "read_file" in warnings[0]


class TestRealProducerToOrchestratorSeam:
  """obsidian-2sr3 direct-bead seam: the REAL LiteLLMCallable producer feeds
  the REAL orchestrator. The typed signal, not a hand-shaped dict, is what
  keeps the malformed call unexecuted and explanatory (AC2)."""

  @pytest.mark.asyncio
  async def test_unparseable_call_from_real_stream_executes_never_and_answers_invalid_json(self):
    fake = _FakeLiteLLM([
      _tool_call_stream([("tc_bad", "read_file", UNTERMINATED)]),
      _text_stream("Retrying."),
    ])
    executor = _RecordingExecutor()

    events = await _run_turn(fake, executor)

    assert events[-1].type == "end"
    assert executor.blocks == [], "the malformed call must never reach the executor"
    tool_results = _tool_messages(fake.calls[1])
    assert "tc_bad" in tool_results
    result_text = tool_results["tc_bad"].lower()
    assert "invalid" in result_text and "json" in result_text
    assert "truncat" not in result_text

  @pytest.mark.asyncio
  async def test_truncated_call_from_real_stream_executes_never_and_answers_truncation(self):
    fake = _FakeLiteLLM([
      _tool_call_stream([("tc_cut", "write_file", UNTERMINATED)], finish_reason="length"),
      _text_stream("Shorter next time."),
    ])
    executor = _RecordingExecutor()

    events = await _run_turn(fake, executor)

    assert events[-1].type == "end"
    assert executor.blocks == [], "a truncated call must never reach the executor"
    tool_results = _tool_messages(fake.calls[1])
    assert "tc_cut" in tool_results
    assert "truncat" in tool_results["tc_cut"].lower()


class TestLengthFinishWithParsedArgumentsStillExecutes:
  """obsidian-2sr3 repair: a length-boundary notice on a call whose arguments
  parsed cleanly is NOT the malformed signal. Base executed such a call (its
  meta carried only the truncation tag, and the gate read invalid_arguments);
  case-table row r1 refuses only a call whose arguments are partial, so a
  cleanly parsed one must still reach the executor."""

  @pytest.mark.asyncio
  async def test_parsed_call_under_length_finish_reaches_the_executor(self):
    fake = _FakeLiteLLM([
      _tool_call_stream([("tc_len", "write_file", '{"path": "a.md"}')], finish_reason="length"),
      _text_stream("done"),
    ])
    executor = _RecordingExecutor()

    events = await _run_turn(fake, executor)

    assert events[-1].type == "end"
    assert [(b.id, b.name, b.input) for b in executor.blocks] == [
      ("tc_len", "write_file", {"path": "a.md"})
    ], "a call whose arguments parsed cleanly must execute even under finish_reason=length"
    tool_results = _tool_messages(fake.calls[1])
    assert tool_results == {"tc_len": "EXECUTED write_file"}, (
      f"the model must get the real execution result, not a refusal, got {tool_results!r}"
    )
    assert "not executed" not in tool_results["tc_len"], (
      f"the executed call must not carry a refusal message, got {tool_results['tc_len']!r}"
    )

  @pytest.mark.asyncio
  async def test_parsed_under_length_and_partial_under_length_differ_in_outcome(self):
    fake = _FakeLiteLLM([
      _tool_call_stream([
        ("tc_len", "write_file", '{"path": "a.md"}'),
        ("tc_cut", "read_file", UNTERMINATED),
      ], finish_reason="length"),
      _text_stream("done"),
    ])
    executor = _RecordingExecutor()

    await _run_turn(fake, executor)

    assert [b.id for b in executor.blocks] == ["tc_len"], (
      "only the cleanly parsed call executes; the partial one stays refused"
    )
    tool_results = _tool_messages(fake.calls[1])
    assert tool_results["tc_len"] == "EXECUTED write_file"
    assert "truncat" in tool_results["tc_cut"].lower(), (
      f"the partial call must still be answered with the truncation refusal, got {tool_results['tc_cut']!r}"
    )
    assert "not executed" in tool_results["tc_cut"]


class TestNoticeAndMalformedAreDistinctStates:
  """obsidian-2sr3 repair: the seam keeps the length-boundary notice and the
  malformed signal apart — is_malformed() is the single read that decides."""

  def test_is_malformed_across_the_three_states(self):
    assert is_malformed(None) is False, "absence is never malformed"
    unparseable = ToolInputError(error="Expecting value: line 1 column 1", raw_arguments="{not json")
    assert is_malformed(unparseable) is True, "unparseable arguments are malformed"
    partial_under_length = ToolInputError(
      error="Expecting value: line 1 column 1", raw_arguments=UNTERMINATED, truncated=True
    )
    assert is_malformed(partial_under_length) is True, (
      "arguments cut off mid-JSON by the length limit are malformed (case r1)"
    )
    notice = ToolInputError(
      arguments_complete=True,
      error="arguments complete but the stream hit the output length limit",
      truncated=True,
    )
    assert is_malformed(notice) is False, (
      "a length-boundary notice on arguments that parsed cleanly is not malformed"
    )

  def test_refusal_text_for_the_malformed_states_is_unchanged(self):
    """The repair must not reword the case-table refusals (r1, r2)."""
    from sr2.orchestrator import _malformed_tool_call_message

    partial = _malformed_tool_call_message(
      "write_file", ToolInputError(error="unterminated string", truncated=True)
    )
    assert partial == (
      "Tool call 'write_file' was truncated by the output length limit before its "
      "arguments were complete (arguments ended mid-JSON: unterminated string). The "
      "call was not executed. Retry with a shorter or split-up argument payload."
    ), f"r1 refusal text changed: {partial!r}"
    invalid = _malformed_tool_call_message(
      "read_file", ToolInputError(error="Expecting value: line 1 column 1")
    )
    assert invalid == (
      "Tool call 'read_file' was not executed: its arguments are invalid JSON "
      "(parse error: Expecting value: line 1 column 1). Retry with valid JSON arguments."
    ), f"r2 refusal text changed: {invalid!r}"

  @pytest.mark.asyncio
  async def test_length_finish_on_parsed_call_carries_only_the_notice(self):
    """Producer pin: the notice is typed, stays off the malformed channel's
    meaning (arguments_complete), and the parsed input travels unchanged."""
    fake = _FakeLiteLLM([
      _tool_call_stream([("tc_len", "write_file", '{"path": "a.md"}')], finish_reason="length"),
    ])

    with patch("litellm.acompletion", new=fake):
      events = [e async for e in LiteLLMCallable("m").stream(_request())]

    matches = [e for e in events if e.type == "tool_use" and e.tool_use_id == "tc_len"]
    assert len(matches) == 1
    event = matches[0]
    assert event.tool_input == {"path": "a.md"}, "the parsed arguments must travel on the event"
    assert isinstance(event.tool_input_error, ToolInputError)
    assert event.tool_input_error.arguments_complete is True
    assert event.tool_input_error.truncated is True
    assert is_malformed(event.tool_input_error) is False, (
      "the notice must not read as the malformed signal"
    )
    assert not event.meta, f"the notice must not travel in meta, got {event.meta!r}"

  @pytest.mark.asyncio
  async def test_notice_and_truncated_partial_differ_at_the_seam(self):
    """One stream, one finish_reason=length, two calls: the producer marks the
    parsed call complete and the partial one malformed."""
    fake = _FakeLiteLLM([
      _tool_call_stream([
        ("tc_len", "write_file", '{"path": "a.md"}'),
        ("tc_cut", "read_file", UNTERMINATED),
      ], finish_reason="length"),
    ])

    with patch("litellm.acompletion", new=fake):
      events = [e async for e in LiteLLMCallable("m").stream(_request())]

    by_id = {e.tool_use_id: e for e in events if e.type == "tool_use"}
    parsed = by_id["tc_len"].tool_input_error
    partial = _stream_malformed_event(events, "tc_cut").tool_input_error
    assert is_malformed(partial) is True and partial.truncated is True
    assert by_id["tc_len"].tool_input == {"path": "a.md"}
    assert by_id["tc_cut"].tool_input == {}
    assert parsed is not None and is_malformed(parsed) is False
    assert parsed != partial, (
      "the notice and the truncated-malformed signal must not be the same value"
    )
    assert partial.arguments_complete is False and parsed.arguments_complete is True


class TestContractTyping:
  """Case r4 (AC1): both carriers expose the signal as a typed field."""

  def test_carrier_fields_are_typed(self):
    assert StreamEvent.model_fields["tool_input_error"].annotation == ToolInputError | None
    assert ToolUseBlock.model_fields["tool_input_error"].annotation == ToolInputError | None
    err = ToolInputError(error="boom")
    assert err.truncated is False and err.raw_arguments == ""

  def test_malformed_path_holds_no_magic_string_reads(self):
    """r4: zero 'invalid_arguments'/'truncated'/'raw_arguments' magic-key
    accesses remain on the malformed path in the integration and orchestrator."""
    integration_src = _inspect.getsource(_litellm_module)
    orch_src = _inspect.getsource(sys.modules["sr2.orchestrator"])
    for src, label in ((integration_src, "integrations/litellm.py"), (orch_src, "orchestrator.py")):
      assert '"invalid_arguments"' not in src, f"magic key left in {label}"
      assert "'invalid_arguments'" not in src, f"magic key left in {label}"
      assert '"raw_arguments"' not in src, f"magic key left in {label}"
      assert "'raw_arguments'" not in src, f"magic key left in {label}"
      assert 'meta["truncated"]' not in src, f"magic key left in {label}"
      assert "meta['truncated']" not in src, f"magic key left in {label}"
      assert '.get("truncated")' not in src, f"magic key read left in {label}"
      assert ".get('truncated')" not in src, f"magic key read left in {label}"
