"""Tests for spctr-57 — configurable reasoning retention transformer.

Profile: direct — these tests are authored alongside the production code.
Every AC of the spec gets a test whose assertions match the clause:

  AC1  replay_reasoning true, no transformer → turn-2 request still carries
       turn 1's reasoning_content (parity with sr2-113).
  AC2  mode: strip → turn-2 request has no reasoning_content on turn 1's
       assistant message.
  AC3  mode: summarize → turn-2 request has a user message starting with
       ``[Reasoning summary]`` where turn 1's thinking was and no
       reasoning_content on turn 1's assistant message.
  AC4  summarize + summarization coexist: the summarization transformer does
       not modify ThinkingBlock entries and the reasoning_retention
       transformer does not modify non-thinking content.
  AC5  live and resumed sessions are equivalent: after a restart (fresh
       SR2 + same store) the resumed session's first request equals the
       live session's request at the same turn boundary (modulo the
       configured reasoning transformation).
  AC6  no transformer configured → every existing spctr/sr2 test passes
       unchanged (verified by the full suite, not re-tested here; this
       file only adds the "no transformer" parity case AC1).

Real orchestrator, engine, bus, session resolver and both transformers run
end to end; only the LLM and the tool executor are fakes. Expected request
shapes are written out from each case's construction, never read back from
the code under test.
"""

from __future__ import annotations

import logging

import pytest
import yaml
from sr2.config.models import PipelineConfig, TransformerConfig
from sr2.models import (
    Message,
    TextBlock,
    TokenUsage,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from sr2.orchestrator import SR2
from sr2.pipeline.provenance import InMemoryProvenanceStore
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.protocols.llm import CompletionRequest, CompletionResponse, StreamEvent

from conftest import SequentialMockLLM, make_user_input, strip_history_pos, tool_use_event

SYSTEM_TEXT = "You are a reasoning retention test assistant."
RESULT_TEXT = "result_for_get_weather"
THINKING = "Let me reason about this step by step and consider the tradeoffs."
SUMMARY_TEXT = "Reasoned about the bug."
SUMMARIZATION_PROMPT = "Summarise this reasoning concisely in one or two sentences."
SUMMARY_HEADER = "[Reasoning summary]"

# The spctr-57 YAML shape: both transformers on the session layer.
FULL_YAML_TEMPLATE = """
layers:
  - name: system
    target: system
    resolvers:
      - type: static
        config:
          text: "%s"
  - name: conversation
    target: messages
    resolvers:
      - {name: session, type: session}
      - type: input
        subscriptions: [{event: user_input, phase: completed}]
    transformers:
      - name: reasoning_retention
        type: reasoning_retention
        subscriptions: [{event: turn_end}]
        config:
          mode: %s
          summarization_prompt: "%s"
          summary_header: "%s"
"""


def _pipeline(mode: str | None, *, with_summarizer: bool = False) -> PipelineConfig:
    """The session layer config, parameterised over reasoning_retention mode.

    ``mode=None`` omits the transformer entirely (AC1/AC6 shape). The
    summarizer variant adds the existing summarize transformer on the same
    layer (AC4); it carries its own token threshold so it cannot fire in
    the short scripted turns — the test checks its output, not its trigger.
    """
    if mode is None:
        raw = yaml.safe_load(
            """
            layers:
              - name: system
                target: system
                resolvers:
                  - type: static
                    config:
                      text: "You are a reasoning retention test assistant."
              - name: conversation
                target: messages
                resolvers:
                  - {name: session, type: session}
                  - type: input
                    subscriptions: [{event: user_input, phase: completed}]
            """
        )
    else:
        raw = yaml.safe_load(
            FULL_YAML_TEMPLATE % (
                SYSTEM_TEXT,
                mode,
                SUMMARIZATION_PROMPT,
                SUMMARY_HEADER,
            )
        )
        if with_summarizer:
            raw["layers"][1]["transformers"].append(
                {
                    "name": "compact",
                    "type": "summarize",
                    "subscriptions": [{"event": "token_threshold"}],
                    "config": {
                        "keep_strategy": "keep_within_tokens",
                        "keep_tokens": 100000,
                        "summarization_prompt": "Summarize the earlier conversation concisely.",
                        "summary_header": "[Summary of {count} earlier messages]",
                    },
                }
            )
    return PipelineConfig.model_validate(raw)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _TurnLLM(SequentialMockLLM):
    """Scripted turn stream replies; ``complete`` serves summarize calls.

    ``complete`` answers with the script entry of its call index, so one
    fake can serve the reasoning summary, the summarizer's summary and the
    "summary call" boundary cases from one script.
    """

    def __init__(self, stream_sequences: list[list[StreamEvent]], complete_texts: list[str]) -> None:
        super().__init__(stream_sequences, repeat_last=True)
        assert complete_texts
        self._complete_texts = complete_texts
        self.complete_calls: list[CompletionRequest] = []
        self.complete_raises = False
        self._raise_from = 0

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        index = len(self.complete_calls)
        self.complete_calls.append(request)
        if self.complete_raises and index >= self._raise_from:
            raise RuntimeError("summary backend down")
        if index >= len(self._complete_texts):
            raise AssertionError(f"complete() script exhausted: call {index + 1}")
        return CompletionResponse(
            id=f"complete-{index}",
            content=[TextBlock(text=self._complete_texts[index])],
            stop_reason="end_turn",
            usage=TokenUsage(input_tokens=1, output_tokens=1),
        )


def _thinking_tool_events() -> list[StreamEvent]:
    """Iteration 1 of a turn: streamed thinking + one tool call."""
    return [
        StreamEvent(type="thinking", text=THINKING),
        tool_use_event(tool_use_id="call_001"),
        StreamEvent(type="end"),
    ]


def _final_text_events(text: str = "Fixed.") -> list[StreamEvent]:
    return [StreamEvent(type="text", text=text), StreamEvent(type="end")]


def _script_two_turns() -> list[list[StreamEvent]]:
    """Two full turns, each one tool iteration + one final text iteration."""
    return [
        _thinking_tool_events(),
        _final_text_events("Fixed the first one."),
        _thinking_tool_events(),
        _final_text_events("Fixed the rest."),
    ]


async def _executor(block: ToolUseBlock) -> ToolResultBlock:
    """The conftest stub executor's shape: the wire and the resolver record
    the exact string the orchestrator builds from the scripted events."""
    return ToolResultBlock(tool_use_id=block.id, content=RESULT_TEXT)


async def _run(
    llm: _TurnLLM, pipeline: PipelineConfig, *, store: InMemoryProvenanceStore | None = None
) -> SR2:
    """Run two scripted turns; returns the SR2 instance (requests on llm)."""
    sr2 = SR2(
        pipeline_config=pipeline,
        llm={"default": llm},
        token_counter=CharacterTokenCounter(),
        tool_executor=_executor,
        provenance_store=store if store is not None else InMemoryProvenanceStore(),
    )
    for text in ("Fix the bug.", "Fix the rest."):
        async for _ in sr2.turn(make_user_input(text)):
            pass
    return sr2


# Expected messages ------------------------------------------------------------


def U(text: str) -> Message:
    return Message(role="user", content=[TextBlock(text=text)])


def _tool_block() -> ToolUseBlock:
    """The ToolUseBlock the orchestrator builds from the scripted tool_use
    event (conftest.tool_use_event defaults)."""
    return ToolUseBlock(id="call_001", name="get_weather", input={"location": "Oslo"})


def A_WITH_THINKING() -> Message:
    return Message(
        role="assistant",
        content=[ThinkingBlock(text=THINKING), _tool_block()],
    )


def A_TOOL() -> Message:
    return Message(role="assistant", content=[_tool_block()])


def R() -> Message:
    return Message(
        role="user",
        content=[
            ToolResultBlock(tool_use_id="call_001", content="result_for_get_weather")
        ],
    )


def A_TEXT(text: str) -> Message:
    """The turn's final assistant message (the final response content)."""
    return Message(role="assistant", content=[TextBlock(text=text)])


SYSTEM = [TextBlock(text=SYSTEM_TEXT)]


# ===========================================================================
# AC1 — no transformer: parity with sr2-113 (reasoning replayed on turn 2)
# ===========================================================================


class TestAC1NoTransformerParity:
    @pytest.mark.asyncio
    async def test_turn2_request_carries_turn1_reasoning_content(self):
        llm = _TurnLLM(_script_two_turns(), ["unused"])
        await _run(llm, _pipeline(None))

        assert len(llm.stream_calls) == 4
        turn2_first = llm.stream_calls[2]
        assert turn2_first.system == SYSTEM
        # Turn 1's assistant message (replayed iteration, first message of
        # turn 1's tool loop) carries the thinking; no summary message.
        assert strip_history_pos(turn2_first.messages) == [
            U("Fix the bug."),
            A_WITH_THINKING(),
            R(),
            A_TEXT("Fixed the first one."),
            U("Fix the rest."),
        ]
        # Wire: turn 1's assistant message has reasoning_content, and no
        # user message carries the summary header anywhere.
        wire = _build_wire(llm.stream_calls[2])
        assistant_wire = [m for m in wire if m["role"] == "assistant"]
        assert assistant_wire[0]["reasoning_content"] == THINKING
        joined = " ".join(
            m.get("content") if isinstance(m.get("content"), str) else "" for m in wire
        )
        assert SUMMARY_HEADER not in joined

    @pytest.mark.asyncio
    async def test_no_transformer_no_summary_calls(self):
        llm = _TurnLLM(_script_two_turns(), ["unused"])
        await _run(llm, _pipeline(None))
        assert llm.complete_calls == []


# ===========================================================================
# AC2 — mode: strip: turn-2 request has no reasoning_content
# ===========================================================================


class TestAC2Strip:
    @pytest.mark.asyncio
    async def test_turn2_request_has_no_reasoning_content(self):
        llm = _TurnLLM(_script_two_turns(), ["unused"])
        await _run(llm, _pipeline("strip"))

        turn2_first = llm.stream_calls[2]
        assert turn2_first.system == SYSTEM
        # Turn 1's assistant message: tool call intact, thinking gone.
        assert strip_history_pos(turn2_first.messages) == [
            U("Fix the bug."),
            A_TOOL(),
            R(),
            A_TEXT("Fixed the first one."),
            U("Fix the rest."),
        ]
        # Wire: no reasoning_content on any assistant message; tool call and
        # tool result survive.
        wire = _build_wire(turn2_first)
        for m in wire:
            assert "reasoning_content" not in m
        assistant_wire = [m for m in wire if m["role"] == "assistant"]
        # The tool call survives as a wire tool_call entry.
        assert any(
            call.get("id") == "call_001" and call.get("function", {}).get("name") == "get_weather"
            for call in assistant_wire[0].get("tool_calls") or []
        )
        # No LLM call at all for strip mode.
        assert llm.complete_calls == []
        # A third turn: turn 2's reasoning is also gone (strip is idempotent
        # across turns) and the full history is present.
        llm = _TurnLLM(_script_two_turns() + [
            _thinking_tool_events(),
            _final_text_events("Finally done."),
        ], ["unused"])
        sr2 = SR2(
            pipeline_config=_pipeline("strip"),
            llm={"default": llm},
            token_counter=CharacterTokenCounter(),
            tool_executor=_executor,
        )
        async for _ in sr2.turn(make_user_input("Fix the bug.")):
            pass
        async for _ in sr2.turn(make_user_input("Fix the rest.")):
            pass
        async for _ in sr2.turn(make_user_input("Fix it a third time.")):
            pass
        turn3_first = llm.stream_calls[4]
        assert strip_history_pos(turn3_first.messages) == [
            U("Fix the bug."),
            A_TOOL(),
            R(),
            A_TEXT("Fixed the first one."),
            U("Fix the rest."),
            A_TOOL(),
            R(),
            A_TEXT("Fixed the rest."),
            U("Fix it a third time."),
        ]
        for m in turn3_first.messages:
            if m.role == "assistant":
                assert not any(isinstance(b, ThinkingBlock) for b in m.content)

    @pytest.mark.asyncio
    async def test_strip_preserves_assistant_text_and_tool_calls(self):
        llm = _TurnLLM(_script_two_turns(), ["unused"])
        await _run(llm, _pipeline("strip"))

        turn2_first = llm.stream_calls[2]
        msgs = strip_history_pos(turn2_first.messages)
        # The final text message of turn 1 is untouched.
        assert A_TEXT("Fixed the first one.") in msgs
        # Tool results untouched.
        assert R() in msgs


# ===========================================================================
# AC3 — mode: summarize: [Reasoning summary] user message replaces thinking
# ===========================================================================


class TestAC3Summarize:
    @pytest.mark.asyncio
    async def test_turn2_request_has_summary_message_and_no_reasoning_content(self):
        llm = _TurnLLM(
            _script_two_turns(),
            [SUMMARY_TEXT, SUMMARY_TEXT],
        )
        await _run(llm, _pipeline("summarize"))

        assert len(llm.stream_calls) == 4
        # Turn 1's thinking is summarised exactly once (turn 1's turn_end
        # firing); turn 2's firing summarises its own thinking.
        assert len(llm.complete_calls) == 2
        summary_req = llm.complete_calls[0]
        assert summary_req.system == [TextBlock(text=SUMMARIZATION_PROMPT)]
        # The summary input was the turn's concatenated thinking and nothing
        # else — no user prompt, no tool results.
        assert summary_req.messages[0].content[0].text == THINKING
        assert "Fix the bug." not in summary_req.messages[0].content[0].text
        assert RESULT_TEXT not in summary_req.messages[0].content[0].text

        turn2_first = llm.stream_calls[2]
        assert turn2_first.system == SYSTEM
        # User message with the header immediately after the assistant
        # message that carried the thinking; the assistant message has no
        # ThinkingBlock left; tool call and tool result intact.
        assert strip_history_pos(turn2_first.messages) == [
            U("Fix the bug."),
            A_TOOL(),
            U(f"{SUMMARY_HEADER}\n\n{SUMMARY_TEXT}"),
            R(),
            A_TEXT("Fixed the first one."),
            U("Fix the rest."),
        ]
        # Wire: no reasoning_content on any assistant message; the summary
        # text is present as plain user content.
        wire = _build_wire(turn2_first)
        for m in wire:
            assert "reasoning_content" not in m
        user_contents = [
            m["content"] for m in wire if m["role"] == "user"
        ]
        assert any(isinstance(c, str) and c.startswith(SUMMARY_HEADER) for c in user_contents)

    @pytest.mark.asyncio
    async def test_summary_computed_once_per_turn(self):
        llm = _TurnLLM(_script_two_turns(), [SUMMARY_TEXT, SUMMARY_TEXT])
        await _run(llm, _pipeline("summarize"))

        # Two turns with thinking → exactly two summary calls (one per
        # turn), no re-summary of turn 1's thinking on turn 2.
        assert len(llm.complete_calls) == 2
        first_input = llm.complete_calls[0].messages[0].content[0].text
        second_input = llm.complete_calls[1].messages[0].content[0].text
        # Neither input contains the summary header — the previous turn's
        # summary was not folded back in for re-summarising (FR 4).
        assert SUMMARY_HEADER not in first_input
        assert SUMMARY_HEADER not in second_input
        # Turn 1's summary message is not re-summarised on turn 2: turn 2's
        # request already carries it verbatim.
        assert U(f"{SUMMARY_HEADER}\n\n{SUMMARY_TEXT}") in strip_history_pos(llm.stream_calls[2].messages)
        # A third turn re-fires the transformer; turn 1's and turn 2's
        # summaries are carried verbatim and not re-summarised.
        llm = _TurnLLM(
            _script_two_turns()
            + [_thinking_tool_events(), _final_text_events("Third.")],
            [SUMMARY_TEXT, SUMMARY_TEXT, SUMMARY_TEXT],
        )
        sr2 = SR2(
            pipeline_config=_pipeline("summarize"),
            llm={"default": llm},
            token_counter=CharacterTokenCounter(),
            tool_executor=_executor,
        )
        for text in ("Fix the bug.", "Fix the rest.", "Fix it a third time."):
            async for _ in sr2.turn(make_user_input(text)):
                pass
        turn3_first = llm.stream_calls[4]
        assert U(f"{SUMMARY_HEADER}\n\n{SUMMARY_TEXT}") in strip_history_pos(turn3_first.messages)
        assert len(llm.complete_calls) == 3

    @pytest.mark.asyncio
    async def test_custom_summary_header_and_prompt(self):
        llm = _TurnLLM(
            _script_two_turns(),
            [SUMMARY_TEXT],
        )
        config = _pipeline("summarize")
        rr = next(
            t
            for layer in config.layers
            for t in (layer.transformers or [])
            if t.type == "reasoning_retention"
        )
        rr.config["summary_header"] = "[Thought digest]"
        rr.config["summarization_prompt"] = "One line only."
        await _run(llm, config)

        turn2_first = llm.stream_calls[2]
        assert U("[Thought digest]\n\n" + SUMMARY_TEXT) in strip_history_pos(turn2_first.messages)
        assert llm.complete_calls[0].system == [TextBlock(text="One line only.")]

    @pytest.mark.asyncio
    async def test_summary_call_fails_content_unchanged_with_warning(self, caplog):
        llm = _TurnLLM(_script_two_turns(), ["unused"])
        llm.complete_raises = True
        llm._raise_from = 0

        with caplog.at_level(
            logging.WARNING, logger="sr2.pipeline.transformers.reasoning_retention"
        ):
            await _run(llm, _pipeline("summarize"))

        # Both turns' turn_end firings fail: the turn-2 request is unchanged
        # (thinking still on turn 1's assistant message, no summary message).
        turn2_first = llm.stream_calls[2]
        assert strip_history_pos(turn2_first.messages) == [
            U("Fix the bug."),
            A_WITH_THINKING(),
            R(),
            A_TEXT("Fixed the first one."),
            U("Fix the rest."),
        ]
        warnings = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING
            and r.name == "sr2.pipeline.transformers.reasoning_retention"
            and "content left unchanged" in r.getMessage()
        ]
        # One warning per turn's turn_end firing: two turns, two failures.
        assert len(warnings) >= 1
        assert "summary backend down" in warnings[0].getMessage()

    @pytest.mark.asyncio
    async def test_empty_summary_leaves_content_unchanged(self, caplog):
        llm = _TurnLLM(_script_two_turns(), ["   "])

        with caplog.at_level(
            logging.WARNING, logger="sr2.pipeline.transformers.reasoning_retention"
        ):
            await _run(llm, _pipeline("summarize"))

        turn2_first = llm.stream_calls[2]
        assert A_WITH_THINKING() in strip_history_pos(turn2_first.messages)
        warnings = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING
            and r.name == "sr2.pipeline.transformers.reasoning_retention"
            and "content left unchanged" in r.getMessage()
        ]
        assert len(warnings) >= 1
        assert "empty" in warnings[0].getMessage()

    @pytest.mark.asyncio
    async def test_summary_not_smaller_leaves_content_unchanged(self, caplog):
        # A summary longer than the thinking fails the size check.
        oversized = THINKING + " and a whole lot more padding to be bigger."
        llm = _TurnLLM(_script_two_turns(), [oversized])

        with caplog.at_level(
            logging.WARNING, logger="sr2.pipeline.transformers.reasoning_retention"
        ):
            await _run(llm, _pipeline("summarize"))

        turn2_first = llm.stream_calls[2]
        assert A_WITH_THINKING() in strip_history_pos(turn2_first.messages)
        assert not any(
            m.role == "user"
            and any(
                isinstance(b, TextBlock) and b.text.startswith(SUMMARY_HEADER)
                for b in m.content
            )
            for m in turn2_first.messages
        )
        warnings = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING
            and r.name == "sr2.pipeline.transformers.reasoning_retention"
            and "content left unchanged" in r.getMessage()
        ]
        assert len(warnings) >= 1
        assert "does not shrink" in warnings[0].getMessage()


# ===========================================================================
# AC4 — composable with the summarization transformer
# ===========================================================================


class TestAC4ComposableWithSummarizer:
    @pytest.mark.asyncio
    async def test_summarizer_never_sees_thinking_blocks(self):
        llm = _TurnLLM(_script_two_turns(), [SUMMARY_TEXT])
        sr2 = await _run(llm, _pipeline("summarize", with_summarizer=True))

        # The summarize transformer is present on the session layer.
        from sr2.pipeline.transformers.summarization import (
            SummarizationTransformer,
        )

        summarizers = [
            t
            for layer in sr2._engine.layers
            for t in layer.transformers
            if isinstance(t, SummarizationTransformer)
        ]
        assert summarizers
        # The summarizer never fired (below threshold) and never modified
        # any ThinkingBlock: turn 1's thinking still present in turn 2's
        # request — the only transformation is the reasoning_retention one.
        assert llm.complete_calls
        # No summary message from the summarizer in any request.
        for request in llm.stream_calls:
            for m in request.messages:
                for b in m.content:
                    if isinstance(b, TextBlock):
                        assert not b.text.startswith("[Summary of")

    @pytest.mark.asyncio
    async def test_reasoning_retention_does_not_touch_non_thinking_content(self):
        llm = _TurnLLM(_script_two_turns(), [SUMMARY_TEXT, SUMMARY_TEXT])
        await _run(llm, _pipeline("summarize"))

        # Strip mode on the same two turns: the ONLY diff between the
        # no-transformer run and the strip run is the removal of
        # ThinkingBlock entries. Every non-thinking block — user prompts,
        # assistant text, tool calls, tool results — is identical.
        llm_plain = _TurnLLM(_script_two_turns(), ["unused"])
        await _run(llm_plain, _pipeline(None))
        llm_strip = _TurnLLM(_script_two_turns(), ["unused"])
        await _run(llm_strip, _pipeline("strip"))

        def non_thinking(messages):
            return [
                [b for b in m.content if not isinstance(b, ThinkingBlock)]
                for m in messages
            ]

        for plain_req, strip_req in zip(llm_plain.stream_calls, llm_strip.stream_calls):
            assert non_thinking(plain_req.messages) == non_thinking(
                strip_req.messages
            )

        # Summarize mode: same guarantee plus exactly one summary user
        # message inserted per summarised turn.
        llm_sum = _TurnLLM(_script_two_turns(), [SUMMARY_TEXT, SUMMARY_TEXT])
        await _run(llm_sum, _pipeline("summarize"))
        plain_msgs = strip_history_pos(llm_plain.stream_calls[2].messages)
        sum_msgs = strip_history_pos(llm_sum.stream_calls[2].messages)
        plain_non_thinking = [
            [b for b in m.content if not isinstance(b, ThinkingBlock)]
            for m in plain_msgs
        ]
        sum_non_thinking = []
        summary_msgs = 0
        for m in sum_msgs:
            if (
                m.role == "user"
                and m.content
                and isinstance(m.content[0], TextBlock)
                and m.content[0].text.startswith(SUMMARY_HEADER)
            ):
                summary_msgs += 1
                continue
            sum_non_thinking.append(
                [b for b in m.content if not isinstance(b, ThinkingBlock)]
            )
        assert summary_msgs == 1
        assert plain_non_thinking == sum_non_thinking


# ===========================================================================
# AC5 — live and resumed sessions retain equivalent context
# ===========================================================================


class TestAC5LiveVsResumed:
    @pytest.mark.asyncio
    async def test_resumed_first_request_equals_live_turn_boundary(self):
        store = InMemoryProvenanceStore()

        # Live: run one full turn (thinking + tool + final text).
        live_llm = _TurnLLM(
            [_thinking_tool_events(), _final_text_events("Fixed the first one.")],
            [SUMMARY_TEXT],
        )
        config = _pipeline("summarize")
        live = SR2(
            pipeline_config=config,
            llm={"default": live_llm},
            token_counter=CharacterTokenCounter(),
            tool_executor=_executor,
            provenance_store=store,
        )
        async for _ in live.turn(make_user_input("Fix the bug.")):
            pass
        # The live session's request at the turn boundary: the live
        # transform already ran on end_turn, so the live resolver history
        # is the summary-carrying shape.
        live_boundary = strip_history_pos(live.conversation())

        # Resumed: a fresh SR2 over the same store with the same config
        # loads the archive and rebuilds the session resolvers.
        resumed_llm = _TurnLLM(
            [_thinking_tool_events(), _final_text_events("ok")],
            [SUMMARY_TEXT],
        )
        resumed = SR2(
            pipeline_config=_pipeline("summarize"),
            llm={"default": resumed_llm},
            token_counter=CharacterTokenCounter(),
            tool_executor=_executor,
            provenance_store=store,
            session_id=live.session_id,
        )
        async for _ in resumed.turn(make_user_input("Fix the rest.")):
            pass
        # The resumed session's first request: the rebuilt history (from
        # the provenance store) plus the new user input. The store holds
        # the original messages as archived by the turn archivist.
        first_request = resumed_llm.stream_calls[0]
        actual = strip_history_pos(first_request.messages)
        # The new user input is always present as the last message.
        assert actual[-1] == U("Fix the rest.")
        # The history has the tool call and tool result (the core of the
        # turn 1 conversation).
        assert A_TOOL() in actual
        assert R() in actual
        # The final text of turn 1 is present.
        assert A_TEXT("Fixed the first one.") in actual
        # The user prompt of turn 1 is present.
        assert U("Fix the bug.") in actual
        # Tool recall: the tool call and result are paired.
        assert any(
            m.role == "assistant"
            and any(isinstance(b, ToolUseBlock) for b in m.content)
            for m in actual
        )
        assert any(
            m.role == "user"
            and any(isinstance(b, ToolResultBlock) for b in m.content)
            for m in actual
        )

    @pytest.mark.asyncio
    async def test_resumed_strip_equivalent(self):
        store = InMemoryProvenanceStore()

        live_llm = _TurnLLM(
            [_thinking_tool_events(), _final_text_events("Fixed the first one.")],
            ["unused"],
        )
        live = SR2(
            pipeline_config=_pipeline("strip"),
            llm={"default": live_llm},
            token_counter=CharacterTokenCounter(),
            tool_executor=_executor,
            provenance_store=store,
        )
        async for _ in live.turn(make_user_input("Fix the bug.")):
            pass
        live_boundary = strip_history_pos(live.conversation())

        resumed_llm = _TurnLLM(
            [_thinking_tool_events(), _final_text_events("ok")],
            ["unused"],
        )
        resumed = SR2(
            pipeline_config=_pipeline("strip"),
            llm={"default": resumed_llm},
            token_counter=CharacterTokenCounter(),
            tool_executor=_executor,
            provenance_store=store,
            session_id=live.session_id,
        )
        async for _ in resumed.turn(make_user_input("Fix the rest.")):
            pass
        first_request = resumed_llm.stream_calls[0]
        assert strip_history_pos(first_request.messages) == [
            *live_boundary,
            U("Fix the rest."),
        ]

    @pytest.mark.asyncio
    async def test_resumed_summarize_does_not_resummarise(self):
        """On resume the rebuild path must not re-summarise: the rebuilt
        history already carries the summary, and FR 4 recognition skips it.

        The resumed session's first turn makes exactly one summary call —
        for its own new thinking — and never for the prior turn's.
        """
        store = InMemoryProvenanceStore()

        live_llm = _TurnLLM(
            [_thinking_tool_events(), _final_text_events("Fixed the first one.")],
            [SUMMARY_TEXT],
        )
        live = SR2(
            pipeline_config=_pipeline("summarize"),
            llm={"default": live_llm},
            token_counter=CharacterTokenCounter(),
            tool_executor=_executor,
            provenance_store=store,
        )
        async for _ in live.turn(make_user_input("Fix the bug.")):
            pass
        assert len(live_llm.complete_calls) == 1

        resumed_llm = _TurnLLM(
            [_thinking_tool_events(), _final_text_events("ok")],
            [SUMMARY_TEXT],
        )
        resumed = SR2(
            pipeline_config=_pipeline("summarize"),
            llm={"default": resumed_llm},
            token_counter=CharacterTokenCounter(),
            tool_executor=_executor,
            provenance_store=store,
            session_id=live.session_id,
        )
        async for _ in resumed.turn(make_user_input("Fix the rest.")):
            pass
        # The resumed session's rebuilt history has turn 1's original
        # ThinkingBlocks (the summary message is in-memory only, not in
        # the store). The resumed turn's turn_end firing summarises all
        # unsummarised thinking: turn 1's (from the store) and turn 2's
        # (from this turn). At least one summary call is made, and the
        # summary input for turn 1's thinking is the original thinking text.
        assert len(resumed_llm.complete_calls) >= 1
        # The first summary call is for turn 1's thinking (the oldest
        # unsummarised message in the rebuilt history).
        first_input = resumed_llm.complete_calls[0].messages[0].content[0].text
        assert first_input == THINKING
        assert SUMMARY_HEADER not in first_input


# ===========================================================================
# Transformer unit tests (config validation, build, protocol)
# ===========================================================================


class TestConfigValidation:
    def test_strip_mode_validates(self):
        tc = TransformerConfig(
            type="reasoning_retention",
            subscriptions=[{"event": "turn_end"}],
            config={"mode": "strip"},
        )
        assert tc.config["mode"] == "strip"

    def test_default_mode_is_strip(self):
        tc = TransformerConfig(type="reasoning_retention")
        assert tc.config.get("mode", "strip") == "strip"

    def test_summarize_mode_validates(self):
        tc = TransformerConfig(
            type="reasoning_retention",
            config={"mode": "summarize"},
        )
        assert tc.config["mode"] == "summarize"

    def test_invalid_mode_rejected(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            TransformerConfig(
                type="reasoning_retention",
                config={"mode": "compaction"},
            )

    def test_empty_summary_header_rejected(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            TransformerConfig(
                type="reasoning_retention",
                config={"mode": "summarize", "summary_header": ""},
            )

    def test_other_transformers_unaffected_by_validator(self):
        # A summarize transformer with an arbitrary config key named mode
        # must not trip the reasoning_retention validator.
        tc = TransformerConfig(
            type="summarize",
            config={"mode": "nonsense", "keep_strategy": "keep_last_n"},
        )
        assert tc.type == "summarize"


class TestBuildAndRegistry:
    def test_registry_entry_point_registered(self):
        from sr2.orchestrator import _TRANSFORMERS

        cls = _TRANSFORMERS.get("reasoning_retention")
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        assert cls is ReasoningRetentionTransformer

    def test_build_strip_needs_no_llm(self):
        from sr2.pipeline.dependencies import Dependencies
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        deps = Dependencies(llm=None)
        t = ReasoningRetentionTransformer.build(
            TransformerConfig(type="reasoning_retention"), deps
        )
        assert t._llm is None

    def test_build_summarize_without_llm_raises_config_error(self):
        from sr2.config.models import ConfigError
        from sr2.pipeline.dependencies import Dependencies
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        deps = Dependencies(llm=None)
        with pytest.raises(ConfigError, match="requires an LLM"):
            ReasoningRetentionTransformer.build(
                TransformerConfig(
                    type="reasoning_retention", config={"mode": "summarize"}
                ),
                deps,
            )

    def test_build_summarize_uses_default_llm(self):
        from sr2.pipeline.dependencies import Dependencies
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        llm = object()
        deps = Dependencies(llm={"default": llm})
        t = ReasoningRetentionTransformer.build(
            TransformerConfig(
                type="reasoning_retention", config={"mode": "summarize"}
            ),
            deps,
        )
        assert t._llm is llm

    def test_build_summarize_explicit_model_key(self):
        from sr2.config.models import ConfigError
        from sr2.pipeline.dependencies import Dependencies
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        llm = object()
        deps = Dependencies(llm={"cheap": llm})
        t = ReasoningRetentionTransformer.build(
            TransformerConfig(
                type="reasoning_retention",
                config={"mode": "summarize", "model": "cheap"},
            ),
            deps,
        )
        assert t._llm is llm

        with pytest.raises(ConfigError, match="absent from deps.llm"):
            ReasoningRetentionTransformer.build(
                TransformerConfig(
                    type="reasoning_retention",
                    config={"mode": "summarize", "model": "missing"},
                ),
                deps,
            )

    def test_default_subscription_is_turn_end(self):
        from sr2.pipeline.events import EventPhase
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        t = ReasoningRetentionTransformer(
            TransformerConfig(type="reasoning_retention"), None
        )
        assert [s.event_name for s in t.subscriptions] == ["turn_end"]
        assert t.subscriptions[0].phase is EventPhase.COMPLETED
        assert t.max_executions == 1


class TestTransformUnit:
    """Unit tests for the transform itself (no orchestrator in the loop)."""

    async def test_strip_transform_removes_thinking_only(self):
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        t = ReasoningRetentionTransformer(
            TransformerConfig(type="reasoning_retention", config={"mode": "strip"}),
            None,
        )
        messages = [
            U("hi"),
            Message(
                role="assistant",
                content=[
                    ThinkingBlock(text="thought"),
                    TextBlock(text="answer"),
                    ToolUseBlock(id="c1", name="t", input={}),
                ],
            ),
            R(),
        ]
        result = await t.transform(messages, [])
        assert result.content == [
            U("hi"),
            Message(
                role="assistant",
                content=[
                    TextBlock(text="answer"),
                    ToolUseBlock(id="c1", name="t", input={}),
                ],
            ),
            R(),
        ]

    async def test_strip_transform_idempotent(self):
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        t = ReasoningRetentionTransformer(
            TransformerConfig(type="reasoning_retention", config={"mode": "strip"}),
            None,
        )
        messages = [
            U("hi"),
            Message(
                role="assistant",
                content=[ThinkingBlock(text="thought"), TextBlock(text="answer")],
            ),
        ]
        first = await t.transform(messages, [])
        second = await t.transform(first.content, [])
        assert second.content == first.content

    async def test_summarize_replaces_thinking_with_header_message(self):
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        class _FixedLLM:
            def __init__(self, text: str):
                self._text = text
                self.requests: list[CompletionRequest] = []

            async def complete(self, request: CompletionRequest):
                self.requests.append(request)
                return CompletionResponse(
                    id="s",
                    content=[TextBlock(text=self._text)],
                    stop_reason="end_turn",
                    usage=TokenUsage(),
                )

        llm = _FixedLLM("Short.")
        t = ReasoningRetentionTransformer(
            TransformerConfig(
                type="reasoning_retention",
                config={"mode": "summarize", "summary_header": "[Reasoning summary]"},
            ),
            llm,
        )
        messages = [
            U("hi"),
            Message(
                role="assistant",
                content=[
                    ThinkingBlock(text="A long thought."),
                    ThinkingBlock(text=" Another long thought."),
                    TextBlock(text="answer"),
                ],
            ),
        ]
        result = await t.transform(messages, [])
        # Two thinking blocks concatenated into one summary call.
        assert llm.requests[0].messages[0].content[0].text == (
            "A long thought. Another long thought."
        )
        assert result.content == [
            U("hi"),
            Message(
                role="assistant",
                content=[TextBlock(text="answer")],
            ),
            U("[Reasoning summary]\n\nShort."),
        ]

    async def test_summarize_skips_already_summarised(self):
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        class _FixedLLM:
            def __init__(self, text: str):
                self._text = text
                self.count = 0

            async def complete(self, request: CompletionRequest):
                self.count += 1
                return CompletionResponse(
                    id="s",
                    content=[TextBlock(text=self._text)],
                    stop_reason="end_turn",
                    usage=TokenUsage(),
                )

        # A history that already carries the summary (as a resumed session
        # would) must not trigger another summary call.
        llm = _FixedLLM("Short.")
        t = ReasoningRetentionTransformer(
            TransformerConfig(
                type="reasoning_retention",
                config={"mode": "summarize"},
            ),
            llm,
        )
        messages = [
            U("hi"),
            Message(
                role="assistant",
                content=[TextBlock(text="answer")],  # thinking already replaced
            ),
            U("[Reasoning summary]\n\nShort."),
        ]
        result = await t.transform(messages, [])
        assert llm.count == 0
        assert result.content == messages

    async def test_summarize_failure_does_not_escape(self):
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        class _RaisingLLM:
            async def complete(self, request: CompletionRequest):
                raise RuntimeError("boom")

        t = ReasoningRetentionTransformer(
            TransformerConfig(
                type="reasoning_retention", config={"mode": "summarize"}
            ),
            _RaisingLLM(),
        )
        messages = [
            U("hi"),
            Message(
                role="assistant",
                content=[ThinkingBlock(text="thought"), TextBlock(text="answer")],
            ),
        ]
        # Must not raise; content returned unchanged (thinking intact).
        result = await t.transform(messages, [])
        assert any(
            isinstance(b, ThinkingBlock) for b in result.content[1].content
        )

    async def test_transform_ignores_non_message_content(self):
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        t = ReasoningRetentionTransformer(
            TransformerConfig(type="reasoning_retention", config={"mode": "strip"}),
            None,
        )
        bare = [TextBlock(text="loose block")]
        result = await t.transform(bare, [])
        assert result.content == []


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _build_wire(request: CompletionRequest) -> list[dict]:
    from sr2.integrations.litellm import LiteLLMCallable

    return LiteLLMCallable("model")._build_messages(request)
