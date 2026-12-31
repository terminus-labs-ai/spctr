"""spctr-184 / spctr-185: what the model receives from compaction.

Live failure (tempest, 2026-12-31): one summary call timed out. The transformer
then skipped every further firing, as it should until the content grew by
``retry_growth_tokens``, but each skipped firing used up one of the 64
``max_executions``, and the layer re-announced the same unchanged content 49
times per tool iteration. The cap was gone in 90 seconds, so compaction stayed
off for the rest of a three-hour turn and the provider guard dropped messages.

The summaries that did succeed were the agent's next message: the request ended
with the raw transcript, so the model continued it.

Spec: topics/agents/spctr/specs/context-window-guard.md (FR 11, FR 12, AC 13).
"""

from __future__ import annotations

import yaml

from sr2.config.models import PipelineConfig
from sr2.models import Message, TextBlock, TokenUsage, ToolResultBlock, ToolUseBlock
from sr2.orchestrator import SR2
from sr2.pipeline.compilation import AppendStrategy
from sr2.pipeline.event_bus import EventBus
from sr2.pipeline.layer import Layer
from sr2.pipeline.models import CompilationTarget, ResolvedContent
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.protocols.llm import CompletionRequest, CompletionResponse, StreamEvent

from conftest import SequentialMockLLM, make_user_input, tool_use_event

PROMPT = "Build the thing."
RESULT_CHARS = 3200  # 800 tokens at CharacterTokenCounter's chars // 4
SUMMARY_PROMPT = "Summarise the earlier tool work."

# The threshold is 2400 tokens, crossed by the third 800-token tool result. The
# budget is far above it, so the layer never force-truncates in these runs.
PIPELINE_YAML = f"""
layers:
  - name: session
    target: messages
    token_budget: 40000
    token_threshold_pct: 0.06
    resolvers:
      - {{name: session, type: session}}
      - type: input
        subscriptions: [{{event: user_input, phase: completed}}]
    transformers:
      - name: compact
        type: summarize
        subscriptions: [{{event: token_threshold}}]
        max_executions: 3
        config:
          keep_strategy: keep_within_tokens
          keep_tokens: 1000
          retry_growth_tokens: 3000
          summarization_prompt: "{SUMMARY_PROMPT}"
          summary_header: "[Summary of {{count}} earlier messages]"
"""


class _FlakySummaryLLM(SequentialMockLLM):
    """Scripted stream replies; the first ``failures`` summary calls raise."""

    def __init__(self, call_sequences, failures: int) -> None:
        super().__init__(call_sequences)
        self.failures = failures
        self.summary_calls: list[CompletionRequest] = []

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.summary_calls.append(request)
        if len(self.summary_calls) <= self.failures:
            raise RuntimeError("duration limit exceeded")
        return CompletionResponse(
            id="summary",
            content=[TextBlock(text="THE SUMMARY")],
            stop_reason="end_turn",
            usage=TokenUsage(input_tokens=1, output_tokens=1),
        )


async def _run_tool_loop(n_tools: int, failures: int) -> _FlakySummaryLLM:
    script = [
        [
            tool_use_event(tool_use_id=f"tc{i}", tool_name="read_file", tool_input={"path": "a"}),
            StreamEvent(type="end"),
        ]
        for i in range(1, n_tools + 1)
    ] + [[StreamEvent(type="text", text="Done."), StreamEvent(type="end")]]
    llm = _FlakySummaryLLM(script, failures)

    async def execute(block: ToolUseBlock) -> ToolResultBlock:
        return ToolResultBlock(tool_use_id=block.id, content="r" * RESULT_CHARS)

    sr2 = SR2(
        pipeline_config=PipelineConfig.model_validate(yaml.safe_load(PIPELINE_YAML)),
        llm={"default": llm},
        token_counter=CharacterTokenCounter(),
        tool_executor=execute,
    )
    async for _ in sr2.turn(make_user_input(PROMPT)):
        pass
    return llm


async def test_compaction_recovers_in_the_same_turn_after_a_failed_summary():
    """Three over-threshold iterations are skipped while waiting for growth; the
    cap of 3 counts summary calls, so the retry still runs."""
    llm = await _run_tool_loop(n_tools=8, failures=1)

    assert len(llm.summary_calls) == 2
    last_request = llm.stream_calls[-1]
    text = "\n".join(
        b.text for m in last_request.messages for b in m.content if isinstance(b, TextBlock)
    )
    assert "THE SUMMARY" in text


async def test_failed_summary_calls_still_count_against_the_cap():
    """max_executions keeps bounding real calls: 3 failures, then no fourth."""
    llm = await _run_tool_loop(n_tools=25, failures=99)

    assert len(llm.summary_calls) == 3


async def test_unchanged_content_announces_the_threshold_once():
    bus = EventBus()
    seen = []

    async def record(event) -> None:
        seen.append(event.name)

    bus.subscribe("token_threshold", record)
    layer = Layer(
        name="conversation",
        target=CompilationTarget.MESSAGES,
        position=AppendStrategy(),
        token_budget=1000,
        token_threshold_pct=0.5,
        resolvers=[],
        transformers=[],
        token_counter=CharacterTokenCounter(),
        event_bus=bus,
    )

    def add(chars: int) -> None:
        message = Message(role="user", content=[TextBlock(text="x" * chars)])
        layer.add_content(
            ResolvedContent(resolver_name="stub", source_layer=layer.name, content=[message])
        )

    add(2400)
    layer.check_budget()
    layer.check_budget()
    await bus.drain()
    assert seen == ["token_threshold"]

    add(400)
    layer.check_budget()
    await bus.drain()
    assert seen == ["token_threshold", "token_threshold"]


async def test_summary_request_ends_with_the_instruction_not_the_transcript():
    llm = await _run_tool_loop(n_tools=4, failures=0)

    (message,) = llm.summary_calls[0].messages
    text = message.content[0].text
    assert text.rstrip().endswith(SUMMARY_PROMPT)
    assert text.index("r" * RESULT_CHARS) < text.rindex(SUMMARY_PROMPT)
