from collections.abc import AsyncIterator
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from sr2 import ContentBlock, Message, TextBlock, TokenUsage, ToolDefinition
from sr2.models import ToolInputError, ToolResultBlock, ToolUseBlock


class CompletionRequest(BaseModel):
  system: list[TextBlock] | None = None
  messages: list[Message]
  tools: list[ToolDefinition] | None = None


class CompletionResponse(BaseModel):
  id: str
  content: list[ContentBlock]
  stop_reason: str | None = None  # "end_turn", "tool_use", "max_tokens"
  usage: TokenUsage
  # obsidian-la2z: the model id the backend actually served; the requested
  # pool name can resolve to a different one. None when the provider did
  # not report one — "unknown" stays distinguishable from "requested".
  served_model: str | None = None


class StreamEvent(BaseModel):
  type: Literal["text", "thinking", "usage", "end", "tool_use", "iteration_complete", "tool_use_emitted", "tool_result_received", "error", "retry", "final_answer", "repeat_guard"]
  text: str = ""
  usage: TokenUsage | None = None
  tool_use_id: str = ""
  tool_name: str = ""
  tool_input: dict[str, Any] = Field(default_factory=dict)
  tool_uses: list[ToolUseBlock] | None = None
  tool_results: list[ToolResultBlock] | None = None
  iteration: int | None = None
  errors: list[str] | None = None
  meta: dict[str, Any] | None = None
  """Generic per-event side-channel metadata (e.g. the ``end`` event's
  ``finish_reason`` / ``served_model``). Not for the malformed-tool-call
  signal — that is the typed ``tool_input_error`` field below."""
  tool_input_error: ToolInputError | None = None
  """obsidian-2sr3: on a ``tool_use`` event, set by the LLM integration when
  the call's arguments failed to parse (or were cut off mid-JSON by the output
  length limit); ``tool_input`` is then ``{}`` and the orchestrator answers the
  call with an explanatory tool result instead of executing it. None for
  well-formed calls — and never set as a mere notice: a call whose arguments
  parsed cleanly still executes even when the stream ended at a length
  boundary (see ``ToolInputError.arguments_complete``)."""


@runtime_checkable
class LLMCallable(Protocol):
  async def complete(self, request: CompletionRequest) -> CompletionResponse: ...
  async def stream(self, request: CompletionRequest) -> AsyncIterator[StreamEvent]: ...
