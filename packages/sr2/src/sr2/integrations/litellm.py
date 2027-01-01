from __future__ import annotations

import json
import logging
import math
from collections.abc import AsyncIterator
from typing import Any

import litellm

from sr2.integrations.context_guard import (
  ContextWindowExhaustedError,
  estimate_request_tokens,
  is_context_overflow_error,
  requested_output_tokens,
  shed_oldest_messages,
)
from sr2.models import (
  ImageBlock,
  TextBlock,
  ThinkingBlock,
  TokenUsage,
  ToolInputError,
  ToolUseBlock,
  ToolResultBlock,
)
from sr2.protocols.llm import CompletionRequest, CompletionResponse, StreamEvent

logger = logging.getLogger(__name__)

# obsidian-1fmv: cap on raw argument text kept in WARNING logs.
RAW_ARG_LOG_LIMIT = 2000

# obsidian-pt2k.1: bound on shed-and-retry attempts after a provider rejects
# the request as too long. Each attempt drops one whole turn, so this only
# bounds pathological estimators; the shed loop ends early when nothing is
# droppable.
MAX_CONTEXT_OVERFLOW_RETRIES = 5


def _finish_reason_text(value: object) -> str:
  """Normalise a finish_reason to a log-safe string."""
  if value is None:
    return "unknown"
  if isinstance(value, str):
    return value
  return "unknown"


def _safe_parse_tool_arguments(arguments: str) -> tuple[dict | None, str | None]:
  """json.loads for tool-call arguments that survives invalid JSON.

  Returns (parsed, None) on success, (None, error_message) on failure.
  """
  try:
    return json.loads(arguments), None
  except (json.JSONDecodeError, TypeError) as exc:
    return None, str(exc)


def _malformed_tool_use(
  *,
  call_id: str,
  name: str,
  parse_error: str | None,
  arguments: str,
  truncated: bool,
  finish_reason: str,
) -> ToolUseBlock:
  """obsidian-2sr3: the single construction site of the malformed-tool-call signal.

  Builds the ToolUseBlock whose arguments failed to parse (``input={}``) with
  the typed ``tool_input_error`` contract the orchestrator reads, and emits
  the one WARNING both stream() and complete() log (raw arguments bounded to
  RAW_ARG_LOG_LIMIT). Callers put the returned block's ``tool_input_error``
  on their event or block; nobody re-formats it.
  """
  logger.warning(
    "invalid tool-call arguments: tool=%s finish_reason=%s error=%s raw=%r",
    name,
    finish_reason,
    parse_error,
    arguments[:RAW_ARG_LOG_LIMIT],
  )
  return ToolUseBlock(
    id=call_id,
    name=name,
    input={},
    tool_input_error=ToolInputError(
      error=parse_error,
      raw_arguments=arguments[:RAW_ARG_LOG_LIMIT],
      truncated=truncated,
    ),
  )


def _first_token_count(*values: object) -> int:
  """First positive integer among *values*, else 0."""
  return next((v for v in values if isinstance(v, int) and v > 0), 0)


def _token_usage(usage: Any) -> TokenUsage:
  """Map a litellm usage object to TokenUsage, for complete() and stream().

  LiteLLM reports cache counts as top-level Anthropic fields, in
  prompt_tokens_details (OpenAI), or mirrored in both, so one source is picked
  per count and they are never summed. prompt_tokens already includes them.
  """
  details = getattr(usage, "prompt_tokens_details", None)
  return TokenUsage(
    input_tokens=usage.prompt_tokens,
    output_tokens=usage.completion_tokens,
    cache_creation_input_tokens=_first_token_count(
      getattr(usage, "cache_creation_input_tokens", None),
      getattr(details, "cache_write_tokens", None),
    ),
    cache_read_input_tokens=_first_token_count(
      getattr(usage, "cache_read_input_tokens", None),
      getattr(details, "cached_tokens", None),
    ),
  )


class LiteLLMCallable:
  def __init__(self, model: str, base_url: str | None = None,
               context_limit: int | None = None,
               context_safety_ratio: float = 1.0, **kwargs) -> None:
    # When hitting an OpenAI-compatible endpoint with a bare model name,
    # litellm needs a provider prefix to route the call correctly.
    if base_url is not None and "/" not in model:
      model = f"openai/{model}"
    self._model = model
    self._kwargs: dict = kwargs
    if base_url is not None:
      self._kwargs["base_url"] = base_url
    # obsidian-pt2k.1: total token ceiling (input estimate + requested
    # output) the serving endpoint accepts, in the hub's own estimate units.
    # None disables the guard and every request goes out as compiled.
    # context_safety_ratio (0 < r <= 1) leaves a margin below that ceiling;
    # it is consumed here and never forwarded to litellm.
    self._context_limit = (
      None if context_limit is None else math.floor(context_limit * context_safety_ratio)
    )

  @property
  def model(self) -> str:
    return self._model

  def _build_messages(self, request: CompletionRequest) -> list[dict]:
    result: list[dict] = []
    if request.system is not None:
      result.append({"role": "system", "content": "".join(b.text for b in request.system)})
    for msg in request.messages:
      # ToolResultBlock → emit one "tool" role message per block
      if any(isinstance(b, ToolResultBlock) for b in msg.content):
        for block in msg.content:
          if isinstance(block, ToolResultBlock):
            if isinstance(block.content, str):
              content = block.content
            else:
              content = "".join(b.text for b in block.content)
            result.append({
              "role": "tool",
              "tool_call_id": block.tool_use_id,
              "content": content,
            })
      # ToolUseBlock → emit one assistant message with tool_calls
      elif any(isinstance(b, ToolUseBlock) for b in msg.content):
        text_parts = [b.text for b in msg.content if isinstance(b, TextBlock)]
        text_content = "".join(text_parts) if text_parts else None
        # sr2-113: replayed reasoning is sent as reasoning_content, never as
        # visible content. Multiple ThinkingBlocks are joined in order.
        thinking_parts = [b.text for b in msg.content if isinstance(b, ThinkingBlock)]
        tool_calls = [
          {
            "id": block.id,
            "type": "function",
            "function": {
              "name": block.name,
              "arguments": json.dumps(block.input),
            },
          }
          for block in msg.content
          if isinstance(block, ToolUseBlock)
        ]
        out: dict[str, Any] = {
          "role": "assistant",
          "content": text_content,
          "tool_calls": tool_calls,
        }
        if thinking_parts:
          out["reasoning_content"] = "".join(thinking_parts)
        result.append(out)
      # Default: plain text message
      else:
        # sr2-113: ThinkingBlock has a .text attribute but is not visible
        # content — send it as reasoning_content, never in content.
        thinking_parts = [b.text for b in msg.content if isinstance(b, ThinkingBlock)]
        # spc-1149: a user message carrying ImageBlocks goes out as OpenAI
        # content parts (text + image_url with a data: URL), preserving
        # block order. Text-only messages keep the plain string form.
        image_blocks = [b for b in msg.content if isinstance(b, ImageBlock)]
        if msg.role == "user" and image_blocks:
          parts: list[dict[str, Any]] = []
          for block in msg.content:
            if isinstance(block, TextBlock):
              parts.append({"type": "text", "text": block.text})
            elif isinstance(block, ImageBlock):
              parts.append(
                {
                  "type": "image_url",
                  "image_url": {
                    "url": f"data:{block.media_type};base64,{block.data}"
                  },
                }
              )
          out = {"role": msg.role, "content": parts}
        else:
          out = {
            "role": msg.role,
            "content": "".join(
              b.text
              for b in msg.content
              if hasattr(b, "text") and not isinstance(b, ThinkingBlock)
            ),
          }
        if msg.role == "assistant" and thinking_parts:
          out["reasoning_content"] = "".join(thinking_parts)
        result.append(out)
    return result

  def _build_extra(self, request: CompletionRequest) -> dict:
    extra: dict = {}
    if request.tools is not None:
      extra["tools"] = [
        {
          "type": "function",
          "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema,
          },
        }
        for tool in request.tools
      ]
    return extra

  def _fit_messages(self, messages: list[dict], extra: dict) -> list[dict]:
    """obsidian-pt2k.1: shed oldest turns until the request fits the limit.

    Proactive half of the context guard: the estimate mirrors the hub's
    admission formula (including the reserved output tokens), so a request
    that leaves here is admitted by at least the largest node. When even
    shedding every droppable turn is not enough, the smallest possible
    request goes out and the provider's answer stands.
    """
    if self._context_limit is None:
      return messages
    output = requested_output_tokens(self._kwargs)
    dropped = 0
    while estimate_request_tokens(messages, extra.get("tools")) + output > self._context_limit:
      shed = shed_oldest_messages(messages)
      if shed is None:
        logger.warning(
          "context guard: request still over limit after shedding all droppable"
          " turns (limit=%s, output=%s)", self._context_limit, output,
        )
        break
      messages = shed
      dropped += 1
    if dropped:
      logger.warning(
        "context guard: dropped %d oldest message(s) to fit context_limit=%s",
        dropped, self._context_limit,
      )
    return messages

  async def _acompletion(self, messages: list[dict], extra: dict, *, stream: bool):
    """acall litellm with the reactive half of the context guard.

    A context-length rejection (estimates under-count vs. the node) sheds one
    more turn and retries, bounded by MAX_CONTEXT_OVERFLOW_RETRIES. Any other
    error propagates immediately; an overflow with nothing left to shed, or
    with retries exhausted, raises ContextWindowExhaustedError.
    """
    attempt = 0
    while True:
      try:
        if stream:
          # obsidian-la2z: ask the backend for a trailing usage-only chunk
          # (OpenAI-compatible chat). Without it no usage ever arrives on a
          # streamed call. Caller-supplied stream_options keys win; only
          # include_usage defaults to True. LiteLLM drops unsupported params
          # for other providers, so sending it is safe everywhere.
          kwargs = dict(self._kwargs)
          kwargs["stream_options"] = {
            "include_usage": True,
            **(kwargs.get("stream_options") or {}),
          }
          return await litellm.acompletion(
            model=self._model, messages=messages, stream=True, **kwargs, **extra,
          )
        return await litellm.acompletion(
          model=self._model, messages=messages, **self._kwargs, **extra,
        )
      except Exception as exc:
        if not is_context_overflow_error(exc):
          raise
        shed = None if attempt >= MAX_CONTEXT_OVERFLOW_RETRIES else shed_oldest_messages(messages)
        if shed is None:
          raise ContextWindowExhaustedError(
            estimate_request_tokens(messages, extra.get("tools"))
            + requested_output_tokens(self._kwargs),
            self._context_limit,
            str(exc),
          ) from exc
        messages = shed
        attempt += 1
        logger.warning(
          "context guard: endpoint rejected request as too long — dropped"
          " oldest turn (retry %d/%d)", attempt, MAX_CONTEXT_OVERFLOW_RETRIES,
        )

  async def complete(self, request: CompletionRequest) -> CompletionResponse:
    extra = self._build_extra(request)
    messages = self._fit_messages(self._build_messages(request), extra)

    resp = await self._acompletion(messages, extra, stream=False)

    choice = resp.choices[0]
    tool_calls = choice.message.tool_calls
    # obsidian-la2z: the pool name in the request can resolve to a different
    # model id on the backend; resp.model carries what was actually served.
    raw_served_model = getattr(resp, "model", None)
    served_model = (
      raw_served_model if isinstance(raw_served_model, str) and raw_served_model else None
    )

    if tool_calls:
      content: list = []
      if choice.message.content:
        content.append(TextBlock(text=choice.message.content))
      finish_reason = _finish_reason_text(choice.finish_reason)
      for tc in tool_calls:
        name = tc.function.name
        arguments = tc.function.arguments
        parsed, parse_error = _safe_parse_tool_arguments(arguments)
        if parsed is not None:
          content.append(ToolUseBlock(id=tc.id, name=name, input=parsed))
          continue
        # obsidian-2sr3: the malformed-tool-call signal is built (and its
        # warning logged) exactly once, in _malformed_tool_use, shared with
        # stream(). The block carries it as a typed field, not a meta dict.
        content.append(
          _malformed_tool_use(
            call_id=tc.id,
            name=name,
            parse_error=parse_error,
            arguments=arguments,
            truncated=choice.finish_reason == "length",
            finish_reason=finish_reason,
          )
        )
      stop_reason = "tool_use"
    else:
      content = [TextBlock(text=choice.message.content or "")]
      stop_reason = choice.finish_reason

    return CompletionResponse(
      id=resp.id,
      content=content,
      stop_reason=stop_reason,
      usage=_token_usage(resp.usage),
      served_model=served_model,
    )

  async def stream(self, request: CompletionRequest) -> AsyncIterator[StreamEvent]:
    extra = self._build_extra(request)
    messages = self._fit_messages(self._build_messages(request), extra)

    response = await self._acompletion(messages, extra, stream=True)

    # index → {"id": str, "name": str, "arguments": str}
    tool_call_acc: dict[int, dict] = {}
    finish_reason: str | None = None
    # obsidian-la2z: the pool name in the request can resolve to a different
    # model id on the backend; chunk.model carries what was actually served.
    served_model: str | None = None

    async for chunk in response:
      if served_model is None:
        chunk_model = getattr(chunk, "model", None)
        if isinstance(chunk_model, str) and chunk_model:
          served_model = chunk_model
      if chunk.choices:
        choice = chunk.choices[0]
        delta = choice.delta

        # obsidian-1fmv: record finish_reason so malformed/truncated tool
        # calls can be reported accurately.
        if choice.finish_reason is not None:
          finish_reason = choice.finish_reason

        # Text content
        if delta.content:
          yield StreamEvent(type="text", text=delta.content)

        # Thinking / reasoning content (OpenAI reasoning_content, Anthropic thinking_blocks)
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning is not None:
          yield StreamEvent(type="thinking", text=reasoning)

        thinking_blocks = getattr(delta, "thinking_blocks", None)
        if thinking_blocks is not None:
          for tb in thinking_blocks:
            if isinstance(tb, dict) and tb.get("type") == "thinking" and tb.get("thinking"):
              yield StreamEvent(type="thinking", text=tb["thinking"])

        # Tool call deltas
        if delta.tool_calls is not None:
          for tc_delta in delta.tool_calls:
            idx = tc_delta.index
            if idx not in tool_call_acc:
              tool_call_acc[idx] = {"id": tc_delta.id, "name": tc_delta.function.name, "arguments": ""}
            tool_call_acc[idx]["arguments"] += tc_delta.function.arguments

      # Usage
      if getattr(chunk, "usage", None) is not None:
        yield StreamEvent(type="usage", usage=_token_usage(chunk.usage))

    # obsidian-1fmv: finish_reason "length" with pending tool calls means the
    # model was cut off — a truncation, not an invalid-arguments case.
    length_finish = finish_reason == "length" and bool(tool_call_acc)
    if length_finish:
      logger.warning(
        "stream ended with finish_reason=length while %d tool call(s) were pending — "
        "reporting as truncation",
        len(tool_call_acc),
      )

    # Parse accumulated tool calls without raising on invalid JSON — the
    # orchestrator converts unparseable calls into tool results that tell the
    # model to retry.
    for idx in sorted(tool_call_acc):
      acc = tool_call_acc[idx]
      parsed, parse_error = _safe_parse_tool_arguments(acc["arguments"])
      if parsed is not None:
        # Arguments are complete, but the stop was length-driven — keep the
        # length-boundary tag (obsidian-2sr3) so callers can see the call
        # arrived at a length boundary. ``arguments_complete=True`` is what
        # marks it as a notice rather than the malformed signal: base executed
        # such a call (its meta carried only "truncated"), so the orchestrator
        # must still run it.
        length_tag = (
          ToolInputError(
            arguments_complete=True,
            error="arguments complete but the stream hit the output length limit",
            truncated=True,
          )
          if length_finish
          else None
        )
        yield StreamEvent(
          type="tool_use",
          tool_use_id=acc["id"],
          tool_name=acc["name"],
          tool_input=parsed,
          tool_input_error=length_tag,
        )
        continue

      # obsidian-2sr3: one construction site for the malformed signal, its
      # warning and its typed contract, shared with complete().
      malformed = _malformed_tool_use(
        call_id=acc["id"],
        name=acc["name"],
        parse_error=parse_error,
        arguments=acc["arguments"],
        truncated=length_finish,
        finish_reason=_finish_reason_text(finish_reason),
      )
      yield StreamEvent(
        type="tool_use",
        tool_use_id=malformed.id,
        tool_name=malformed.name,
        tool_input={},
        tool_input_error=malformed.tool_input_error,
      )

    yield StreamEvent(
      type="end",
      meta={"finish_reason": finish_reason, "served_model": served_model},
    )
