"""Prompt-cache token counts reach TokenUsage from complete() and stream().

The usage objects are real ``litellm.Usage`` instances, because the point is
where LiteLLM puts the counts: Anthropic responses carry them as top-level
``cache_*_input_tokens`` *and* mirrored in ``prompt_tokens_details``;
OpenAI-style responses carry only ``prompt_tokens_details``.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from litellm import Usage
from sr2.integrations.litellm import LiteLLMCallable
from sr2.models import Message, TextBlock, TokenUsage
from sr2.protocols.llm import CompletionRequest

REQUEST = CompletionRequest(messages=[Message(role="user", content=[TextBlock(text="Hi")])])


def _litellm_usage(**fields) -> Usage:
  return Usage(prompt_tokens=100, completion_tokens=5, total_tokens=105, **fields)


async def _complete(usage) -> TokenUsage:
  message = SimpleNamespace(content="Hi", tool_calls=None)
  resp = SimpleNamespace(
    id="resp-1",
    model="m",
    choices=[SimpleNamespace(message=message, finish_reason="stop")],
    usage=usage,
  )
  with patch("litellm.acompletion", new=AsyncMock(return_value=resp)):
    return (await LiteLLMCallable("model").complete(REQUEST)).usage


async def _stream(usage) -> TokenUsage:
  async def chunks():
    yield SimpleNamespace(model="m", choices=[], usage=usage)

  with patch("litellm.acompletion", new=AsyncMock(return_value=chunks())):
    events = [e async for e in LiteLLMCallable("model").stream(REQUEST)]
  [event] = [e for e in events if e.type == "usage"]
  return event.usage


@pytest.mark.parametrize("call", [_complete, _stream])
@pytest.mark.parametrize(
  ("fields", "creation", "read"),
  [
    pytest.param(
      {"cache_creation_input_tokens": 7, "cache_read_input_tokens": 80}, 7, 80,
      id="anthropic-not-double-counted",
    ),
    pytest.param({"prompt_tokens_details": {"cached_tokens": 80}}, 0, 80, id="openai-read"),
    pytest.param(
      {"prompt_tokens_details": {"cached_tokens": 80, "cache_write_tokens": 7}}, 7, 80,
      id="openai-read-and-write",
    ),
    pytest.param(
      {
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": None,
        "prompt_tokens_details": {"cached_tokens": None},
      },
      0, 0,
      id="zero-and-none",
    ),
    pytest.param(
      {"cache_creation_input_tokens": "7", "cache_read_input_tokens": "80"}, 0, 0,
      id="not-an-integer",
    ),
    pytest.param({}, 0, 0, id="no-cache"),
  ],
)
async def test_cache_tokens(call, fields, creation, read):
  assert await call(_litellm_usage(**fields)) == TokenUsage(
    input_tokens=100,
    output_tokens=5,
    cache_creation_input_tokens=creation,
    cache_read_input_tokens=read,
  )
