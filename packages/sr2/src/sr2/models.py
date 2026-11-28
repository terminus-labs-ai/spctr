from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field


class ContentBlockBase(BaseModel):
  token_count: int | None = None
  meta: dict[str, Any] = Field(default_factory=dict)
  """Generic metadata attached to every content block.

  Used by infrastructure layers (e.g. the planning layer's *frame* tag) for
  internal bookkeeping.  Never serialised into the LLM wire payload — wire
  serializers access block fields explicitly and never call ``model_dump()``.
  """


class TextBlock(ContentBlockBase):
  type: Literal["text"] = "text"
  text: str


class ToolInputError(BaseModel):
  """obsidian-2sr3: typed malformed-tool-call signal shared by producer and consumer.

  One construction site (``integrations.litellm._malformed_tool_use``); the
  orchestrator reads the fields instead of magic ``meta`` keys. Carried on
  ``StreamEvent.tool_input_error`` (stream path) and
  ``ToolUseBlock.tool_input_error`` (complete path). Never serialized into
  the LLM wire payload — wire serializers access block fields explicitly.
  """

  error: str | None = None
  """Parse error text, or the truncation note when arguments parsed but the
  stop was length-driven."""
  raw_arguments: str = ""
  """Raw argument text, bounded to RAW_ARG_LOG_LIMIT characters."""
  truncated: bool = False
  """True when the call was cut off by the output length limit
  (finish_reason "length") rather than being outright invalid JSON."""


class ToolUseBlock(ContentBlockBase):
  type: Literal["tool_use"] = "tool_use"
  id: str
  name: str
  input: dict[str, Any]
  tool_input_error: ToolInputError | None = None
  """obsidian-2sr3: set by the LLM integration when this call's arguments
  failed to parse (or arrived truncated); ``input`` is then ``{}`` and the
  orchestrator answers the call with an explanatory tool result instead of
  executing it. None for well-formed calls."""


class ToolResultBlock(ContentBlockBase):
  type: Literal["tool_result"] = "tool_result"
  tool_use_id: str
  content: str | list[TextBlock]
  is_error: bool = False
  compacted: bool = False


class ThinkingBlock(ContentBlockBase):
  type: Literal["thinking"] = "thinking"
  text: str


ContentBlock = Annotated[
  TextBlock | ToolUseBlock | ToolResultBlock | ThinkingBlock,
  Field(discriminator="type"),
]


class Zone(str, Enum):
  RAW = "raw"
  COMPACTED = "compacted"
  SUMMARIZED = "summarized"


class Message(BaseModel):
  role: Literal["user", "assistant"]
  content: list[ContentBlock]
  turn_index: int | None = None
  timestamp: str | None = None
  zone: Zone | None = None


class ToolDefinition(BaseModel):
  name: str
  description: str = ""
  input_schema: dict[str, Any]


class TokenUsage(BaseModel):
  input_tokens: int = 0
  output_tokens: int = 0
  cache_creation_input_tokens: int = 0
  cache_read_input_tokens: int = 0
