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


class ImageBlock(ContentBlockBase):
  type: Literal["image"] = "image"
  media_type: str
  """IANA media type of the image, e.g. ``image/png``."""
  data: str
  """Base64-encoded image bytes (spc-1149). Wire serializers emit these as
  OpenAI-style ``image_url`` parts with a ``data:`` URL; token counters
  estimate from the encoded length."""


class ToolInputError(BaseModel):
  """obsidian-2sr3: typed malformed-tool-call signal shared by producer and consumer.

  A non-``None`` value IS the malformed signal: the consumer refuses the call
  on presence. The producer builds the malformed case in one site
  (``integrations.litellm._malformed_tool_use``) and the consumer reads fields
  instead of magic ``meta`` keys. Carried on ``StreamEvent.tool_input_error``
  (stream path) and ``ToolUseBlock.tool_input_error`` (complete path). Never
  serialized into the LLM wire payload — wire serializers access block fields
  explicitly.
  """

  arguments_complete: bool = False
  """True when the call's arguments parsed cleanly and ``input`` is usable: the
  call is executable, and this member only records that the stream stopped at
  a length boundary around it. Presence never refuses an
  ``arguments_complete=True`` call; the malformed cases (unparseable args, or
  args cut off mid-JSON by the length limit) leave it False."""
  error: str | None = None
  """Parse error text, or the length-boundary note when arguments parsed but
  the stop was length-driven."""
  raw_arguments: str = ""
  """Raw argument text, bounded to RAW_ARG_LOG_LIMIT characters."""
  truncated: bool = False
  """True when the call was cut off by the output length limit
  (finish_reason "length") rather than being outright invalid JSON."""


def is_malformed(tool_input_error: "ToolInputError | None") -> bool:
  """The single read of the malformed signal (obsidian-2sr3).

  A non-``None`` value carries the signal, except the one notice-shaped case:
  ``arguments_complete=True`` marks a call whose arguments parsed cleanly and
  that merely arrived at a length boundary, and base behavior executes it. The
  malformed cases (unparseable arguments, or arguments cut off mid-JSON by the
  length limit) leave the flag False, so they stay refused.
  """
  return tool_input_error is not None and not tool_input_error.arguments_complete


class ToolUseBlock(ContentBlockBase):
  type: Literal["tool_use"] = "tool_use"
  id: str
  name: str
  input: dict[str, Any]
  tool_input_error: ToolInputError | None = None
  """obsidian-2sr3: set by the LLM integration when this call's arguments
  failed to parse, or were cut off mid-JSON by the output length limit;
  ``input`` is then ``{}`` and the orchestrator answers the call with an
  explanatory tool result instead of executing it. A length-boundary notice
  on a call whose arguments parsed cleanly is ``arguments_complete=True`` and
  the call executes; otherwise this field is None for well-formed calls."""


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
  TextBlock | ImageBlock | ToolUseBlock | ToolResultBlock | ThinkingBlock,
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
