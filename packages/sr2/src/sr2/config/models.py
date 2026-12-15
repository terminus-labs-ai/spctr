from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator
from pydantic.functional_validators import PlainValidator


class ConfigError(Exception):
    """Raised when a pipeline configuration is invalid."""


class _ValidatableConfigError(ConfigError, ValueError):
    """ConfigError that pydantic wraps in a ValidationError.

    Model validators must raise ``ValueError`` for pydantic to convert the
    failure into a ``ValidationError``; this keeps the repo's ``ConfigError``
    identity while satisfying that contract.
    """


class ToolLoopLimitError(Exception):
    """Raised when the tool iteration limit is exceeded within a single turn."""

# A dict field that Pydantic does not copy — preserves the original object's
# identity so that callers who mutate the dict after construction see the
# change at resolve/transform time (hot-reload, AC15).
_LiveDict = Annotated[dict, PlainValidator(lambda v: v)]

# ---------------------------------------------------------------------------
# Degradation config (FR1 — sr2-81)
# ---------------------------------------------------------------------------


class DegradationLevelConfig(BaseModel):
    """One step on the degradation ladder: a name and the categories it keeps."""

    name: str
    keep_categories: list[str]


class DegradationTriggerConfig(BaseModel):
    """A trigger that can fire degradation step-downs.

    v1 trigger set: ``overflow`` (budget pressure, pre-LLM) and
    ``context_limit`` (LLM rejected the request as too long).
    """

    type: Literal["overflow", "context_limit"]
    threshold: int | float | None = None


class DegradationConfig(BaseModel):
    """Full degradation configuration for a pipeline.

    When absent (``None`` on ``PipelineConfig.degradation``), degradation is
    fully disabled and the pipeline runs identically to the pre-change baseline.
    """

    levels: list[DegradationLevelConfig]
    triggers: list[DegradationTriggerConfig] = []

    @model_validator(mode="after")
    def _validate_levels_not_empty(self) -> "DegradationConfig":
        if not self.levels:
            raise ConfigError("degradation requires at least one level")
        return self

    @model_validator(mode="after")
    def _validate_unique_level_names(self) -> "DegradationConfig":
        seen: set[str] = set()
        for level in self.levels:
            if level.name in seen:
                raise ConfigError(
                    f"duplicate degradation level name: {level.name!r}"
                )
            seen.add(level.name)
        return self


class EventSubscriptionConfig(BaseModel):
  event: str
  phase: str | None = None


class TransformerConfig(BaseModel):
  type: str
  name: str | None = None
  subscriptions: list[EventSubscriptionConfig] = []
  config: _LiveDict = {}
  max_executions: int = 1

  @model_validator(mode="after")
  def _validate_episode_boundary(self) -> "TransformerConfig":
    if self.type != "episode_boundary":
      return self
    for key, default in (("judge_max_tokens", 4000), ("min_episode_turns", 2)):
      value = self.config.get(key, default)
      if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise _ValidatableConfigError(f"{key} must be a positive integer; got {value!r}")
    judge_model = self.config.get("judge_model", "default")
    if not isinstance(judge_model, str) or not judge_model:
      raise _ValidatableConfigError("judge_model must be a non-empty model key")
    return self


class ResolverConfig(BaseModel):
  type: str
  name: str | None = None
  config: _LiveDict = {}
  subscriptions: list[EventSubscriptionConfig] = []
  max_executions: int = 1


class ToolProviderConfig(BaseModel):
  type: str
  name: str | None = None
  config: _LiveDict = {}
  subscriptions: list[EventSubscriptionConfig] = []
  max_executions: int = 1


class LayerConfig(BaseModel):
  name: str
  token_budget: int | None = None
  token_threshold_pct: float | None = None
  resolvers: list[ResolverConfig]
  transformers: list[TransformerConfig] | None = None
  tool_providers: list[ToolProviderConfig] | None = None
  target: str
  position: str = "append"
  degradation_category: str | None = None
  priority: int = 0
  condition: str | None = None
  """Run-context key required for this layer to participate.

  When set, the layer is active only when the current run context contains a
  non-empty string for this key. A ``None`` condition leaves the layer active.
  """


# ---------------------------------------------------------------------------
# Forced final answer config (sr2-121 — role-run stop rules, spec spc-959)
# ---------------------------------------------------------------------------

# Default message texts. Every text the forced final answer uses is a YAML
# field with one of these defaults (spec FR 22); none is hardcoded at the
# call site. ``instruction``, ``fallback`` and the reason text interpolate
# with str.format placeholders.

DEFAULT_FINAL_ANSWER_INSTRUCTION = (
  "The harness is ending this run: {reason}. Tools are no longer available. "
  "Write your final answer now in your contract's format: your result if you "
  "have one, otherwise an escalation that says what blocked you and what you tried."
)

DEFAULT_FINAL_ANSWER_FALLBACK = (
  "Run stopped by the harness: {reason}. The model produced no final answer."
)

DEFAULT_FINAL_ANSWER_NOT_RUN = "Not run: the run is ending."


# ---------------------------------------------------------------------------
# Repeat guard config (sr2-122 — role-run stop rules, spec spc-959)
# ---------------------------------------------------------------------------

# Default message texts (spec spc-959 § Interfaces). ``note`` interpolates
# ``{first_call}`` and ``{repeat}``; ``warning`` interpolates ``{repeat}``.

DEFAULT_REPEAT_NOTE = (
  "Result not shown: this call is identical to call {first_call} and "
  "returned the same result. Do not repeat it. Change your approach, or if "
  "you cannot make progress, stop and escalate in your contract's format."
)

DEFAULT_REPEAT_WARNING = (
  " This is repeat {repeat}; the next identical call ends the run with an "
  "escalation."
)


class FinalAnswerConfig(BaseModel):
  """Forced final answer at the tool-iteration limit (spec spc-959 FR 1-6).

  Off by default: a pipeline with no ``final_answer`` block ends its tool
  loop with ``ToolLoopLimitError`` exactly as before. When enabled, an
  iteration that brings tool calls at ``max_tool_iterations`` runs none of
  them and makes one final tool-less LLM call instead of raising.
  """

  enabled: bool = False
  instruction: str = DEFAULT_FINAL_ANSWER_INSTRUCTION
  """Appended as a user message before the forced call. ``{reason}`` filled."""

  fallback: str = DEFAULT_FINAL_ANSWER_FALLBACK
  """Final text when the forced reply is empty, whitespace-only or has a
  tool call. ``{reason}`` filled. There is no retry."""

  not_run: str = DEFAULT_FINAL_ANSWER_NOT_RUN
  """Result given to every tool call of the unexecuted iteration."""


class RepeatGuardConfig(BaseModel):
  """Consecutive repeat guard in the tool loop (spec spc-959 FR 7-18).

  Off by default: a pipeline with no ``repeat_guard`` block never has its
  tool results altered. When enabled, every executed call still runs; an
  identical call (same tool, same sorted-key JSON arguments) with the same
  result gets ``note`` instead of its real result, ``warning`` is appended
  on repeat ``notes_before_stop``, and the next same-result repeat — or
  ``max_identical_calls`` consecutive identical calls whatever the results —
  ends the run through the forced final answer with reason ``repeat``.
  """

  enabled: bool = False
  notes_before_stop: int = Field(2, ge=1)
  """Same-result repeats that get the note before the run stops."""

  max_identical_calls: int = Field(10, ge=2)
  """Consecutive identical calls that stop the run whatever the results."""

  note: str = DEFAULT_REPEAT_NOTE
  """Replaces the result of a same-result repeat. ``{first_call}``, ``{repeat}``."""

  warning: str = DEFAULT_REPEAT_WARNING
  """Appended to the note on repeat ``notes_before_stop``. ``{repeat}``."""


# ---------------------------------------------------------------------------
# Tripwire config (spc-1062 — agent-workflow-v3 Amendment 7, D38)
# ---------------------------------------------------------------------------

# ``note`` and ``escalation`` interpolate ``{first_call}``, ``{call}`` and
# ``{failures}`` (one ``- <test id or failure line>`` per line).

DEFAULT_TRIPWIRE_NOTE = (
  "Harness tripwire: your test runs have shown the same failure since call "
  "{first_call} without progress:\n{failures}\nDo not retry the same "
  "approach. If the cause is outside your code (tests, fixtures, contract or "
  "environment), stop now and escalate in your contract's format. If this "
  "failure recurs, the harness ends the run with an escalation."
)

DEFAULT_TRIPWIRE_ESCALATION = (
  "ESCALATION: tripwire\n{failures}\nThe harness ended the run: the same "
  "test failure repeated without progress from call {first_call} to call "
  "{call}."
)


class TripwireConfig(BaseModel):
  """Same-failure tripwire in the tool loop (spec agent-workflow-v3 D38).

  Off by default: a pipeline with no ``tripwire`` block never has its tool
  results altered. When enabled, calls to ``tools`` whose ``command_argument``
  matches ``command_pattern`` are test runs. A detection is a failing test run
  showing the same failure (same assertion lines, else same failing test ids)
  as a run at least ``min_span_calls`` calls earlier, with no progress between
  them; progress is a run of the same selection with fewer failures than its
  best so far. Each of the first ``notes_before_stop`` detections appends
  ``note`` to the triggering result; the next one ends the turn with
  ``escalation`` as its final text.
  """

  enabled: bool = False
  tools: list[str] = ["terminal"]
  """Tool names whose calls can be test runs."""

  command_argument: str = "command"
  """Tool argument holding the command line."""

  command_pattern: str = r"pytest|run_tests"
  """Regex a command must match to be a test run."""

  min_span_calls: int = Field(30, ge=1)
  """Calls the same failure must persist across before it is a detection."""

  notes_before_stop: int = Field(1, ge=0)
  """Detections answered with ``note`` before the next one stops the turn."""

  note: str = DEFAULT_TRIPWIRE_NOTE
  """Appended to the triggering test run's result."""

  escalation: str = DEFAULT_TRIPWIRE_ESCALATION
  """The stopped turn's final assistant text."""


# ---------------------------------------------------------------------------
# Conversation history config (spctr-47 — SR2 owns history)
# ---------------------------------------------------------------------------


class HistoryConfig(BaseModel):
  """Shared-conversation history behaviour for one pipeline.

  ``restore`` controls whether SR2 loads the conversation from the
  provenance store (it replaces spctr's ``ResumeConfig.enabled``); the
  markers and the other-agent rendering templates are the texts SR2 uses
  when it rebuilds or closes a conversation, all YAML parameters.
  """

  restore: bool = True
  """Load and follow the shared conversation from the provenance store."""

  cancelled_marker: str = "[This turn was cancelled before it finished.]"
  """Assistant text appended when a turn is cancelled mid-flight."""

  interrupted_marker: str = "[This turn was interrupted by a restart before it finished.]"
  """Assistant text closing a crashed turn found at rebuild."""

  other_agent_text: str = "{author}: {text}"
  """Render template for another agent's assistant text. ``{author}``, ``{text}``."""

  other_agent_tool: str = "{author} ran {tool}({input}) -> {result}"
  """Render template for another agent's tool round. ``{author}``, ``{tool}``, ``{input}``, ``{result}``."""

  other_agent_tool_input_chars: int = 200
  """Truncation length for the tool input inside ``other_agent_tool``."""

  other_agent_tool_result_chars: int = 400
  """Truncation length for the tool result inside ``other_agent_tool``."""


class EmbeddingIndexConfig(BaseModel):
  """Settings for an OpenAI-compatible embedding endpoint."""

  model: str = Field(min_length=1)
  base_url: str = Field(min_length=1)
  dimensions: int | None = Field(default=None, gt=0)


class ContinuityIndexConfig(BaseModel):
  """Backend selection and its backend-specific settings."""

  type: str
  config: dict = {}

  @model_validator(mode="after")
  def _validate_embedding_settings(self) -> "ContinuityIndexConfig":
    if self.type == "embedding":
      EmbeddingIndexConfig.model_validate(self.config)
    return self


class ContinuityConfig(BaseModel):
  """Bounded working-set configuration (FR6/FR7 — sr2-94).

  When absent (``None`` on ``PipelineConfig.continuity``), continuity is
  disabled and configurations retain the legacy full-replay behavior.
  """

  recent_token_budget: int
  """Token budget for the recent dialogue window the selector retains."""

  hard_token_budget: int | None = None
  """Hard cap on total resolver output. ``None`` means the recent window
  budget alone bounds the compiled working set."""

  index: ContinuityIndexConfig | None = None
  """Optional retrieval backend and its YAML configuration."""

  retrieval_profiles: "dict[str, RetrievalProfileConfig]" = {}
  """Named retrieval policy profiles (spec: ``continuity.retrieval_profiles``)."""

  @model_validator(mode="after")
  def _validate_recent_budget_positive(self) -> "ContinuityConfig":
    if self.recent_token_budget <= 0:
      raise _ValidatableConfigError(
        f"recent_token_budget must be positive; got {self.recent_token_budget}"
      )
    return self


# ---------------------------------------------------------------------------
# Retrieval policy profiles (FR15 — sr2-97, AC8)
# ---------------------------------------------------------------------------

#: The profile defaults the policy engine understands. A typed ``Literal``
#: so a typo'd default (or a typo'd rule ``effect``) fails at config load
#: instead of silently deciding every retrieval.
RETRIEVAL_PROFILE_DEFAULTS = ("allow", "deny", "deny_cross_agent_personal")


class RetrievalRuleConfig(BaseModel):
  """One retrieval-profile rule, in the YAML spelling of the spec's example.

  A rule is conjunctive: it applies only when the candidate record satisfies
  every field the rule declares; a field the rule omits matches anything.
  ``project_relation: current`` matches records associated with one of the
  context's active projects. ``weight`` only means anything on a ``boost``
  rule.
  """

  id: str
  effect: Literal["allow", "deny", "boost"]
  kinds: list[str] = []
  topics: list[str] = []
  sensitivity: list[str] = []
  agents: list[str] = []
  agent_tags: list[str] = []
  target_agents: list[str] = []
  target_agent_tags: list[str] = []
  projects: list[str] = []
  project_relation: Literal["current", "other"] | None = None
  weight: float = 1.0

  @model_validator(mode="after")
  def _validate_weight(self) -> "RetrievalRuleConfig":
    if self.weight < 0:
      raise _ValidatableConfigError(
        f"retrieval rule {self.id!r}: weight must be non-negative; got {self.weight}"
      )
    return self


class RetrievalProfileConfig(BaseModel):
  """One named retrieval profile from ``continuity.retrieval_profiles`` (spec example).

  ``rules`` keep the YAML order: deny rules win wherever they match,
  evaluated before any allow or boost is considered. The ``default`` decides
  records no allow rule matched — a profile is configuration, so an unknown
  default (or an unknown rule effect) is rejected at load time rather than
  silently allowing everything.
  """

  default: Literal[RETRIEVAL_PROFILE_DEFAULTS] = "deny_cross_agent_personal"
  rules: list[RetrievalRuleConfig] = []

  @model_validator(mode="after")
  def _validate_rule_ids_unique(self) -> "RetrievalProfileConfig":
    seen: set[str] = set()
    for rule in self.rules:
      if rule.id in seen:
        raise _ValidatableConfigError(
          f"duplicate retrieval rule id: {rule.id!r}"
        )
      seen.add(rule.id)
    return self


ContinuityConfig.model_rebuild()


class PipelineConfig(BaseModel):
  layers: list[LayerConfig]
  transformers: list[TransformerConfig] = []
  token_budget: int = 200_000
  max_tool_iterations: int = 25
  max_parallel_tools: int | None = None
  replay_reasoning: bool = True
  llm_timeout_seconds: float | None = None
  circuit_breaker_failure_threshold: int = 3
  circuit_breaker_recovery_timeout: float = 60.0
  degradation: DegradationConfig | None = None
  final_answer: FinalAnswerConfig = FinalAnswerConfig()
  repeat_guard: RepeatGuardConfig = RepeatGuardConfig()
  tripwire: TripwireConfig = TripwireConfig()
  continuity: ContinuityConfig | None = None
  history: HistoryConfig = HistoryConfig()

  @model_validator(mode="before")
  @classmethod
  def _reject_top_level_retrieval_profiles(cls, data):
    if isinstance(data, dict) and "retrieval_profiles" in data:
      raise _ValidatableConfigError(
        "retrieval_profiles moved to continuity.retrieval_profiles"
      )
    return data
