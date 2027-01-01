"""spctr configuration models.

SpctrConfig is a superset of SR2's PipelineConfig:
  - agent:    spctr-owned concerns (name, tools, mcp_servers)
  - models:   dict[str, ModelConfig] — LLM endpoints
  - pipeline: SR2's native PipelineConfig — passed directly to SR2()

Public API (loaders):
  - load_resolved_config()        — 4-tier merge → dict (used by cli.resolve_config)
  - load_resolved_config_with_provenance() — 4-tier merge → (dict, provenance) (used by config show)
  - load_config_with_provenance() — tiers 1-3 merge → (dict, provenance) (used by config show)
  - load_merged_config()          — tiers 1-3 merge → dict (test-only; kept for tier-merge tests)
  - load_config()                 — single file → SpctrConfig (test-only; kept for mcp wiring tests)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sr2.config.models import PipelineConfig

from spctr.config_merge import merge_configs
from spctr.interfaces.discord.config import DiscordConfig
from spctr.interfaces.zulip.config import ZulipConfig
from spctr.path_resolution import ConfigPathError, resolve_path


@dataclass
class ProvenanceValue:
    """Tracks the winning source for a config value.

    Attributes:
        value: The actual config value (any type).
        source: Human-readable description of the file/tier that contributed
                this value. Examples:
                  "~/.sr2/config.yaml (global)"
                  "/project/.spctr.yaml (project)"
                  "/project/agents/base.yaml (extends)"
    """
    value: Any
    source: str


class ToolConfig(BaseModel):
    """Configuration for a single tool."""
    name: str
    class_path: str  # e.g. "spctr.tools.builtins.web_search:WebSearch"
    config: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    """Configuration for a single LLM endpoint.

    The params dict is forwarded as **kwargs to the LLM provider
    (e.g. temperature, top_p, max_tokens). This enables per-agent
    role-tuned sampling without code changes.
    """
    model: str
    base_url: str | None = None
    api_key: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    # obsidian-pt2k.1: total token ceiling (input estimate + requested
    # output, in llm-relay's estimate units) the serving endpoint accepts.
    # Set it to the largest node's context minus headroom (e.g. 229000 for
    # the relay mesh's 229376). None disables the guard: overlong requests
    # go out and die on the endpoint's 400 as before.
    context_limit: int | None = Field(default=None, gt=0)
    # Fraction of context_limit the proactive guard sheds against
    # (floor(context_limit * ratio)), leaving a margin for estimate error.
    # 1.0 keeps the full limit; no effect without context_limit.
    context_safety_ratio: float = Field(default=1.0, gt=0, le=1)
    # Wall-clock cap on one model call; None disables it.
    call_timeout_seconds: float | None = Field(default=900.0, gt=0)
    # Max silence between stream events (from call start for the first); None disables it.
    stall_timeout_seconds: float | None = Field(default=600.0, gt=0)
    # Retries of a streamed call that dies on a transport error; each re-sends the request.
    stream_retries: int = Field(default=2, ge=0)
    # Wait before retry k is this * 2**(k-1) seconds.
    stream_retry_backoff_seconds: float = Field(default=2.0, ge=0)
    # spc-1149: the model accepts image content parts (vision). When True,
    # chat interfaces pass image attachments as base64 image_url parts
    # instead of naming them in the prompt text only.
    vision: bool = False


class ImageReadConfig(BaseModel):
    """Workspace image-reading limits and model-facing tool text."""

    enabled: bool = True
    max_bytes: int = Field(default=1_000_000, gt=0)
    max_count: int = Field(default=4, gt=0)
    tool_description: str = "Bring workspace image files into this turn as image content."
    paths_description: str = "Absolute or workspace-relative image paths."
    not_image_error: str = "Not an image: {path}"
    missing_error: str = "No such image file: {path}"
    paths_error: str = "Image paths must be a list of strings."
    too_large_error: str = "Image too large: {path} is {size} bytes (byte cap: {max_bytes})"
    too_many_error: str = "Too many images: count cap is {max_count}"


class McpServerConfig(BaseModel):
    """Configuration for a single MCP server connection."""
    name: str
    type: str                     # "stdio", "http" (SSE), or "streamable-http"
    command: list[str] = Field(default_factory=list)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str = ""
    # Case-sensitive globs matched against the server's own tool names.
    # An empty include list offers every tool; exclude wins over include.
    include_tools: list[str] = Field(default_factory=list)
    exclude_tools: list[str] = Field(default_factory=list)
    # Prepended to the name the model sees; the server is still called with
    # the original name.
    tool_prefix: str = ""


class SkillConfig(BaseModel):
    """Configuration for a loadable skill file.

    Skills are knowledge packages loaded from disk at runtime. Each
    SkillConfig specifies a file path and the metadata used to register
    the skill in the SkillRegistry.
    """
    name: str
    path: str                       # File path (supports ~, ${VAR})
    description: str = ""           # Override description (derived from name if empty)
    version: str = "0.1.0"
    tags: list[str] = Field(default_factory=list)


class RemindersConfig(BaseModel):
    """Per-agent reminder settings (spc-139, FR6).

    One switch enables BOTH the ``reminder`` tool and the delivery loop;
    disabled (the default) registers neither, so a default config changes
    nothing.

    Attributes:
        enabled: Register the tool and start the delivery loop.
        timezone: IANA zone; ``at`` times and all rendered times use it.
            Required (nonempty) when enabled.
        store_path: Directory for this agent's reminder files (one
            ``<id>.md`` per reminder, FR 39). Defaults to
            ``$SR2_HOME/reminders/{agent}`` (SR2_HOME defaulting to
            ``~/.sr2``) — the interface substitutes ``{agent}`` with the
            agent name at wiring time.
        poll_seconds: Delivery loop poll interval.
        zulip_topic: Topic reminders are posted to on Zulip (FR9).
    """

    enabled: bool = False
    timezone: str = ""
    store_path: str = ""
    poll_seconds: float = Field(default=30.0, gt=0)
    zulip_topic: str = "reminders"

    def resolved_store_path(self, agent_name: str) -> str:
        """Store path with ``{agent}`` substituted, then expanded.

        An empty ``store_path`` resolves under the active SR2_HOME
        (spc-160) to the FR 39 layout ``$SR2_HOME/reminders/<agent_name>``;
        the store migrates a pre-spc-1138
        ``$SR2_HOME/state/<agent_name>/reminders.sqlite`` into it once on
        first start and leaves that file renamed.
        """
        if self.store_path:
            return str(
                Path(self.store_path.replace("{agent}", agent_name)).expanduser()
            )
        return str(resolve_sr2_home() / "reminders" / agent_name)


class HookConfig(BaseModel):
    """One lifecycle hook: a shell command plus an optional interface filter.

    Attributes:
        command: Shell command to run for the hook event. It receives the
            event payload as JSON on stdin (spc-1180, FR 3/FR 4).
        interfaces: Optional interface-name filter. When set, the hook runs
            only for sessions whose interface is in this list; when None,
            it runs on every interface (FR 2).
    """

    command: str
    interfaces: list[str] | None = None


class ScheduleTextsConfig(BaseModel):
    """Every string the ``schedule`` tool shows to a user or sends to a
    model (spc-1097), per the YAML-parameter mandate: tool description,
    input-schema descriptions, result formats and error texts. Defaults
    are the spec-pinned strings from agent-reminders.md verbatim (FR34
    keeps its increment-2 text); overriding one changes what the model
    sees or the user reads without a code change.

    Format-template placeholders (all other fields take none)::

        created_format              {id} {next} {destination} {payload_type} {summary}
        list_row_format             {id} {next} {cron} {destination} {payload_type} {summary} {last_status}
        destination_format          {channel}
        destination_topic_format    {channel} {topic}
        unknown_action_error        {action}
        invalid_cron_error          {reason}
        unknown_payload_type_error  {type}
        channel_not_found_error     {channel}
        channel_ambiguous_error     {channel}
        schedule_not_found_error    {id}
        already_cancelled_error     {id}
        cancel_failed_error         {id}
        cancelled_schedule_error    {id}
        cancelled_message           {id}
        executed_message            {id}
        invalid_file_notice         {filename} {reason}
        failure_notice_format       {id} {label} {error} {store}
    """

    # --- Tool schema (model-facing) --------------------------------------
    tool_description: str = (
        "Create, cancel, or manually run a recurring scheduled job "
        "(command or agent payload) that fires on a cron schedule."
    )
    cron_description: str = "5-field cron, e.g. '0 7 * * *' or '0 9 * * 1'"
    agent_description: str = (
        "Target agent for an agent payload; omit for the creating agent"
    )
    channel_description: str = "Same-platform channel name; omit for this channel"
    topic_description: str = "Zulip post topic; omit for the default"
    label_description: str = "Short name shown in posts and list"

    # --- Result formats (user-facing through the interface) --------------
    created_format: str = (
        "Schedule {id} set: {next} in {destination} ({payload_type}: {summary})"
    )
    list_row_format: str = (
        "{id} {next} cron={cron} {destination} {payload_type}: {summary} "
        "[{last_status}]"
    )
    destination_format: str = "#{channel}"
    destination_topic_format: str = "#{channel} > {topic}"
    empty_list_message: str = "No schedules."
    never_run_label: str = "never run"
    cancelled_message: str = "Cancelled schedule {id}"
    executed_message: str = "Schedule {id} executed. Next run remains as scheduled."
    invalid_file_notice: str = (
        "⚠️ Schedule file {filename} is invalid and will not run: {reason}"
    )
    # FR 53: failure-notice template. ``{label}`` renders as `` (label)``
    # when the schedule has one and ``""`` otherwise; ``{error}`` is the
    # one-line error summary capped at 200 characters; ``{store}`` is the
    # resolved schedule-store directory.
    failure_notice_format: str = (
        "⚠️ Schedule {id}{label} failed: {error} (store: {store})"
    )

    # --- Errors and refusals ----------------------------------------------
    need_interface_error: str = "Error: Schedules need the Discord interface"
    cross_platform_error: str = "Error: Cross-platform schedules are not supported"
    resolver_unusable_error: str = (
        "Error: channel lookup returned an unusable result"
    )
    no_resolver_error: str = "Error: named channels are not available in this build"
    unknown_action_error: str = "Error: unknown action '{action}'"
    cron_required_error: str = "Error: 'cron' is required and must not be empty"
    invalid_cron_error: str = "Error: invalid cron expression: {reason}"
    type_required_error: str = "Error: 'type' is required (command or agent)"
    unknown_payload_type_error: str = "Error: unknown payload type '{type}'"
    command_required_error: str = (
        "Error: 'command' is required for a command payload"
    )
    instruction_required_error: str = (
        "Error: 'instruction' is required for an agent payload"
    )
    channel_not_found_error: str = (
        "Error: channel '{channel}' not found on this platform"
    )
    channel_ambiguous_error: str = (
        "Error: channel '{channel}' is ambiguous on this platform"
    )
    id_required_cancel_error: str = "Error: 'id' is required for cancel"
    id_required_run_now_error: str = "Error: 'id' is required for run_now"
    schedule_not_found_error: str = "Error: schedule '{id}' not found"
    already_cancelled_error: str = "Error: schedule {id} is already cancelled"
    cancel_failed_error: str = "Error: schedule {id} could not be cancelled"
    cancelled_schedule_error: str = "Error: schedule {id} is cancelled"
    engine_unavailable_error: str = "Error: schedule engine not available"


class SchedulesConfig(BaseModel):
    """Per-agent schedule settings (spc-185, FR23).

    One switch enables BOTH the ``schedule`` tool and the schedule engine;
    disabled (the default) registers neither.

    Attributes:
        enabled: Register the tool and start the engine.
        timezone: IANA zone; cron is interpreted in this zone.
            Required (nonempty) when enabled.
        store_path: Directory holding this agent's schedule files (one
            ``<id>.md`` per schedule, spc-994). Defaults to
            ``$SR2_HOME/state/{agent}/schedules/``.
        poll_seconds: Engine poll interval.
        command_timeout_seconds: Default timeout for command payloads.
        agent_timeout_seconds: Default timeout for agent payloads (spc-187).
        zulip_topic: Default post topic for schedules created from Zulip,
            and for a Zulip schedule file without a ``topic`` key (FR47).
        invalid_notice_channel_id: Fallback channel for the engine's
            invalid-file notice when the file carries no usable
            destination (platform-native channel ID); empty means log
            only.
        on_failure: Default failure-notice policy for schedules without
            their own ``on_failure`` file key — ``notify`` (default) or
            ``silent``.
        failure_notice_cooldown_seconds: Per-schedule cooldown for the
            failure notice; a repeated failure with the same error line
            inside the cooldown is suppressed (0 disables it).
        texts: Every model-/user-facing string of the ``schedule`` tool
            (spc-1097, YAML-parameter mandate); defaults are the
            spec-pinned strings. See :class:`ScheduleTextsConfig`.
    """

    enabled: bool = False
    timezone: str = ""
    store_path: str = ""
    poll_seconds: float = Field(default=30.0, gt=0)
    command_timeout_seconds: float = Field(default=600.0, gt=0)
    agent_timeout_seconds: float = Field(default=600.0, gt=0)
    zulip_topic: str = "schedules"
    invalid_notice_channel_id: str = ""
    on_failure: str = "notify"
    failure_notice_cooldown_seconds: float = Field(default=3600.0, ge=0)
    texts: ScheduleTextsConfig = Field(default_factory=ScheduleTextsConfig)

    @field_validator("on_failure")
    @classmethod
    def _on_failure_is_known(cls, value: str) -> str:
        # FR 54: an unknown engine-level policy fails config load rather
        # than being coerced; the per-file FR40 validation is unchanged.
        if value not in ("notify", "silent"):
            raise ValueError(f"unknown on_failure {value!r}")
        return value

    def resolved_store_path(self, agent_name: str) -> str:
        """Store path with ``{agent}`` substituted, then expanded."""
        if self.store_path:
            return str(
                Path(self.store_path.replace("{agent}", agent_name)).expanduser()
            )
        return str(resolve_sr2_home() / "state" / agent_name / "schedules")


class SituationSourceConfig(BaseModel):
    """One declared situation source (sr2-102 / FR22).

    The ``type`` field selects the built-in adapter: ``files``, ``git``,
    or ``beads``.  ``paths`` is used by ``files``; ``repo`` by ``git``;
    ``project`` by ``beads``.  ``required`` controls whether a failure is
    surfaced as a structured ``ContinuityFailure`` (FR29).
    """

    type: str
    paths: list[str] = []
    repo: str = ""
    project: str = ""
    required: bool = True

    def model_post_init(self, __context: object) -> None:
        _VALID_SOURCE_TYPES = {"files", "git", "beads"}
        if self.type not in _VALID_SOURCE_TYPES:
            raise ValueError(
                f"unknown situation source type {self.type!r}; "
                f"expected one of {sorted(_VALID_SOURCE_TYPES)}"
            )


class ContinuityConfig(BaseModel):
    """Continuity grounding configuration (sr2-102 / FR22)."""

    situation_sources: list[SituationSourceConfig] = []


class ResumeConfig(BaseModel):
    """Restore-failed reply notice (spctr-47).

    The restore switch and the markers moved to SR2's
    ``PipelineConfig.history`` block (spec sr2-owns-history FR 11, FR 5-6);
    history itself is loaded by SR2 from the shared provenance store.
    What stays here is the interface-facing notice text.
    """

    restore_failed_notice: str = "Earlier context for this conversation could not be restored."
    """One-shot notice prepended to the next reply when a load fails."""


class PermissionRule(BaseModel):
    """One ``agent.permissions`` rule: a tool glob plus optional argument globs.

    Every field listed in ``args`` has to match. A field the rule does not
    list is not checked.
    """

    model_config = ConfigDict(extra="forbid")

    tool: str = Field(min_length=1)
    args: dict[str, str] = Field(default_factory=dict)


class PermissionPolicy(BaseModel):
    """The ``agent.permissions`` block of one config file.

    Unknown keys are errors: a mistyped rule must not silently allow a call.
    """

    model_config = ConfigDict(extra="forbid")

    default: Literal["allow", "deny"] = "allow"
    deny: list[PermissionRule] = Field(default_factory=list)
    allow: list[PermissionRule] = Field(default_factory=list)
    # Arguments holding shell commands, where compound commands are checked.
    shell_args: list[str] = Field(default_factory=lambda: ["command"])
    # Tool result the model gets for a denied call; {tool} is the called name.
    denied_message: str = (
        "Permission denied: this agent's permission rules blocked the {tool} "
        "call, so it did not run. Do not retry it unchanged."
    )

    @field_validator("denied_message")
    @classmethod
    def _denied_message_formats(cls, value: str) -> str:
        try:
            value.format(tool="")
        except (LookupError, ValueError, AttributeError) as exc:
            raise ValueError(f"only the {{tool}} placeholder is available: {exc!r}")
        return value

    @model_validator(mode="after")
    def _allow_needs_default_deny(self) -> PermissionPolicy:
        if self.allow and self.default != "deny":
            raise ValueError("allow rules restrict nothing without 'default: deny'")
        return self


class AgentConfig(BaseModel):
    """Agent-level configuration — spctr-owned concerns only.

    model / base_url / system_prompt have been removed. They now live in
    the models and pipeline sections respectively.
    """
    name: str = "spctr"
    tools: list[ToolConfig] = Field(default_factory=list)
    skills: list[SkillConfig] = Field(default_factory=list)
    default_skills: bool = Field(
        default=True,
        description=(
            "Register the builtin DEFAULT_SKILLS (sr2-conventions, "
            "solid-review). Set false for a guest-facing agent: those skills "
            "describe SR2's own architecture and file layout, which has "
            "nothing to do with such an agent's job and should not be "
            "readable by whoever it is talking to. Config cannot otherwise "
            "withhold them — they are registered before agent.skills and "
            "agent.skills_dirs are even read."
        ),
    )
    skills_dirs: list[str] = Field(
        default_factory=list,
        description=(
            "Directories to scan for skill files. Each directory is globed "
            "for markdown/text files with YAML frontmatter containing "
            "name/description. Supports ~ and ${VAR} interpolation."
        ),
    )
    mcp_servers: list[McpServerConfig] = Field(default_factory=list)
    tool_result_max_bytes: int = Field(default=65536)
    tool_limit_notice: str = Field(default="Tool iteration limit reached; stopping.")
    reminders: RemindersConfig = Field(default_factory=RemindersConfig)
    schedules: SchedulesConfig = Field(default_factory=SchedulesConfig)
    image_read: ImageReadConfig = Field(default_factory=ImageReadConfig)
    resume: ResumeConfig = Field(default_factory=ResumeConfig)
    permissions: list[PermissionPolicy] = Field(
        default_factory=list,
        description=(
            "Allow/deny rules checked before every tool call. A config file "
            "writes one mapping; merging collects one policy per file, and a "
            "call has to pass all of them."
        ),
    )

    @field_validator("permissions", mode="before")
    @classmethod
    def _single_policy_to_list(cls, value: Any) -> Any:
        return value if isinstance(value, list) else [value]


class SpctrConfig(BaseModel):
    """Top-level spctr configuration.

    models and pipeline are required: spctr cannot start without knowing
    which LLM to call and what pipeline to run.
    """
    agent: AgentConfig
    models: dict[str, ModelConfig]
    pipeline: PipelineConfig
    active_model: str = Field(
        default="default",
        description=(
            "Which entry in `models` the agent talks to. Defaults to "
            "'default'. A writable pointer file (path in the "
            "SR2_ACTIVE_MODEL_FILE env var) can override this at runtime, so "
            "`/model` can switch models without writing the read-only config. "
            "An unknown name falls back to 'default' — see active_model_config."
        ),
    )
    continuity: ContinuityConfig = ContinuityConfig()
    repl_handoff_start: str = "→ {agent} took over · {frame_id}"
    repl_handoff_end: str = "← {agent} · {status} · {duration}"
    repl_handoff_stop: str = "⏹ Stopping {agent}…"
    # spctr-44: persistent line in the streaming frame while a handoff runs.
    repl_handoff_indicator: str = "{agent} running · {frame_id} · {elapsed}"
    # spctr-156: one transient line while a sent message waits for output.
    repl_waiting_indicator: str = "sent {time} · {agent} is working… {elapsed}"
    # spctr-28: REPL message queue — capture follow-ups typed mid-turn.
    repl_queue_enabled: bool = True
    repl_queue_preview_len: int = 60
    repl_queue_notice: str = "queued ({count}) — {preview}"
    repl_queue_unavailable: str = (
        "busy — slash commands are unavailable until this turn ends"
    )
    repl_queue_status: str = "queued: {count} · next: {preview}"
    repl_queue_list_header: str = "Queued messages ({count}):"
    repl_queue_list_item: str = "  {index}. {preview}"
    repl_queue_cleared: str = "Queue cleared ({count} discarded)."
    repl_queue_empty: str = "Queue is empty."
    repl_queue_disabled: str = "Queue is disabled (repl_queue_enabled: false)."
    repl_queue_help: str = "list queued messages (typed while a turn is active)"
    repl_queue_clear_help: str = "discard all queued messages"
    discord: DiscordConfig | None = None
    zulip: ZulipConfig | None = None
    provenance_store_path: str | None = Field(
        default=None,
        description=(
            "Path to the SQLite provenance database for pipeline context "
            "tracking (Entry/EntryOrigin lineage). Defaults to "
            "~/.spctr/provenance.db. Set to empty string to disable "
            "persistent provenance (fall back to in-memory)."
        ),
    )
    memory_store_dsn: str | None = Field(
        default=None,
        description=(
            "DSN for the persistent Postgres-backed memory store "
            "(PostgresMemoryStore). None means: use the SPCTR_MEMORY_DSN "
            "environment variable if set, otherwise fall back to the "
            "in-memory store. An empty string ('') explicitly disables "
            "persistence and forces the in-memory store even if the env var "
            "is set."
        ),
    )
    hooks: dict[str, list[HookConfig]] = Field(
        default_factory=dict,
        description=(
            "Lifecycle hooks: event name -> ordered hook list. "
            "Events: SessionStart, UserPromptSubmit, Stop; "
            "AskUserQuestion is reserved and not emitted."
        ),
    )

    @field_validator("hooks")
    @classmethod
    def _hooks_keys_are_known_events(cls, value: dict[str, Any]) -> dict[str, Any]:
        # Lazy: hooks.py types itself against HookConfig, so importing it
        # at module scope would make config <-> hooks circular.
        from spctr.hooks import EVENTS

        unknown = sorted(key for key in value if key not in EVENTS)
        if unknown:
            raise ValueError(
                "unknown hook event name "
                + ", ".join(repr(name) for name in unknown)
                + f"; known events are {', '.join(sorted(EVENTS))}."
            )
        return value

    @property
    def active_model_config(self) -> ModelConfig:
        """The ModelConfig the agent uses, resolving `active_model`.

        Falls back to 'default', then to the first defined model, so a stale
        or invalid pointer can never leave the agent with no LLM to call.
        """
        if self.active_model in self.models:
            return self.models[self.active_model]
        if "default" in self.models:
            return self.models["default"]
        return next(iter(self.models.values()))


class CircularExtendsError(Exception):
    """Raised when a circular 'extends:' chain is detected in config files."""


def resolve_extends(
    config: dict,
    declaring_file: Path,
    env: dict[str, str] | None = None,
) -> dict:
    """Resolve extends: key recursively, building the full inheritance chain.

    Thin wrapper around ``_resolve_extends_with_provenance`` that drops
    the provenance output. Public API — used by tests and legacy loaders.

    Args:
        config: The already-parsed config dict from the declaring file.
        declaring_file: Absolute path to the declaring config file.
        env: Environment variables for ${VAR} interpolation in extends paths.

    Returns:
        The fully-merged config dict with extends applied.

    Raises:
        CircularExtendsError: If a file appears twice in the extends chain.
        FileNotFoundError: If the extended file does not exist.
    """
    declaring_source = f"{declaring_file}"
    resolved_config, _ = _resolve_extends_with_provenance(
        config,
        declaring_file=declaring_file,
        declaring_source=declaring_source,
        env=env,
    )
    return resolved_config


# Known path fields in resolver config dicts that should be resolved.
_RESOLVER_PATH_FIELDS: frozenset[str] = frozenset(
    ("plans_root", "knowledge_root")
)


def resolve_resolver_paths(
    config: dict,
    declaring_file: Path,
    env: dict[str, str] | None = None,
) -> None:
    """Resolve path fields in all resolver config dicts within *config*.

    Walks ``pipeline.layers[*].resolvers[*].config`` and applies
    ``resolve_path()`` to known path fields (``plans_root``,
    ``knowledge_root``). Non-path fields (``project``, ``max_tokens``,
    etc.) are left untouched.

    Also injects ``declaring_dir`` (the declaring file's parent directory
    as an absolute string) into each resolver config for downstream
    consumers that need to know the config file's location.

    Mutates *config* in place.

    Args:
        config: The merged config dict (after extends resolution + tier merge).
        declaring_file: The config file against which relative paths resolve.
        env: Environment variables for ``${VAR}`` interpolation.

    Raises:
        ConfigPathError: If a ``${VAR}`` token in a path field references
            an unset environment variable.
    """
    pipeline = config.get("pipeline")
    if not isinstance(pipeline, dict):
        return

    layers = pipeline.get("layers")
    if not isinstance(layers, list):
        return

    declaring_dir = str(declaring_file.parent.resolve())

    for layer in layers:
        if not isinstance(layer, dict):
            continue
        resolvers = layer.get("resolvers")
        if not isinstance(resolvers, list):
            continue

        for resolver in resolvers:
            if not isinstance(resolver, dict):
                continue
            resolver_config = resolver.get("config")
            if not isinstance(resolver_config, dict):
                continue

            for field in _RESOLVER_PATH_FIELDS:
                raw_value = resolver_config.get(field)
                if not isinstance(raw_value, str):
                    continue

                try:
                    resolved = resolve_path(raw_value, declaring_file, env)
                except ConfigPathError:
                    raise
                resolver_config[field] = str(resolved)

            resolver_config["declaring_dir"] = declaring_dir


def _default_tier_paths(sr2_home: Path, cwd: Path) -> list[Path]:
    """Return the standard 3-tier config paths (lowest → highest priority).

    Tier 1. ``$SR2_HOME/config.yaml``   — user global defaults
    Tier 2. ``$SR2_HOME/spctr.yaml``  — spctr-specific defaults
    Tier 3. ``<cwd>/.spctr.yaml``     — project overrides
    """
    return [
        sr2_home / "config.yaml",
        sr2_home / "spctr.yaml",
        cwd / ".spctr.yaml",
    ]


def _host_local_tier_paths(positional_file: Path, sr2_home: Path) -> list[Path]:
    """Return the host-local tier for an agent config, if it applies.

    An agent config at ``$SR2_HOME/agents/<name>.yaml`` gains a highest-priority
    sibling tier ``$SR2_HOME/agents/<name>.local.yaml`` (gitignored in sr2-home,
    so each host keeps its own values). Returns ``[]`` when the positional file
    is missing, is not directly under ``$SR2_HOME/agents/``, or has no local
    sibling — so a missing positional file still fails as the last tier.
    """
    if not positional_file.exists():
        return []
    resolved = positional_file.resolve()
    if resolved.parent != (sr2_home / "agents").resolve():
        return []
    local = resolved.with_name(f"{resolved.stem}.local.yaml")
    return [local] if local.exists() else []


def resolve_sr2_home(env: dict[str, str] | None = None) -> Path:
    """Resolve SR2_HOME. Defaults to ~/.sr2 if env var unset.

    Args:
        env: Environment variables dict. Defaults to os.environ.

    Returns:
        Absolute resolved Path for SR2_HOME.
    """
    if env is None:
        env = dict(os.environ)

    raw = env.get("SR2_HOME")
    if raw is None:
        return Path("~/.sr2").expanduser().resolve()
    return Path(raw).expanduser().resolve()


def load_merged_config(
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict:
    """Load and merge config from the default 3 tiers (no positional file).

    Tier order (lowest to highest priority):
    1. $SR2_HOME/config.yaml      — user global defaults
    2. $SR2_HOME/spctr.yaml     — spctr-specific defaults
    3. <cwd>/.spctr.yaml        — project overrides
    4. CLI args (deferred — not implemented, reserved)

    Missing files at any tier are silently skipped.
    Returns the merged config dict.

    .. note:: Test-only; kept for tier-merge tests.
    """
    if cwd is None:
        cwd = Path.cwd()
    if env is None:
        env = dict(os.environ)

    sr2_home = resolve_sr2_home(env)
    paths = _default_tier_paths(sr2_home, cwd)

    merged, _ = _resolve_tiers_with_provenance(
        paths, sr2_home=sr2_home, cwd=cwd, env=env, require_last=False
    )
    return merged


def _tier_label(path: Path, sr2_home: Path, cwd: Path) -> str:
    """Return a human-readable tier label for a config file path."""
    try:
        path = path.resolve()
        sr2_home = sr2_home.resolve()
        cwd = cwd.resolve()
    except Exception:
        pass

    # Check if it's under sr2_home
    try:
        path.relative_to(sr2_home)
        name = path.name
        if name.endswith(".local.yaml"):
            return f"{path} (host-local)"
        if name == "config.yaml":
            return f"{path} (global)"
        return f"{path} (global-spctr)"
    except ValueError:
        pass

    # Check if it's under cwd
    try:
        path.relative_to(cwd)
        return f"{path} (project)"
    except ValueError:
        pass

    return f"{path} (extends)"


def _build_provenance(
    config: dict,
    source: str,
) -> dict:
    """Build a provenance map for a config dict with all top-level keys from source."""
    return {
        key: ProvenanceValue(value=val, source=source)
        for key, val in config.items()
    }


def _merge_provenance(
    parent_provenance: dict,
    child_provenance: dict,
    child_config: dict,
    parent_config: dict,
) -> dict:
    """Merge two provenance maps: child wins for keys it provides.

    For keys only in parent, keep parent provenance.
    For keys in child, use child provenance (child wins).
    """
    result = dict(parent_provenance)
    for key in child_config:
        if key in child_provenance:
            result[key] = child_provenance[key]
        else:
            # Key came from child but wasn't explicitly tracked — use child source
            # This shouldn't normally happen but handle it gracefully
            if child_provenance:
                first_source = next(iter(child_provenance.values())).source
            else:
                first_source = "unknown"
            result[key] = ProvenanceValue(value=child_config[key], source=first_source)
    return result


def _resolve_extends_with_provenance(
    config: dict,
    declaring_file: Path,
    declaring_source: str,
    env: dict[str, str] | None = None,
    _chain: list[Path] | None = None,
) -> tuple[dict, dict]:
    """Resolve extends: key recursively, tracking provenance.

    Returns:
        (resolved_config, provenance_map) where provenance_map has the same
        top-level keys as resolved_config, with ProvenanceValue leaves.
    """
    if _chain is None:
        _chain = []

    declaring_file = declaring_file.resolve()

    if declaring_file in _chain:
        chain_str = " -> ".join(str(p) for p in _chain) + f" -> {declaring_file}"
        raise CircularExtendsError(
            f"Circular 'extends:' detected: {chain_str}"
        )

    current_chain = _chain + [declaring_file]

    extends_raw = config.get("extends")
    if extends_raw is None:
        # No extends: provenance is declaring_file for all keys
        child_without_extends = {k: v for k, v in config.items() if k != "extends"}
        provenance = _build_provenance(child_without_extends, declaring_source)
        return child_without_extends, provenance

    # Resolve the extends path
    parent_path = resolve_path(str(extends_raw), declaring_file, env)

    if not parent_path.exists():
        raise FileNotFoundError(
            f"Extended config file not found: {parent_path} "
            f"(referenced from {declaring_file})"
        )

    # Load the parent file
    parent_raw = yaml.safe_load(parent_path.read_text())
    if parent_raw is None:
        parent_raw = {}

    parent_source = f"{parent_path} (extends)"

    # Recursively resolve the parent's own extends chain
    parent_resolved, parent_provenance = _resolve_extends_with_provenance(
        parent_raw,
        declaring_file=parent_path,
        declaring_source=parent_source,
        env=env,
        _chain=current_chain,
    )

    # Strip 'extends' from the declaring config
    child_without_extends = {k: v for k, v in config.items() if k != "extends"}
    child_provenance = _build_provenance(child_without_extends, declaring_source)

    # Merge: parent is base, child on top
    merged = merge_configs(parent_resolved, child_without_extends)

    # Merge provenance: child keys take child provenance, parent-only keys keep parent provenance
    merged_provenance = _merge_provenance(
        parent_provenance=parent_provenance,
        child_provenance=child_provenance,
        child_config=child_without_extends,
        parent_config=parent_resolved,
    )

    return merged, merged_provenance


def load_config_with_provenance(
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[dict, dict]:
    """Load config tracking the winning source for each top-level key.

    Delegates to ``_resolve_tiers_with_provenance`` with the default 3-tier
    paths. See that function for tier order and provenance semantics.

    Returns:
        (merged_config, provenance_map)
        provenance_map has the same top-level key structure as merged_config,
        with values as ProvenanceValue(value, source) objects.

    Args:
        cwd: Working directory for tier 3 lookup. Defaults to Path.cwd().
        env: Environment variables dict. Defaults to os.environ.
    """
    if cwd is None:
        cwd = Path.cwd()
    if env is None:
        env = dict(os.environ)

    sr2_home = resolve_sr2_home(env)
    paths = _default_tier_paths(sr2_home, cwd)

    return _resolve_tiers_with_provenance(
        paths, sr2_home=sr2_home, cwd=cwd, env=env, require_last=False
    )


def _resolve_tiers_with_provenance(
    paths: list[Path],
    sr2_home: Path,
    cwd: Path,
    env: dict[str, str] | None,
    require_last: bool = False,
) -> tuple[dict, dict]:
    """Resolve and merge an ordered list of tier paths, tracking provenance.

    Shared resolution core for both the tier-only and positional-file-aware
    loaders. Each path is yaml-loaded, extends-resolved (with provenance), then
    merged in order (later paths win). Missing files are silently skipped,
    EXCEPT the final path when ``require_last`` is True (the positional file
    must exist).

    De-dup: a path whose resolved absolute location was already processed is
    skipped, so passing a tier file as the positional file does not merge it
    twice.

    Args:
        paths: Ordered tier paths, lowest to highest priority.
        sr2_home: Resolved SR2_HOME (for tier labelling).
        cwd: Resolved working directory (for tier labelling).
        env: Environment for ${VAR} interpolation in extends paths.
        require_last: If True, the last path must exist (else FileNotFoundError).

    Returns:
        (merged_config, provenance_map)
    """
    result: dict = {}
    result_provenance: dict = {}
    seen: set[Path] = set()

    for index, path in enumerate(paths):
        is_last = index == len(paths) - 1
        if not path.exists():
            if is_last and require_last:
                raise FileNotFoundError(f"Config not found: {path}")
            continue

        resolved = path.resolve()
        if resolved in seen:
            # De-dup: already merged this file at a lower tier.
            continue
        seen.add(resolved)

        raw = yaml.safe_load(path.read_text())
        if raw is None:
            raw = {}

        source = _tier_label(path, sr2_home, cwd)
        tier_config, tier_provenance = _resolve_extends_with_provenance(
            raw,
            declaring_file=path,
            declaring_source=source,
            env=env,
        )

        result = merge_configs(result, tier_config)
        result_provenance = _merge_provenance(
            parent_provenance=result_provenance,
            child_provenance=tier_provenance,
            child_config=tier_config,
            parent_config=result,
        )

    return result, result_provenance


def load_resolved_config_with_provenance(
    positional_path: str | Path,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[dict, dict]:
    """Resolve the unified 4-tier config with the positional file at tier 4.

    Tier order (lowest to highest priority):
    1. $SR2_HOME/config.yaml
    2. $SR2_HOME/spctr.yaml
    3. <cwd>/.spctr.yaml
    4. extends-resolved(<positional_path>)
    5. $SR2_HOME/agents/<name>.local.yaml  — host-local, wins over all; only
       when the positional file is $SR2_HOME/agents/<name>.yaml

    Missing tier files (1-3, 5) are silently skipped; the positional file must
    exist (FileNotFoundError otherwise). If the positional path resolves to the
    same file as a lower tier, it is not merged twice. Circular extends in any
    file raises CircularExtendsError.

    Args:
        positional_path: Path to the tier-4 config file (required).
        cwd: Working directory for tier 3 lookup. Defaults to Path.cwd().
        env: Environment variables dict. Defaults to os.environ.

    Returns:
        (merged_config, provenance_map) — provenance keys contributed by the
        positional file carry that file's source label.
    """
    if cwd is None:
        cwd = Path.cwd()
    if env is None:
        env = dict(os.environ)

    sr2_home = resolve_sr2_home(env)

    positional_file = Path(positional_path)
    paths = _default_tier_paths(sr2_home, cwd) + [positional_file]

    result, result_provenance = _resolve_tiers_with_provenance(
        paths + _host_local_tier_paths(positional_file, sr2_home),
        sr2_home=sr2_home,
        cwd=cwd,
        env=env,
        require_last=True,
    )

    # Resolve path fields in resolver configs (FR10)
    resolve_resolver_paths(result, positional_file, env)

    return result, result_provenance


def load_resolved_config(
    positional_path: str | Path,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict:
    """Resolve the unified 4-tier config with the positional file at tier 4.

    Same resolution as load_resolved_config_with_provenance but returns only
    the merged config dict. See that function for tier order and semantics.

    Args:
        positional_path: Path to the tier-4 config file (required).
        cwd: Working directory for tier 3 lookup. Defaults to Path.cwd().
        env: Environment variables dict. Defaults to os.environ.

    Returns:
        The merged config dict.
    """
    config, _ = load_resolved_config_with_provenance(
        positional_path, cwd=cwd, env=env
    )
    return config


def format_dry_run(
    config: dict,
    provenance: dict,
    errors: list[str],
    show_provenance: bool = True,
) -> str:
    """Format the dry-run report as a string.

    Outputs:
    - Merged YAML with inline provenance comments (if show_provenance=True)
    - Validation errors section
    - Exit-code hint (0 = clean, 1 = errors)

    Args:
        config: The merged config dict.
        provenance: The provenance map from load_config_with_provenance.
        errors: List of validation error strings (from SpctrConfig pydantic validation).
        show_provenance: If True, annotate each top-level key with its source.

    Returns:
        Formatted report string.
    """
    lines: list[str] = []

    if config:
        if show_provenance:
            # Output each top-level key as YAML with a provenance comment
            for key, value in config.items():
                key_yaml = yaml.dump({key: value}, default_flow_style=False).rstrip()
                pv = provenance.get(key)
                if pv is not None:
                    # Add comment to first line
                    first_line, *rest_lines = key_yaml.split("\n")
                    annotated = f"{first_line}  # ← {pv.source}"
                    if rest_lines:
                        key_yaml = "\n".join([annotated] + rest_lines)
                    else:
                        key_yaml = annotated
                lines.append(key_yaml)
        else:
            # Plain YAML — no annotations
            lines.append(yaml.dump(config, default_flow_style=False).rstrip())
    else:
        lines.append("{}")

    if errors:
        lines.append("")
        lines.append("errors:")
        for err in errors:
            lines.append(f"  - {err}")

    exit_code = 1 if errors else 0
    lines.append("")
    lines.append(f"# exit code: {exit_code}")

    return "\n".join(lines) + "\n"





def load_config(source: str | Path | dict) -> SpctrConfig:
    """Build a SpctrConfig from a YAML file path or a pre-merged dict.

    - When ``source`` is a str/Path: load YAML from that file.
      Raises FileNotFoundError if the path does not exist.
    - When ``source`` is a dict: treat it as the already-merged config.

    Raises pydantic.ValidationError if the data is structurally invalid.
    """
    if isinstance(source, dict):
        return SpctrConfig(**source)

    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {source}")

    raw = yaml.safe_load(p.read_text())
    return SpctrConfig(**raw)
