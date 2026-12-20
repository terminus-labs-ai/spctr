"""SR2 — top-level orchestrator.

Wires PipelineConfig → PipelineEngine, drives the turn loop, streams LLM
responses, and emits the assistant_response event on the shared bus.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Literal, TYPE_CHECKING, TypeVar

from ulid import ULID

from sr2.config.models import ConfigError, FinalAnswerConfig, LayerConfig, PipelineConfig, RepeatGuardConfig, ResolverConfig, ToolLoopLimitError, ToolProviderConfig, TransformerConfig, TripwireConfig
from sr2.degradation.circuit_breaker import CircuitBreaker, CircuitBreakerOpenError
from sr2.tripwire import Tripwire
from sr2.pipeline.provenance import (
    CONVERSATION_LAYERS,
    TURN_ARCHIVE_LAYER,
    ContextAuthority,
    ContextLifecycle,
    ContextReason,
    ContextScope,
    ConversationIndexEntry,
    Entry,
    EntryOrigin,
    InMemoryProvenanceStore,
    ProvenanceStore,
)

if TYPE_CHECKING:
    from sr2.continuity.store import ContinuityStore
    from sr2.pipeline.tracing import Tracer
    from sr2.memory.protocol import MemoryExtractor, MemoryStore
from sr2.models import Message, TextBlock, ThinkingBlock, TokenUsage, ToolInputError, ToolResultBlock, ToolUseBlock, is_malformed
from sr2.pipeline.compilation import AppendStrategy, PrefixStrategy
from sr2.pipeline.dependencies import Dependencies
from sr2.pipeline.engine import PipelineEngine
from sr2.pipeline.event_bus import EventBus
from sr2.pipeline.events import Event, EventPhase
from sr2.pipeline.layer import Layer
from sr2.pipeline.models import CompilationTarget
from sr2.pipeline.protocols import Resolver, TokenCounter, ToolSource, Transformer
from sr2.plugins.registry import PluginRegistry
from sr2.protocols.llm import (
    CompletionRequest,
    CompletionResponse,
    LLMCallable,
    StreamEvent,
)

logger = logging.getLogger(__name__)

_ArchiveRow = TypeVar("_ArchiveRow", Entry, ConversationIndexEntry)

# FR1: Type alias for the tool executor callable.
ToolExecutor = Callable[[ToolUseBlock], Awaitable[ToolResultBlock]]


def _malformed_tool_call_message(tool_name: str, tool_input_error: ToolInputError) -> str:
  """Build the tool result a model receives when its tool-call arguments fail to parse.

  obsidian-1fmv: keeps the turn alive. The message distinguishes a hard
  stop (invalid JSON) from a soft one (the call was cut off by the output
  token limit, i.e. finish_reason "length"), so the model knows whether it
  should retry with valid arguments or a shorter payload.

  obsidian-2sr3: reads the typed ``ToolInputError`` contract the LLM
  integration builds (formerly magic keys in a ``meta`` dict). Only a call
  whose arguments never completed reaches this builder — a length-boundary
  notice on cleanly parsed arguments is ``arguments_complete=True`` and is
  never refused, so the truncation branch below always cites a real
  mid-JSON stop.
  """
  error = tool_input_error.error or "unparseable arguments"
  if tool_input_error.truncated:
    return (
      f"Tool call '{tool_name}' was truncated by the output length limit "
      f"before its arguments were complete (arguments ended mid-JSON: {error}). "
      "The call was not executed. Retry with a shorter or split-up argument payload."
    )
  return (
    f"Tool call '{tool_name}' was not executed: its arguments are invalid JSON "
    f"(parse error: {error}). Retry with valid JSON arguments."
  )

# sr2-37: Placeholder text used when the LLM returns an empty response twice
# in a row (original + one retry). Stored in history like normal final text.
EMPTY_RESPONSE_PLACEHOLDER = "[empty model response]"


# sr2-121: How the forced final answer classifies the reason it stopped a run.
# The repeat guard (sr2-122) passes "repeat" with its own reason text.
FinalAnswerReason = Literal["limit", "repeat"]


@dataclass(frozen=True)
class LoadResult:
    """Outcome of ``SR2.load()`` (FR 10)."""

    messages: int
    """Rendered messages in the loaded conversation (0 on empty/failed)."""

    interrupted: bool
    """The newest turn was closed by the interrupted marker at rebuild."""

    failed: bool
    """The store read failed; the instance runs with empty history."""


class ConversationNotEmptyError(Exception):
    """``import_history()`` refused: the conversation already has entries."""


#: The conversation layer holding checkpoint entries (FR 7).
CONVERSATION_CHECKPOINT_LAYER = "conversation_checkpoint"

#: The conversation layer holding rewind entries (FR 8).
SESSION_REWIND_LAYER = "session_rewind"


def _limit_reason_text(max_tool_iterations: int) -> str:
    """sr2-121: the ``{reason}`` text for a run stopped at the tool-call limit.

    Spec spc-959 § Interfaces: ``you reached the tool-call limit of
    {max_tool_iterations} iterations``.
    """
    return f"you reached the tool-call limit of {max_tool_iterations} iterations"


def _repeat_reason_text(first_call: int, identical_calls: int) -> str:
    """sr2-122: the ``{reason}`` text for a run stopped by the repeat guard.

    Spec spc-959 § Interfaces: ``you repeated call {first_call}
    {identical_calls} times``.
    """
    return f"you repeated call {first_call} {identical_calls} times"


@dataclass(frozen=True)
class _GuardStop:
    """sr2-122: the repeat guard ended the run inside one tool iteration.

    Carries the trigger back to ``turn()``: the stop note already replaced
    the triggering call's result, and the forced final answer (reason
    ``repeat``) is built from the iteration's already-built assistant content
    and results (sr2-123), not from its tool_use stream events.
    """

    reason_text: str
    meta: dict


@dataclass(frozen=True)
class ToolIterationResult:
    """Return value of SR2._run_tool_iteration().

    Captures all outputs from one LLM stream + tool-execution cycle so that
    the ``turn()`` async generator can decide what to yield without being
    coupled to the iteration internals.

    When ``tool_use_blocks`` is empty, the iteration is final (no more tools
    to execute) and ``tool_result_blocks`` will also be empty.
    """

    text: str
    """Concatenated text from LLM stream events in this iteration."""

    had_tool_events: bool = False
    """obsidian-1fmv: the LLM emitted at least one tool_use stream event in this
    iteration. Distinct from ``tool_use_blocks`` — malformed tool calls are
    excluded from ``tool_use_blocks`` (they are not executed) yet still make
    the iteration a tool-use iteration that must feed back a tool result."""

    tool_use_blocks: list[ToolUseBlock] = field(default_factory=list)
    """Tool-use blocks extracted from the LLM response that are valid enough to
    execute (empty → nothing to run this iteration)."""

    tool_result_blocks: list[ToolResultBlock] = field(default_factory=list)
    """Results from executing the tool-use blocks (empty if final or no executor)."""

    assistant_content: list = field(default_factory=list)
    """Full assistant content (text + tool_use blocks) for this iteration."""

    usage: TokenUsage = field(default_factory=TokenUsage)
    """TokenUsage from this iteration's LLM call."""

    raw_events: list[StreamEvent] = field(default_factory=list)
    """Raw StreamEvents from the LLM for re-yielding to the caller."""

    forced_final_answer: bool = False
    """sr2-121: True when this iteration is the forced final answer — the tool
    calls of the current iteration were deliberately left unexecuted (each got
    ``final_answer.not_run`` as its result) and one tool-less LLM call has
    already been made to produce ``text``. ``turn()`` finalizes immediately
    instead of rebuilding a tool-carrying request."""

    reason: str = ""
    """sr2-121: why the run was forced — ``"limit"`` or ``"repeat"``. Only
    meaningful when ``forced_final_answer`` is True; carried on the
    ``final_answer`` stream event's meta (spec spc-959 FR 6)."""

    fallback_used: bool = False
    """sr2-121: True when the forced reply was empty, whitespace-only or
    contained a tool call and ``final_answer.fallback`` replaced it."""

    repeat_guard_event: "dict | None" = None
    """sr2-122: the repeat_guard meta (spec spc-959 FR 17) of the guard action
    this iteration produced, if any — ``action`` ``"note"`` or ``"stop"``.
    At most one call per turn triggers an action: the stop ends the run."""

    repeat_guard_stop: "_GuardStop | None" = None
    """sr2-122: set when the repeat guard stopped the run in this iteration.
    ``turn()`` runs the forced final answer with reason ``repeat`` from it
    (spec spc-959 FR 11), regardless of ``final_answer.enabled``."""

    received_result_blocks: "dict[str, ToolResultBlock] | None" = None
    """sr2-138: the received tool-result blocks (FR3, AC2) — a copy of each
    executed result block taken at execution time, before the repeat guard
    or the tripwire replaces or appends to the live block's content in
    place. Maps ``tool_use_id -> snapshot``. Each snapshot is a separate
    block whose ``content`` field was bound to the received value at
    capture time (a list content gets its own list), so no later rebinding
    or in-place list mutation on the live block can reach it. Empty/None
    for iterations with no executed calls; synthesized results (malformed
    calls, forced-answer ``not_run``) are never mutated by the guard or
    tripwire and need no snapshot."""


# Plugin registries (entry-point based, lazy discovery).
# object is used as the protocol to skip isinstance class-level validation —
# the Resolver/Transformer protocols define instance attributes, so checking
# the class itself yields false negatives. Correctness is enforced at build time.
_RESOLVERS: PluginRegistry = PluginRegistry("sr2.resolvers")
_TRANSFORMERS: PluginRegistry = PluginRegistry("sr2.transformers")
_TOOL_PROVIDERS: PluginRegistry = PluginRegistry("sr2.tool_providers")


def _build_resolver(config: ResolverConfig, deps: Dependencies) -> Any:
    return _RESOLVERS.get(config.type).build(config, deps)


def _build_transformer(config: TransformerConfig, deps: Dependencies) -> Any:
    return _TRANSFORMERS.get(config.type).build(config, deps)


def _build_tool_provider(config: ToolProviderConfig, deps: Dependencies) -> Any:
    return _TOOL_PROVIDERS.get(config.type).build(config, deps)


def reset_discovery() -> None:
    """Reset all plugin registry discovery state.

    Clears the cached entry-point results so the next call to ``get()`` or
    ``names()`` on any registry re-scans entry points.

    Primarily intended as a test hook to isolate tests that rely on
    entry-point discovery from one another or from the live environment.
    """
    _RESOLVERS.reset_discovery()
    _TRANSFORMERS.reset_discovery()
    _TOOL_PROVIDERS.reset_discovery()


def _build_layer(
    layer_config: LayerConfig,
    token_counter: TokenCounter,
    deps: Dependencies,
    bus: EventBus | None = None,
    provenance_store: "ProvenanceStore | None" = None,
) -> Layer:
    target = CompilationTarget(layer_config.target)

    position_str = layer_config.position or "append"
    position = PrefixStrategy() if position_str == "prefix" else AppendStrategy()

    resolvers = [_build_resolver(r, deps) for r in layer_config.resolvers]
    transformers = [_build_transformer(t, deps) for t in (layer_config.transformers or [])]
    tool_providers = [_build_tool_provider(tp, deps) for tp in (layer_config.tool_providers or [])]

    event_bus = bus if bus is not None else EventBus()

    return Layer(
        name=layer_config.name,
        target=target,
        position=position,
        token_budget=layer_config.token_budget,
        token_threshold_pct=layer_config.token_threshold_pct,
        resolvers=resolvers,
        transformers=transformers,
        tool_providers=tool_providers,
        token_counter=token_counter,
        event_bus=event_bus,
        provenance_store=provenance_store,
        degradation_category=layer_config.degradation_category,
        priority=layer_config.priority,
        condition=layer_config.condition,
        run_context_provider=deps.run_context_provider,
    )


class _RepeatGuard:
    """sr2-122: per-turn state of the consecutive repeat guard (spec spc-959 FR 7-17).

    Numbers the executed tool calls of one turn from 1 in assistant order
    (FR 7; malformed calls never reach ``observe``), compares each executed
    call to the previous executed call, and decides note / warning / stop.
    An instance is created per ``turn()`` call (FR 16).

    Comparison is exact: same tool name and same arguments serialized as
    JSON with sorted keys (FR 8). The same-result test is same content and
    same ``is_error`` against the previous call's *real* result, never the
    note that replaced it (FR 10, 15).
    """

    def __init__(self, config: RepeatGuardConfig) -> None:
        self._config = config
        self.call_count = 0
        """Executed calls observed so far this turn (malformed calls excluded)."""

        self._prev_key: tuple[str, str] | None = None
        """(tool name, sorted-key JSON arguments) of the previous executed call."""

        self._prev_result: tuple[Any, bool] | None = None
        """Real (content, is_error) of the previous executed call (FR 15)."""

        self.first_call = 0
        """Number of the first call of the current same-result chain."""

        self.run_start = 0
        """Number of the first call of the current identical-call run (FR 13)."""

        self.identical_calls = 0
        """Consecutive identical calls including the first of the run (FR 13)."""

        self.same_result_repeats = 0
        """Repeats within the run whose result matched the previous call's."""

    def observe(self, block: ToolUseBlock, result: ToolResultBlock) -> dict | None:
        """Number one executed call and classify it.

        Returns the ``repeat_guard`` meta for an emitted action (spec
        spc-959 FR 17) with ``action`` ``"note"`` or ``"stop"``, and mutates
        ``result.content`` to the note (plus warning) in that case. Returns
        ``None`` when the real result passes through untouched.

        Two counts run over the executed calls (case table, confirmed
        2026-10-19): the identical-call run (``run_start`` /
        ``identical_calls``) breaks only on a non-identical call and counts
        whatever the results (FR 13, AC5-r2); the same-result chain
        (``first_call`` / ``same_result_repeats``) breaks when a repeat's
        result differs, so a note always names the first call that returned
        that result (AC5-r1).
        """
        self.call_count += 1
        key = (block.name, json.dumps(block.input, sort_keys=True))
        identical = key == self._prev_key
        same_result = identical and (result.content, result.is_error) == self._prev_result
        # FR 15: keep the REAL result for the next comparison, before the
        # content below is possibly replaced by the note.
        self._prev_key = key
        self._prev_result = (result.content, result.is_error)

        if not identical:
            # FR 14: not identical to the previous executed call — reset both
            # counts; this call starts both the run and the same-result chain.
            self.run_start = self.call_count
            self.identical_calls = 1
            self.first_call = self.call_count
            self.same_result_repeats = 0
            return None

        self.identical_calls += 1
        if same_result:
            self.same_result_repeats += 1
        else:
            # FR 12: identical call, different result — the real result
            # passes; the same-result chain restarts at this call while the
            # identical-call run continues.
            self.same_result_repeats = 0
            self.first_call = self.call_count

        stop = self.same_result_repeats > self._config.notes_before_stop
        stop = stop or self.identical_calls >= self._config.max_identical_calls

        # FR 10: the note names the first call of the same-result chain; the
        # warning belongs to the repeat whose count equals notes_before_stop.
        note = self._config.note.format(
            first_call=self.first_call, repeat=self.same_result_repeats
        )
        if same_result and self.same_result_repeats == self._config.notes_before_stop:
            note += self._config.warning.format(repeat=self.same_result_repeats)

        if not stop:
            if not same_result:
                return None
            result.content = note
            return self._meta("note")

        # FR 11 / 13: the stop. The triggering call's result is the note —
        # except a max_identical_calls stop whose result differs from the
        # previous call's, which passes its real result (FR 13 as amended
        # 2026-10-20, sr2-123).
        if not (stop and not same_result):
            result.content = note
        return self._meta("stop")

    def _meta(self, action: str) -> dict:
        """The repeat_guard event meta (spec spc-959 FR 17)."""
        return {
            "call": self.call_count,
            "first_call": self.first_call,
            "identical_calls": self.identical_calls,
            "same_result_repeats": self.same_result_repeats,
            "action": action,
        }


class _TurnArchivist:
    """sr2-93 (spec FR3/AC2, FR5): appends the SR2-visible turn sequence to
    the provenance store as it happens.

    One Entry per payload item, written in SR2-visible occurrence order:
    user input → ``Message(role="user")``; each assistant iteration with
    SR2-visible text and the final assistant output → ``Message(role=
    "assistant")``; each ToolUseBlock / ToolResultBlock → the block itself,
    verbatim (upstream truncation markers included — SR2 archives the
    payload it received, never claimed raw data). Control events (retry,
    finish_reason, iteration_complete, repeat_guard telemetry) are not
    payloads and are never archived (spec R1).

    Causal shape (amendment-fixed): ``layer == "turn_archive"``, session
    id, ``meta["turn_seq"]`` (engine turn) and monotonic per-turn
    ``meta["seq"]`` (append order, the durable ordering key), lifecycle
    ARCHIVE, non-empty ``scope.owner_id``, origin ``("resolver",
    "turn_archivist")`` genesis for the turn's first entry and
    ``("transformer", "turn_archivist")`` afterwards. Each entry's sources
    are the previously archived entry id for this session — real stored ids
    only, written in order so every referenced id exists when it is
    referenced (FR5; lineage from any archived entry walks back to the
    user input).

    Writes are unconditional (FR3): they never alter compiled context, so
    continuity-disabled behavior is unchanged. A failed store write is
    logged and swallowed — losing the archive must never crash a turn.
    """

    def __init__(self, store: ProvenanceStore, session_id: str, author: str = "") -> None:
        self._store = store
        self._session_id = session_id
        self._author = author
        self.can_write = True
        self.turn_seq = -1
        self._seq = 0
        self._prev_id: str | None = None
        """Id of the most recently archived entry for this session, or None
        before the first write (the genesis entry must then be
        resolver-origin with empty sources)."""
        self.last_position: tuple[int, int] | None = None
        """(turn_seq, seq) of the most recently archived entry, or None."""
        self.on_write: Callable[[str], None] | None = None
        """Optional hook invoked with each stored entry's id."""
        self.detach_hook: Callable[[Any], None] | None = None
        """Optional SR2 hook that detaches anything sharing this block.

        Called with each block just before it is stamped with its archive
        position, so a holder that would persist the block can swap in a copy
        and keep resolver bookkeeping out of the stored payload.
        """

    async def archive(
        self,
        content,
        reason: ContextReason,
        authority: ContextAuthority,
        *,
        author: str | None = None,
        require_write: bool = False,
    ) -> str | None:
        """Append one SR2-visible payload item, stamped with turn/seq order.

        ``meta["author"]`` (FR 1) is ``author`` when given (``"user"``
        for user input) else this archivist's agent name. Returns the stored
        entry's id, or None when a best-effort write failed. Only explicit
        imports can require the write to succeed.
        """
        if not self.can_write:
            # The load failure was logged. Never guess a position or source.
            return None
        genesis = self._prev_id is None
        # The store holds copies: the caller's blocks are stamped with
        # their archive position after the write (FR 7), and that stamp is
        # resolver bookkeeping, not archive payload.
        stored = (
            Message(
                role=content.role,
                content=[b.model_copy(deep=True) for b in content.content],
            )
            if isinstance(content, Message)
            else content.model_copy(deep=True)
        )
        entry = Entry(
            id=str(ULID()),
            content=stored,
            sources=() if genesis else (self._prev_id,),
            origin=EntryOrigin(
                kind="resolver" if genesis else "transformer",
                name="turn_archivist",
            ),
            layer=TURN_ARCHIVE_LAYER,
            session_id=self._session_id,
            created_at=datetime.now(tz=timezone.utc),
            reason=reason,
            authority=authority,
            lifecycle=ContextLifecycle.ARCHIVE,
            # Non-empty owner: the SR2 session is the archive's owner scope.
            scope=ContextScope(owner_id=self._session_id),
            meta={
                "turn_seq": self.turn_seq,
                "seq": self._seq,
                "author": self._author if author is None else author,
            },
        )
        try:
            await self._store.write(entry)
        except Exception:
            logger.exception(
                "turn archive write failed (session=%s turn=%s seq=%s)",
                self._session_id,
                self.turn_seq,
                self._seq,
            )
            if require_write:
                raise
            return None
        self._prev_id = entry.id
        self.last_position = (self.turn_seq, self._seq)
        self._seq += 1
        # FR 7: stamp the caller's blocks with their
        # exact archive position. Live history shares these objects, so a
        # later summarize can map each message to its position without a
        # rebuild.
        blocks = (
            list(content.content)
            if isinstance(content, Message)
            else [content]
        )
        # FR 7: stamp the caller's blocks with their exact archive position.
        # Live history shares these objects, so a later summarize can map each
        # message to its position without a rebuild.
        #
        # First hand every holder that would persist the block a detached copy
        # (sr2-196): a pipeline layer keeps the caller's object as the payload
        # of the entry it buffers (``Layer._synthesize_entries``,
        # ``content=item``) and the session resolver's Message holds that same
        # object, so an in-place stamp reaches a persisted entry — resolver
        # bookkeeping, never payload. Replacing the holders before the stamp is
        # what closes the window in which the shared object would otherwise be
        # written with the key on it.
        for block in blocks:
            if self.detach_hook is not None:
                self.detach_hook(block)
            block.meta["history_pos"] = list(self.last_position)
        if self.on_write is not None:
            self.on_write(entry.id)
        return entry.id

    async def archive_text(self, text: str, *, author: str | None = None) -> str | None:
        """Archive an assistant iteration/final text as a Message.

        An iteration with no SR2-visible text has no text payload to record
        and contributes nothing (archive = what SR2 saw).
        """
        if not text:
            return None
        return await self.archive(
            Message(role="assistant", content=[TextBlock(text=text)]),
            ContextReason.ASSISTANT_OUTPUT,
            ContextAuthority.AGENT_TENTATIVE,
            author=author,
        )


class SR2:
    """Top-level orchestrator: turns a PipelineConfig into a streaming turn loop."""

    def __init__(
        self,
        pipeline_config: PipelineConfig,
        llm: "LLMCallable | dict[str, LLMCallable]",
        token_counter: TokenCounter,
        session_id: str | None = None,
        agent_name: str = "",
        provenance_store: ProvenanceStore | None = None,
        continuity_consolidator: Any | None = None,
        continuity_store: "ContinuityStore | None" = None,
        tracer: "Tracer | None" = None,
        memory_store: "MemoryStore | None" = None,
        memory_extractor: "MemoryExtractor | None" = None,
        tool_executor: "ToolExecutor | None" = None,
        active_frame_provider: Callable[[str], str | None] | None = None,
        run_context_provider: Callable[[], dict[str, str] | None] | None = None,
        skill_catalog_provider: Callable[[], list[tuple[str, str]]] | None = None,
        tool_source: "ToolSource | None" = None,
        on_turn_load: Callable[[LoadResult], None] | None = None,
    ) -> None:
        # Normalise: bare LLMCallable → single-entry dict under "default".
        # Dict form: no "default" key requirement — callers may use any key names.
        if isinstance(llm, dict):
            llm_dict: dict[str, LLMCallable] = llm
        else:
            llm_dict = {"default": llm}  # type: ignore[assignment]

        if not llm_dict:
            raise ValueError("llm must not be empty")

        # Driver: explicit "default" key takes precedence; otherwise use first value.
        self._llm = llm_dict.get("default") or next(iter(llm_dict.values()))
        self._token_counter = token_counter
        self._tracer = tracer
        self._tool_executor: ToolExecutor | None = tool_executor
        self._max_tool_iterations = pipeline_config.max_tool_iterations
        self._max_parallel_tools = pipeline_config.max_parallel_tools
        self._replay_reasoning = pipeline_config.replay_reasoning
        # sr2-121: forced final answer at the tool-iteration limit.
        self._final_answer: FinalAnswerConfig = pipeline_config.final_answer
        # sr2-122: consecutive repeat guard (state itself is per turn, FR 16).
        self._repeat_guard: RepeatGuardConfig = pipeline_config.repeat_guard
        # spc-1062: same-failure tripwire (state itself is per turn).
        self._tripwire: TripwireConfig = pipeline_config.tripwire
        # FR 1: record the author even when a later reader has no agent name.
        self._agent_name = agent_name
        self._history = pipeline_config.history
        self.session_id = session_id if session_id is not None else str(ULID())
        self._circuit_breaker = CircuitBreaker(
            failure_threshold=pipeline_config.circuit_breaker_failure_threshold,
            recovery_timeout=pipeline_config.circuit_breaker_recovery_timeout,
        )
        self._llm_timeout_seconds = pipeline_config.llm_timeout_seconds
        self._pp_task: asyncio.Task[None] | None = None

        deps = Dependencies(
            llm=llm_dict,
            memory_store=memory_store,
            memory_extractor=memory_extractor,
            session_id=self.session_id,
            active_frame_provider=active_frame_provider,
            run_context_provider=run_context_provider,
            skill_catalog_provider=skill_catalog_provider,
            tool_source=tool_source,
            continuity_consolidator=continuity_consolidator,
            continuity_store=continuity_store,
        )
        self._episode_transformers = [
            _TRANSFORMERS.get(config.type).build(config, deps, token_counter)
            for config in pipeline_config.transformers
            if config.type == "episode_boundary"
        ]
        # sr2-96 (FR10, FR14): the post-process consolidation seam. Both
        # parts are opt-in; when either is absent post_process stays the
        # MVP no-op.
        self._continuity_consolidator = deps.continuity_consolidator
        self._continuity_store = deps.continuity_store
        self._active_frame_provider = deps.active_frame_provider

        # Resolve shared infrastructure before building layers so layers receive
        # the real bus and provenance store — not throwaway placeholders.
        shared_bus = EventBus()
        for transformer in self._episode_transformers:
            for event_name in {
                subscription.event_name
                for subscription in transformer.subscriptions
            }:
                shared_bus.subscribe(event_name, transformer.observe)
        resolved_provenance_store: ProvenanceStore = (
            provenance_store if provenance_store is not None else InMemoryProvenanceStore()
        )

        layers = [
            _build_layer(lc, token_counter, deps, bus=shared_bus, provenance_store=resolved_provenance_store)
            for lc in pipeline_config.layers
        ]

        # sr2-93 (FR3/AC2): append the SR2-visible turn sequence to the same
        # store the layers write to.
        self._turn_archivist = _TurnArchivist(
            resolved_provenance_store, self.session_id, author=self._agent_name
        )
        self._turn_open = False

        # FR 2: conversation load state. ``_loaded_head``
        # is the conversation-head id this instance last loaded or wrote;
        # its own appends move it forward so they never trigger a rebuild.
        self._loaded = False
        self._loaded_head: str | None = None
        self._interrupted = False
        self._on_turn_load = on_turn_load
        self._load_records: list[dict] = []
        """Rebuild events for the session log (reason, checkpoint, count)."""
        self._conversation_fallback: list[Message] = []
        """conversation() when no session resolver is configured."""
        self._turn_archivist.on_write = self._note_own_write
        # sr2-196: lets the archivist move every persisting holder onto a copy
        # of a block before it is stamped.
        self._turn_archivist.detach_hook = self._detach_persisted_payload

        # FR5: Build the degradation ladder from config (or None if absent)
        ladder = None
        if pipeline_config.degradation is not None:
            from sr2.degradation.ladder import DegradationLadder

            ladder = DegradationLadder.from_config(pipeline_config.degradation)

        self._engine = PipelineEngine(
            layers=layers,
            token_counter=token_counter,
            provenance_store=resolved_provenance_store,
            token_budget=pipeline_config.token_budget,
            tracer=tracer,
            bus=shared_bus,
            ladder=ladder,
            # sr2-158: origin-aware active-frame provider (the same
            # Dependencies plumbing _stamp_block uses) — the engine resolves
            # it once per turn and stamps pipeline-layer entries.
            session_frame_provider=deps.active_frame_provider,
        )

        self._install_checkpoint_sinks()
        self._install_reasoning_retention()
        self._install_history_mirror()

    def _install_reasoning_retention(self) -> None:
        """Point reasoning_retention transformers at the session resolvers.

        A layer's content is rebuilt from the session resolvers every turn,
        so a post-turn reasoning transform persists only by rewriting the
        resolvers' in-memory history. The transformer rewrites it in place
        on its ``turn_end`` firing; the sink hands it the resolver list —
        the same seam ``_install_checkpoint_sinks`` uses for summarize.
        """
        from sr2.pipeline.resolvers.session import SessionResolver
        from sr2.pipeline.transformers.reasoning_retention import (
            ReasoningRetentionTransformer,
        )

        for layer in self._engine.layers:
            resolvers = [
                r for r in layer.resolvers if isinstance(r, SessionResolver)
            ]
            if not resolvers:
                continue
            for transformer in layer.transformers:
                if isinstance(transformer, ReasoningRetentionTransformer):
                    transformer._history_sink = lambda r=resolvers: r

    def _install_history_mirror(self) -> None:
        """Mirror turn events into ``_conversation_fallback`` (FR 1).

        A ``SessionResolver`` accumulates the same events inside its own
        history; when the pipeline has none, ``conversation()`` reads the
        fallback — the mirror keeps it the live conversation so it reports
        post-turn truth in either pipeline shape.
        """
        bus = self._engine.bus

        def _mirror(event) -> None:
            if self._session_resolvers():
                return
            data = event.data
            if event.name == "user_input":
                if data:
                    self._conversation_fallback.append(
                        Message(role="user", content=list(data))
                    )
            elif event.name in (
                "assistant_response",
                "assistant_iteration_response",
            ):
                if data is not None:
                    self._conversation_fallback.append(
                        Message(role="assistant", content=list(data.content))
                    )
            elif event.name == "tool_result_received":
                if data:
                    self._conversation_fallback.append(
                        Message(role="user", content=list(data))
                    )

        for name in (
            "user_input",
            "assistant_response",
            "assistant_iteration_response",
            "tool_result_received",
        ):
            bus.subscribe(name, _mirror)

    def _note_own_write(self, entry_id: str) -> None:
        """Advance the loaded head past our own archive appends."""
        if self._loaded:
            self._loaded_head = entry_id

    def _install_checkpoint_sinks(self) -> None:
        """Wire checkpoint writes into summarize transformers on session layers.

        FR 7: a summarize firing on a layer holding a session
        resolver appends a ``conversation_checkpoint`` and shrinks that
        resolver's in-memory history to the checkpoint plus the kept tail.
        The sink is installed here — the one place holding the store, the
        agent's name and the archivist's archive position.
        """
        from sr2.pipeline.resolvers.session import SessionResolver
        from sr2.pipeline.transformers.summarization import SummarizationTransformer

        self._session_summarizers: list[SummarizationTransformer] = []
        for layer in self._engine.layers:
            resolvers = [
                r for r in layer.resolvers if isinstance(r, SessionResolver)
            ]
            if not resolvers:
                continue
            for transformer in layer.transformers:
                if isinstance(transformer, SummarizationTransformer):
                    self._session_summarizers.append(transformer)
                    transformer._checkpoint_sink = self._make_checkpoint_sink(
                        resolvers
                    )

    # ------------------------------------------------------------------
    # Block stamping
    # ------------------------------------------------------------------

    def _stamp_history_pos(self, content) -> None:
        """Stamp the resolver-visible TextBlocks with the position of the
        most recent archive write.

        ``archive_text`` re-wraps text into a new block, so the block the
        session resolver keeps is not the object the archive holds —
        stamping it here gives live history the same ``history_pos``
        metadata a rebuilt history carries (FR 7). Tool blocks take their
        positions from their own archive writes.

        (sr2-196): a pipeline layer keeps the caller's object as the payload
        of the entry it buffers, so the stamp must not reach it.
        """
        pos = self._turn_archivist.last_position
        if pos is None:
            return
        for block in content or []:
            if isinstance(block, TextBlock):
                self._detach_persisted_payload(block)
                block.meta["history_pos"] = list(pos)

    def _detach_persisted_payload(self, block) -> None:
        """Move every persisting holder off *block* before it is stamped.

        Called directly before *block* receives its ``history_pos`` stamp. A
        pipeline layer keeps the caller's object as the payload of the entry
        it buffers (``Layer._synthesize_entries``, ``content=item``) and the
        in-memory store keeps written entries reachable by reference, so an
        in-place stamp would otherwise reach a persisted payload — resolver
        bookkeeping must never enter the payload. Every persisting holder
        swaps in a deep copy for the slot holding *block*; the live
        conversation lists keep the original, so a later summarize still maps
        messages to their archive positions (FR 7).
        """
        for entry in self._persisting_entries():
            if self._payload_shares(entry.content, block):
                object.__setattr__(
                    entry, "content", entry.content.model_copy(deep=True)
                )
        for layer in self._engine.layers:
            items = getattr(layer, "_content", None)
            if not isinstance(items, list):
                continue
            for index, item in enumerate(items):
                if item is block or self._payload_shares(item, block):
                    items[index] = item.model_copy(deep=True)

    def _purge_history_pos_from_persisted(self) -> None:
        """Backstop for stamps that outran the detach (sr2-196).

        A layer fire can synthesize an entry from live objects that were
        stamped before this pass ran. Once a turn's fires have completed,
        hand every persisting holder whose payload carries ``history_pos`` a
        copy with the key dropped: the store only ever exposes clean
        payloads, while the live conversation keeps its positions (FR 7).
        """
        for entry in self._persisting_entries():
            if self._payload_stamped(entry.content):
                object.__setattr__(
                    entry, "content", self._stripped_payload(entry.content)
                )

    def _persisting_entries(self) -> list:
        """Entries this instance persists or has persisted, still mutable.

        The layers' buffered writes plus — for the in-memory store, which
        keeps the entry objects themselves — the entries it holds for this
        session. Other stores serialize at write time and hold nothing
        mutable; their writes carry whatever the payload held when they
        serialized, which the detach above keeps clean.
        """
        entries: list = []
        for layer in self._engine.layers:
            entries.extend(getattr(layer, "_pending_writes", ()))
        held = getattr(self.provenance_store, "_store", None)
        if isinstance(held, dict):
            entries.extend(
                entry
                for entry in held.values()
                if isinstance(entry, Entry)
                and entry.session_id == self.session_id
            )
        return entries

    @staticmethod
    def _payload_blocks(content) -> list:
        """The block items carried by an entry payload, in any payload shape."""
        if isinstance(content, Message):
            return list(content.content)
        if isinstance(content, list):
            return list(content)
        return [content]

    @classmethod
    def _payload_shares(cls, content, block) -> bool:
        return any(item is block for item in cls._payload_blocks(content))

    @classmethod
    def _payload_stamped(cls, content) -> bool:
        return any(
            "history_pos" in getattr(block, "meta", {})
            for block in cls._payload_blocks(content)
        )

    @classmethod
    def _stripped_payload(cls, content):
        payload = (
            [b.model_copy(deep=True) for b in content]
            if isinstance(content, list)
            else content.model_copy(deep=True)
        )
        for block in cls._payload_blocks(payload):
            meta = getattr(block, "meta", None)
            if meta is not None and "history_pos" in meta:
                meta.pop("history_pos")
        return payload

    def _stamp_block(self, block: Any, origin: str | None = None) -> None:
        """Stamp ``meta["frame"]`` on *block* when an active-frame provider is set.

        The *origin* parameter identifies the transport/source of the current
        turn.  The provider uses it to resolve the correct frame
        (work-frame if open on that origin, else ambient frame).
        """
        if self._active_frame_provider is None:
            return
        frame = self._active_frame_provider(origin or "")
        if frame is not None:
            block.meta["frame"] = frame

    # ------------------------------------------------------------------
    # Public inspection helpers
    # ------------------------------------------------------------------

    @property
    def provenance_store(self) -> "ProvenanceStore":
        """Expose the active provenance store for testing and inspection."""
        return self._engine.provenance_store

    @property
    def bus(self) -> "EventBus":
        """Expose the shared event bus for tool-level event emission."""
        return self._engine.bus

    # ------------------------------------------------------------------
    # Conversation history
    # ------------------------------------------------------------------

    @staticmethod
    def _is_int(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    def _session_resolvers(self) -> list:
        """The SessionResolver instances this pipeline compiles history from."""
        from sr2.pipeline.resolvers.session import SessionResolver

        return [
            resolver
            for layer in self._engine.layers
            for resolver in layer.resolvers
            if isinstance(resolver, SessionResolver)
        ]

    def _loaded_history(self) -> list[Message]:
        resolvers = self._session_resolvers()
        return resolvers[0].history if resolvers else self._conversation_fallback

    def conversation(self) -> list[Message]:
        """A copy of the rendered conversation as currently loaded (FR 10)."""
        return [m.model_copy(deep=True) for m in self._loaded_history()]

    def _current_load(self) -> LoadResult:
        """Own writes advance the head without rebuilding the loaded history."""
        return LoadResult(len(self._loaded_history()), self._interrupted, failed=False)

    def drain_load_records(self) -> list[dict]:
        """Pop the rebuild events recorded since the last drain (observability NFR)."""
        records, self._load_records = self._load_records, []
        return records

    def _invalidate_history(self) -> None:
        """A missed rewind can invalidate everything, including a checkpoint."""
        self._loaded = False
        self._loaded_head = None
        self._interrupted = False
        self._engine.seed([])
        self._conversation_fallback = []
        for transformer in self._session_summarizers:
            transformer.reset_retry()
        self._turn_archivist.can_write = False
        self._turn_archivist.last_position = None
        self._turn_archivist._prev_id = None
        self._turn_archivist._seq = 0

    async def _recover_numbering(self) -> None:
        """A metadata-only read can authorize appends, never a cache hit."""
        verify_outage_write = not self._loaded and self._turn_archivist.last_position is not None
        if not verify_outage_write:
            self._invalidate_history()
        try:
            index = await self.provenance_store.conversation_index(self.session_id)
            archive = self._ordered_archive(index)
        except Exception:
            self._invalidate_history()
            logger.exception("archive numbering unavailable (session=%s)", self.session_id)
            return
        # During a continuous outage only keep turns written since it began,
        # and only if no append, checkpoint or rewind followed our last write.
        if verify_outage_write and (
            not index or index[-1].id != self._turn_archivist._prev_id
        ):
            self._invalidate_history()
        if not archive:
            self._engine.seed_turn_seq(-1)
        self._continue_from(archive)

    async def load(self) -> LoadResult:
        """Freshness check plus conditional rebuild (FR 2, FR 10).

        One ``conversation_head`` read per call; a full session read happens
        only when the head differs from the one this instance last loaded or
        wrote. A failed read runs on with empty history and reports
        ``failed=True``. ``history.restore: false`` renders nothing back but
        still seats turn numbering off the archive once (FR 11).
        """
        if not self._history.restore:
            if not self._loaded and self.provenance_store is not None:
                # Renders nothing back (FR 11) — but archive writes and
                # turn numbering continue, so seat the engine at the
                # highest archived turn once.
                try:
                    await self._seat_turn_numbering()
                except Exception:
                    logger.warning(
                        "turn-numbering seat read failed (session=%s)",
                        self.session_id,
                    )
                    await self._recover_numbering()
            self._loaded = self._turn_archivist.can_write
            return self._current_load()
        if self.provenance_store is None:
            # A missing store leaves only local turns, with no archive writes.
            if self._turn_archivist.can_write:
                logger.warning(
                    "conversation load: no provenance store (session=%s)",
                    self.session_id,
                )
                self._invalidate_history()
            return LoadResult(0, interrupted=False, failed=True)
        try:
            head = await self.provenance_store.conversation_head(self.session_id)
            if self._loaded and head == self._loaded_head:
                return self._current_load()
            if head is None:
                # Nothing in the store: nothing to rebuild — keep whatever
                # the resolvers already hold (a manually seeded history is
                # untouched by an empty first load).
                self._turn_archivist.can_write = True
                self._loaded = True
                self._loaded_head = None
                return self._current_load()
            reason = "first_load" if not self._loaded else "head_changed"
            result = await self._rebuild(reason)
            self._loaded = True
            self._loaded_head = head
            return result
        except Exception:
            logger.exception(
                "conversation load failed (session=%s)", self.session_id
            )
            await self._recover_numbering()
            return LoadResult(0, interrupted=False, failed=True)

    async def reset(self) -> None:
        """Drop every turn: append a ``session_rewind`` entry and rebuild (FR 8)."""
        await self.load()
        if not self._turn_archivist.can_write:
            raise RuntimeError("Cannot reset without verified archive numbering")
        through = self._engine.turn_seq
        entry = self._rewind_entry(-1, through)
        await self._write_rewind(entry)

    async def retract_last_turn(self) -> list | None:
        """Drop the newest turn and return its user input blocks (FR 8).

        Returns ``None`` when the conversation has no turn. Image blocks are
        included in the returned blocks.
        """
        if (await self.load()).failed or not self._turn_archivist.can_write:
            return None
        try:
            entries = await self.provenance_store.get_session(self.session_id)
            rewound = self._rewind_ranges(entries)
        except Exception:
            self._invalidate_history()
            raise
        turns = sorted(
            {
                entry.meta["turn_seq"]
                for entry in entries
                if entry.layer == TURN_ARCHIVE_LAYER
                and self._is_int(entry.meta.get("turn_seq"))
                and not self._is_rewound(entry.meta["turn_seq"], rewound)
            }
        )
        if not turns:
            return None
        newest = turns[-1]
        user_blocks: list = []
        for entry in entries:
            if (
                entry.layer == TURN_ARCHIVE_LAYER
                and entry.meta.get("turn_seq") == newest
                and isinstance(entry.content, Message)
                and entry.content.role == "user"
            ):
                # Retry stamps new archive positions. Detach nested metadata
                # so the original in-memory entries stay immutable.
                user_blocks.extend(b.model_copy(deep=True) for b in entry.content.content)
        entry = self._rewind_entry(newest - 1, newest)
        await self._write_rewind(entry)
        return user_blocks or None

    async def import_history(
        self, messages: list[Message], *, require_write: bool = False
    ) -> None:
        """Append messages to an empty conversation as one imported turn (FR 9).

        Assistant-role messages are authored by this agent, user-role
        messages ``"user"``. Raises :class:`ConversationNotEmptyError`
        and writes nothing whenever the conversation already has a head,
        including one whose turns are all rewound. A caller about to switch
        to a new conversation can require successful archive writes first.
        """
        head = await self.provenance_store.conversation_head(self.session_id)
        if head is not None:
            raise ConversationNotEmptyError(
                f"conversation {self.session_id!r} already has entries"
            )
        self._turn_archivist.can_write = True
        turn_seq = self._engine.turn_seq + 1
        self._turn_archivist.turn_seq = turn_seq
        self._engine.seed_turn_seq(turn_seq)
        seeded = [m.model_copy(deep=True) for m in messages]
        for message in seeded:
            if message.role == "user":
                await self._turn_archivist.archive(
                    message,
                    ContextReason.USER_INPUT,
                    ContextAuthority.USER,
                    author="user",
                    require_write=require_write,
                )
            else:
                await self._turn_archivist.archive(
                    message,
                    ContextReason.ASSISTANT_OUTPUT,
                    ContextAuthority.AGENT_TENTATIVE,
                    require_write=require_write,
                )
        self._loaded = True
        self._loaded_head = self._turn_archivist._prev_id
        self._interrupted = False
        self._engine.seed(seeded)
        self._conversation_fallback = seeded

    def _rewind_entry(self, keep_through: int, through: int) -> Entry:
        """A ``session_rewind`` entry in the ``write_rewind`` shape (FR 8)."""
        return Entry(
            id=str(ULID()),
            content=TextBlock(text="reset" if keep_through == -1 else "retry"),
            sources=(),
            origin=EntryOrigin(kind="resolver", name="session_rewind"),
            layer=SESSION_REWIND_LAYER,
            session_id=self.session_id,
            created_at=datetime.now(tz=timezone.utc),
            reason=ContextReason.USER_INPUT,
            authority=ContextAuthority.USER,
            lifecycle=ContextLifecycle.ARCHIVE,
            scope=ContextScope(owner_id=self.session_id),
            meta={
                "keep_through_turn_seq": keep_through,
                "through_turn_seq": through,
                "author": self._agent_name,
            },
        )

    async def _write_rewind(self, entry: Entry) -> None:
        # A failed or cancelled rewind must leave no cached pre-rewind text.
        self._invalidate_history()
        try:
            await self.provenance_store.write(entry)
        except Exception:
            logger.exception(
                "session rewind write failed (session=%s)", self.session_id
            )
            # Unlike normal turn appends this write is the requested operation.
            raise
        await self._rebuild("head_changed")
        self._loaded = True
        self._loaded_head = entry.id

    @staticmethod
    def _rewind_ranges(entries: list[Entry]) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        for entry in entries:
            if entry.layer != SESSION_REWIND_LAYER:
                continue
            keep = entry.meta.get("keep_through_turn_seq")
            through = entry.meta.get("through_turn_seq")
            if not (SR2._is_int(keep) and SR2._is_int(through) and -1 <= keep <= through):
                raise ValueError("Invalid archive rewind bounds")
            ranges.append((keep, through))
        return ranges

    @staticmethod
    def _is_rewound(turn_seq: int, ranges: list[tuple[int, int]]) -> bool:
        return any(keep < turn_seq <= through for keep, through in ranges)

    def _select_checkpoint(self, entries: list[Entry]) -> Entry | None:
        """Pick furthest valid coverage. Reverse append order resolves ties."""
        best = None
        earliest_drop = None
        for entry in reversed(entries):
            if entry.layer == SESSION_REWIND_LAYER:
                keep = entry.meta.get("keep_through_turn_seq")
                through = entry.meta.get("through_turn_seq")
                if self._is_int(keep) and self._is_int(through) and keep < through:
                    if earliest_drop is None or keep + 1 < earliest_drop:
                        earliest_drop = keep + 1
                continue
            if entry.layer != CONVERSATION_CHECKPOINT_LAYER:
                continue
            covers = entry.meta.get("covers_through")
            if not (
                isinstance(entry.content, TextBlock)
                and isinstance(covers, (list, tuple))
                and len(covers) == 2
                and all(self._is_int(v) for v in covers)
            ):
                continue
            if earliest_drop is not None and earliest_drop <= covers[0]:
                continue
            if best is None or tuple(covers) > tuple(best.meta["covers_through"]):
                best = entry
        return best

    def _ordered_archive(self, entries: list[_ArchiveRow]) -> list[_ArchiveRow]:
        """Validate the full archive before rendering any of it.

        Legacy rows without a sequence follow the numbered rows of their
        turn in append order. Assign positions on copies for checkpointing.
        """
        archive = []
        unnumbered = []
        for entry in entries:
            if entry.layer != TURN_ARCHIVE_LAYER:
                continue
            turn = entry.meta.get("turn_seq")
            if not self._is_int(turn) or turn < 0:
                raise ValueError("Invalid archive turn_seq")
            seq = entry.meta.get("seq")
            if seq is None:
                unnumbered.append(entry)
            elif self._is_int(seq):
                archive.append(entry)
            else:
                raise ValueError("Invalid archive seq")
        if unnumbered:
            # Positions must remain stable when later turns are appended.
            next_seq = {}
            for entry in archive:
                turn = entry.meta["turn_seq"]
                next_seq[turn] = max(next_seq.get(turn, 0), entry.meta["seq"] + 1)
            for entry in unnumbered:
                turn = entry.meta["turn_seq"]
                seq = next_seq.get(turn, 0)
                archive.append(replace(entry, meta={**entry.meta, "seq": seq}))
                next_seq[turn] = seq + 1
        archive.sort(key=self._position)
        return archive

    def _continue_from(self, archive: Sequence[Entry | ConversationIndexEntry]) -> None:
        self._turn_archivist.can_write = True
        if archive:
            last = archive[-1]
            self._engine.seed_turn_seq(last.meta["turn_seq"])
            self._turn_archivist._prev_id = last.id
            self._turn_archivist._seq = max(
                self._turn_archivist._seq, last.meta["seq"] + 1
            )

    async def _seat_turn_numbering(self) -> None:
        """Seat the engine's turn numbering off the archive, rendering nothing.

        Used by ``history.restore: false`` loads (FR 11): the conversation is
        not rebuilt, but the next turn must number above the archived max.
        """
        entries = await self.provenance_store.get_session(self.session_id)
        self._continue_from(self._ordered_archive(entries))
        self._loaded_head = await self.provenance_store.conversation_head(
            self.session_id
        )

    async def _rebuild(self, reason: str) -> LoadResult:
        """Rebuild in-memory history from the store (FR 3, FR 4, FR 6).

        Reads the session once, renders the latest valid checkpoint plus the
        non-rewound ``turn_archive`` tail, and seeds the session resolvers.
        Writes nothing to the store.
        """
        entries = await self.provenance_store.get_session(self.session_id)
        archive = self._ordered_archive(entries)
        rendered, interrupted, checkpoint_id = self._render_conversation(entries, archive)
        self._continue_from(archive)
        self._engine.seed(rendered)
        self._conversation_fallback = [
            m.model_copy(deep=True) for m in rendered
        ]

        self._interrupted = interrupted
        self._load_records.append(
            {
                "reason": reason,
                "checkpoint": checkpoint_id,
                "messages": len(rendered),
            }
        )
        return self._current_load()

    def _render_conversation(
        self, entries: list[Entry], archive: list[Entry]
    ) -> tuple[list[Message], bool, str | None]:
        """Render stored entries into request-order messages (FR 3, 4, 6).

        Returns ``(messages, interrupted, checkpoint_id)``: the rendered
        history, whether the newest turn needed the interrupted marker, and
        the checkpoint entry used, if any.
        """
        ranges = self._rewind_ranges(entries)
        checkpoint = self._select_checkpoint(entries)
        archive = [
            e
            for e in archive
            if not self._is_rewound(e.meta["turn_seq"], ranges)
        ]
        messages: list[Message] = []
        if checkpoint is not None:
            covers = tuple(checkpoint.meta["covers_through"])
            prompt_pos = checkpoint.meta.get("prompt_position")
            if prompt_pos is not None:
                prompt = next(
                    (e for e in archive if list(self._position(e)) == prompt_pos), None
                )
                if prompt is not None and isinstance(prompt.content, Message):
                    messages.append(self._archive_copy(prompt))
            summary = checkpoint.content.model_copy(deep=True)
            summary.meta.update(checkpoint_id=checkpoint.id, history_pos=list(covers))
            messages.append(Message(role="user", content=[summary]))
            archive = [
                e for e in archive
                if self._position(e) > covers and list(self._position(e)) != prompt_pos
            ]

        turns: dict[int, list[Entry]] = {}
        for entry in archive:
            turns.setdefault(entry.meta["turn_seq"], []).append(entry)
        interrupted = False
        for turn in turns.values():
            rendered, interrupted = self._render_turn(turn)
            messages.extend(rendered)
        return messages, interrupted, checkpoint.id if checkpoint else None

    @staticmethod
    def _position(entry: Entry | ConversationIndexEntry) -> tuple[int, int]:
        return entry.meta["turn_seq"], entry.meta["seq"]

    def _archive_copy(self, entry: Entry):
        """Attach resolver bookkeeping only to a detached copy."""
        content = entry.content.model_copy(deep=True)
        for block in content.content if isinstance(content, Message) else [content]:
            block.meta["history_pos"] = list(self._position(entry))
        return content

    def _render_turn(self, turn: list[Entry]) -> tuple[list[Message], bool]:
        """Retain every native Message, rebuilding only the bare tool blocks."""
        use_ids = {e.content.id for e in turn if isinstance(e.content, ToolUseBlock)}
        result_ids = {
            e.content.tool_use_id for e in turn if isinstance(e.content, ToolResultBlock)
        }
        messages: list[Message] = []
        for entry in turn:
            content = self._archive_copy(entry)
            if isinstance(content, Message):
                messages.append(content)
            elif isinstance(content, ToolUseBlock) and content.id in result_ids:
                # Text (if any) and parallel calls form one assistant iteration.
                if not messages or messages[-1].role != "assistant":
                    messages.append(Message(role="assistant", content=[]))
                messages[-1].content.append(content)
            elif isinstance(content, ToolResultBlock) and content.tool_use_id in use_ids:
                # Only results from the same round share this user message.
                if not messages or not any(
                    isinstance(b, ToolResultBlock) for b in messages[-1].content
                ):
                    messages.append(Message(role="user", content=[]))
                messages[-1].content.append(content)

        last = turn[-1]
        closed = isinstance(last.content, Message) and last.content.role == "assistant"
        if not closed:
            marker = TextBlock(
                text=self._history.interrupted_marker,
                meta={"history_pos": list(self._position(last))},
            )
            messages.append(Message(role="assistant", content=[marker]))
        return messages, not closed

    def _make_checkpoint_sink(self, resolvers: list):
        """The callback a session-layer summarize fires after a real summary.

        Appends the ``conversation_checkpoint`` entry (FR 7) and reseeds the
        session resolvers so their in-memory history becomes the checkpoint
        plus the kept tail — later turns summarize again only once that
        combination crosses the threshold.
        """

        async def _sink(span: list, prompt: list, summary: TextBlock, new_content: list) -> None:
            if not self._loaded:
                # An outage turn alone cannot summarize the missing prefix.
                return
            pos = self._last_history_pos(span)
            if pos is None:
                return
            prompt_pos = self._last_history_pos(prompt)
            # A later append can cover less or be invalid after a rewind.
            # Link to the summary actually consumed by the model.
            previous = next((
                block.meta["checkpoint_id"]
                for item in span if isinstance(item, Message)
                for block in item.content if "checkpoint_id" in block.meta
            ), None)
            entry = Entry(
                id=str(ULID()),
                content=TextBlock(text=summary.text),
                sources=(),
                origin=EntryOrigin(kind="resolver", name="conversation_checkpoint"),
                layer=CONVERSATION_CHECKPOINT_LAYER,
                session_id=self.session_id,
                created_at=datetime.now(tz=timezone.utc),
                reason=ContextReason.TRANSFORMATION,
                authority=ContextAuthority.DERIVED,
                lifecycle=ContextLifecycle.ARCHIVE,
                scope=ContextScope(owner_id=self.session_id),
                meta={
                    "covers_through": list(pos),
                    "prompt_position": list(prompt_pos) if prompt_pos is not None else None,
                    "based_on": previous,
                    "author": self._agent_name,
                },
            )
            try:
                await self.provenance_store.write(entry)
            except Exception:
                logger.exception(
                    "conversation checkpoint write failed (session=%s)",
                    self.session_id,
                )
                return
            self._loaded_head = entry.id
            summary.meta.update(checkpoint_id=entry.id, history_pos=list(pos))
            # sr2-196: the stamped summary may already ride in a persisted
            # summarization payload — strip it out of persisting holders.
            self._purge_history_pos_from_persisted()
            messages = [m for m in new_content if isinstance(m, Message)]
            for resolver in resolvers:
                resolver.seed(messages)
            self._conversation_fallback = [
                m.model_copy(deep=True) for m in messages
            ]

        return _sink

    def _last_history_pos(self, span: list) -> tuple[int, int] | None:
        """The archive position absorbed by a summarized span (FR 7).

        Every resolver-visible block — rebuilt or appended by a live
        turn — carries ``meta["history_pos"]`` with the entry it came
        from, so the position of the LAST message in the span is the
        answer. Never substitute the archive tail for a missing position:
        it may belong to an unabsorbed question.
        """
        pos: tuple[int, int] | None = None
        for item in span:
            for block in item.content if isinstance(item, Message) else [item]:
                value = getattr(block, "meta", {}).get("history_pos")
                if (
                    isinstance(value, (list, tuple))
                    and len(value) == 2
                    and all(self._is_int(v) for v in value)
                ):
                    pos = (value[0], value[1])
        return pos

    async def _complete_under_cancel(self, coro):
        """Await *coro* to completion even while this task is being cancelled."""
        task = asyncio.ensure_future(coro)
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        return task.result()

    async def _close_cancelled_turn(self, origin: str) -> None:
        """Close a cancelled turn in history and archive (FR 5).

        Keeps the user input and every completed tool round, then appends
        the cancelled marker as the turn's final assistant entry. Queued
        bus events are drained first so the completed rounds reach the
        session resolver before ``start_turn`` resets the bus; every write
        is shielded so it completes under cancellation.

        If the cancel lands before this turn's user input reached the
        archive, there is no open turn to close: appending the marker
        would corrupt the previous turn (two assistant messages in a
        row). In that case nothing is written or queued.
        """
        if not self._turn_open:
            return
        marker = self._history.cancelled_marker
        await self._complete_under_cancel(self._engine.run_loop())
        block = TextBlock(text=marker)
        self._stamp_block(block, origin)
        self._engine.bus.queue(
            Event(
                name="assistant_response",
                phase=EventPhase.COMPLETED,
                source_layer="orchestrator",
                data=CompletionResponse(
                    id="turn-response",
                    content=[block],
                    stop_reason="end_turn",
                    usage=TokenUsage(),
                ),
            )
        )
        await self._complete_under_cancel(self._engine.end_turn())
        await self._complete_under_cancel(self._turn_archivist.archive_text(marker))
        self._stamp_history_pos([block])

    # ------------------------------------------------------------------
    # Tool iteration helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_empty_iteration(iteration: ToolIterationResult) -> bool:
        """sr2-37: True when an iteration has no tool calls and no real text.

        "No real text" means empty or whitespace-only — thinking-only output
        produces no text events, so it also counts as empty.
        """
        return (
            not iteration.had_tool_events
            and not iteration.tool_use_blocks
            and not iteration.text.strip()
        )

    async def _execute_tools(
        self,
        tool_use_blocks: list[ToolUseBlock],
        origin: str,
    ) -> list[ToolResultBlock]:
        """Execute all tool-use blocks concurrently and return results.

        Each block is passed to ``self._tool_executor`` and executed via
        ``asyncio.gather`` (preserves input order).  Optional semaphore caps
        concurrency when ``max_parallel_tools`` is set.

        Errors from individual tool calls are wrapped as
        ``ToolResultBlock(is_error=True)``.  ``CancelledError`` propagates
        immediately without wrapping.

        Raises:
            TypeError: If ``tool_executor`` returned a non-awaitable (sync
                       callable passed by mistake).
        """
        # FR4+FR15: execute all tool blocks concurrently via asyncio.gather.
        # Optional semaphore caps concurrency when max_parallel_tools is set.
        sem = (
            asyncio.Semaphore(self._max_parallel_tools)
            if self._max_parallel_tools is not None
            else None
        )

        async def _run_one(block: ToolUseBlock) -> ToolResultBlock:
            coro = self._tool_executor(block)  # type: ignore[misc]
            # If the caller passed a sync callable by mistake, the returned
            # value is not awaitable — that is a configuration error, not a
            # tool error, so we propagate TypeError immediately (not wrapped).
            if not inspect.isawaitable(coro):
                raise TypeError(
                    f"tool_executor must be an async callable (coroutine function); "
                    f"got non-awaitable result {type(coro)!r}"
                )
            try:
                if sem is not None:
                    async with sem:
                        return await coro
                else:
                    return await coro
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                return ToolResultBlock(
                    tool_use_id=block.id,
                    content=str(exc),
                    is_error=True,
                )

        # asyncio.gather preserves input order: results[i] maps to tool_use_blocks[i].
        tool_result_blocks: list[ToolResultBlock] = list(
            await asyncio.gather(*(_run_one(b) for b in tool_use_blocks))
        )
        for result_block in tool_result_blocks:
            self._stamp_block(result_block, origin)
        return tool_result_blocks

    def _tool_call_blocks(self, iter_tool_use: list[StreamEvent], origin: str) -> list[ToolUseBlock]:
        """sr2-121: build the ToolUseBlocks of one iteration's tool_use events.

        The typed malformed-tool-call signal (obsidian-2sr3) is copied onto
        the block, carried meta (generic frame/provenance side channel) is
        preserved, and each block is frame-stamped like every other block the
        orchestrator produces. Split out of ``_run_tool_iteration`` so the
        forced-final-answer path can put the same blocks in the assistant
        message without executing them.
        """
        blocks: list[ToolUseBlock] = []
        for tu_event in iter_tool_use:
            tool_block = ToolUseBlock(
                id=tu_event.tool_use_id,
                name=tu_event.tool_name,
                input=tu_event.tool_input,
                tool_input_error=tu_event.tool_input_error,
            )
            if tu_event.meta:
                tool_block.meta.update(tu_event.meta)
            self._stamp_block(tool_block, origin)
            blocks.append(tool_block)
        return blocks

    async def _forced_final_answer(
        self,
        request: CompletionRequest,
        origin: str,
        iteration_seq: int,
        *,
        iter_text: str,
        iter_thinking: list[str],
        iter_tool_use: list[StreamEvent],
        reason: FinalAnswerReason,
        reason_text: str,
        executed: tuple[list, list] | None = None,
    ) -> ToolIterationResult:
        """sr2-121: end a run with one tool-less LLM call (spec spc-959 FR 2-4).

        Builds the current iteration's assistant content (replay thinking and
        text, then the ToolUseBlocks) and its ``final_answer.not_run`` results
        — the synthesized-result precedent is the malformed-call path in
        ``_run_tool_iteration`` — queues the pair on the engine bus so the
        session resolver captures them, appends a user message holding
        ``final_answer.instruction`` with ``{reason}`` filled, and makes
        exactly one LLM call with ``tools=None`` (the litellm integration
        omits the ``tools`` field when it is None).

        ``executed`` (sr2-123, spec spc-959 AC9) is the stop iteration's
        ``(assistant_content, tool_result_blocks)`` when its calls already
        ran — the repeat-guard stop. The forced request then reuses those
        blocks instead of the not_run results and skips the bus pair, which
        ``turn()`` already queued for the executed iteration.

        Non-whitespace text with no tool call in that reply becomes the turn's
        final text; an empty, whitespace-only or tool-calling reply yields
        ``final_answer.fallback`` with ``{reason}`` filled. No retry.

        ``reason``/``reason_text`` are parameters so the repeat guard
        (sr2-122) can reuse this with reason ``"repeat"``.

        The forced call passes ``iteration_seq = -1``: it is not a tool-loop
        iteration, so it can never re-enter the limit path (a tool call in
        the reply is answered with the fallback, not with another forced call).
        """
        # Assistant content for the ending iteration, built exactly like the
        # normal path: replayed reasoning first, then text, then calls.
        if executed is not None:
            # sr2-123 (AC9): the calls already ran — the guard's note or the
            # real result is their content; nothing is rebuilt or not_run.
            assistant_content = list(executed[0])
            tool_blocks = [b for b in assistant_content if isinstance(b, ToolUseBlock)]
        else:
            assistant_content = []
            if self._replay_reasoning and iter_thinking:
                thinking_block = ThinkingBlock(text="".join(iter_thinking))
                self._stamp_block(thinking_block, origin)
                assistant_content.append(thinking_block)
            if iter_text:
                text_block = TextBlock(text=iter_text)
                self._stamp_block(text_block, origin)
                assistant_content.append(text_block)
            tool_blocks = self._tool_call_blocks(iter_tool_use, origin)
            assistant_content.extend(tool_blocks)

        # Every unexecuted call gets final_answer.not_run as its result so the
        # tool_use blocks stay paired on the wire. An executed iteration keeps
        # its own results (sr2-123).
        if executed is not None:
            result_blocks: list[ToolResultBlock] = list(executed[1])
        else:
            result_blocks = []
            for block in tool_blocks:
                result_block = ToolResultBlock(
                    tool_use_id=block.id,
                    content=self._final_answer.not_run,
                )
                self._stamp_block(result_block, origin)
                result_blocks.append(result_block)

        # Session-history capture for this iteration, mirroring the tool-use
        # branch of turn(): the pair goes on the bus so the session resolver
        # records the assistant message and its tool results. An executed
        # iteration's pair is already on the bus (turn() queued it before the
        # guard stop) — queuing it again would duplicate the history (AC9).
        # The assistant message goes out as assistant_iteration_response with
        # its full content (thinking, text, tool_use), matching what the
        # default session subscriptions record, so every not_run result stays
        # paired with its tool_use in the next turn's history. The assistant
        # event is queued before the results, matching turn(), so history
        # order does not depend on what else lands in the same batch.
        if executed is None:
            self._engine.bus.queue(
                Event(
                    name="assistant_iteration_response",
                    phase=EventPhase.COMPLETED,
                    source_layer="orchestrator",
                    data=CompletionResponse(
                        id="iter-response",
                        content=list(assistant_content),
                        stop_reason="tool_use",
                        usage=TokenUsage(),
                    ),
                    iteration_seq=iteration_seq,
                )
            )
            self._engine.bus.queue(
                Event(
                    name="tool_result_received",
                    phase=EventPhase.COMPLETED,
                    source_layer="orchestrator",
                    data=list(result_blocks),
                    iteration_seq=iteration_seq,
                )
            )

        instruction_block = TextBlock(
            text=self._final_answer.instruction.format(reason=reason_text)
        )
        self._stamp_block(instruction_block, origin)
        forced_request = CompletionRequest(
            system=request.system,
            messages=list(request.messages)
            + [
                Message(role="assistant", content=assistant_content),
                Message(
                    role="user",
                    content=list(result_blocks),  # type: ignore[arg-type]
                ),
                Message(role="user", content=[instruction_block]),
            ],
            tools=None,
        )

        # forced=True: the reply is judged here (fallback on empty or on a
        # tool call, spec spc-959 FR 4), so the iteration must never execute
        # tools or re-enter the limit path itself.
        forced_iteration = await self._run_tool_iteration(
            forced_request, -1, origin, forced=True
        )

        had_tool_call = bool(forced_iteration.tool_use_blocks)
        text = forced_iteration.text
        fallback_used = had_tool_call or not text.strip()
        final_text = (
            self._final_answer.fallback.format(reason=reason_text)
            if fallback_used
            else text
        )
        final_block = TextBlock(text=final_text)
        self._stamp_block(final_block, origin)

        return ToolIterationResult(
            text=final_text,
            assistant_content=[final_block],
            usage=forced_iteration.usage,
            raw_events=[StreamEvent(type="text", text=final_text)],
            forced_final_answer=True,
            reason=reason,
            fallback_used=fallback_used,
        )

    async def _run_tool_iteration(
        self,
        request: CompletionRequest,
        iteration_seq: int,
        origin: str,
        *,
        forced: bool = False,
        guard: "_RepeatGuard | None" = None,
    ) -> ToolIterationResult:
        """Run one LLM stream + tool-execution cycle.

        Calls the LLM via ``stream()``, classifies events into text /
        tool_use / usage, and if tool-use events are present, builds
        ``ToolUseBlock`` instances, executes them via ``_execute_tools()``,
        and returns the full result.

        Returns a ``ToolIterationResult`` with empty ``tool_use_blocks``
        when the LLM produced no tool calls (i.e. this is the final
        iteration).

        ``forced=True`` (sr2-121) marks the forced-final-answer call: tool
        calls in the reply are reported (``had_tool_events`` /
        ``tool_use_blocks``) but never executed and never re-checked against
        the iteration limit — ``_forced_final_answer`` turns them into the
        fallback text.

        ``guard`` (sr2-122) is the turn's repeat-guard state, or ``None``
        when the guard is disabled: results are then never altered (FR 18).
        The guard is not passed to the forced call — the forced reply's tool
        calls never execute.

        Raises:
            CircuitBreakerOpenError: If the circuit breaker is open.
            ToolLoopLimitError: If iteration limit exceeded before execution.
            ConfigError: If tool calls present but ``tool_executor`` is None.
        """
        # Accumulate stream events for this iteration.
        iter_text: list[str] = []
        iter_thinking: list[str] = []
        iter_tool_use: list[StreamEvent] = []
        iter_usage: TokenUsage | None = None

        # Circuit breaker check — reject immediately if open.
        if not self._circuit_breaker.allow_request():
            raise CircuitBreakerOpenError("LLM circuit breaker is open")

        # Collect all stream events, applying optional per-call timeout.
        async def _collect_stream() -> list[StreamEvent]:
            collected: list[StreamEvent] = []
            async for event in self._llm.stream(request):
                collected.append(event)
            return collected

        try:
            if self._llm_timeout_seconds is not None:
                raw_events = await asyncio.wait_for(
                    _collect_stream(), timeout=self._llm_timeout_seconds
                )
            else:
                raw_events = await _collect_stream()
            self._circuit_breaker.record_success()
        except asyncio.CancelledError:
            raise
        except Exception:
            self._circuit_breaker.record_failure()
            raise

        # Classify events from this LLM call.
        for event in raw_events:
            if event.type == "text" and event.text:
                iter_text.append(event.text)
            elif event.type == "thinking" and event.text:
                # sr2-113: collect this iteration's reasoning for replay;
                # never forwarded to the caller (that is sr2-110).
                iter_thinking.append(event.text)
            elif event.type == "tool_use":
                iter_tool_use.append(event)
            elif event.type == "usage" and event.usage is not None:
                iter_usage = event.usage

        full_iter_text = "".join(iter_text)
        usage = iter_usage if iter_usage is not None else TokenUsage()

        # No tool calls — return early with empty tool lists.
        if not iter_tool_use:
            return ToolIterationResult(
                text=full_iter_text,
                usage=usage,
                raw_events=raw_events,
            )

        # There are tool_use blocks — check the iteration limit before executing.
        # sr2-121 (spec spc-959 FR 1-2): with final_answer.enabled the limit no
        # longer raises — the iteration's tool calls are left unexecuted and
        # one tool-less LLM call writes the run's final answer. A forced call's
        # own tool calls are never executed either (FR 4): report and return.
        if forced and iter_tool_use:
            forced_blocks = self._tool_call_blocks(iter_tool_use, origin)
            return ToolIterationResult(
                had_tool_events=True,
                text=full_iter_text,
                tool_use_blocks=forced_blocks,
                usage=usage,
                raw_events=raw_events,
            )
        if iteration_seq >= self._max_tool_iterations:
            if not self._final_answer.enabled:
                raise ToolLoopLimitError(
                    f"Tool loop limit exceeded: {iteration_seq} iterations reached "
                    f"(max_tool_iterations={self._max_tool_iterations}). "
                    f"The LLM kept requesting tools without converging."
                )
            return await self._forced_final_answer(
                request,
                origin,
                iteration_seq,
                iter_text=full_iter_text,
                iter_thinking=iter_thinking,
                iter_tool_use=iter_tool_use,
                reason="limit",
                reason_text=_limit_reason_text(self._max_tool_iterations),
            )

        # Build assistant content: text + tool-use blocks.
        assistant_content: list = []
        if self._replay_reasoning and iter_thinking:
            # sr2-113: replay this iteration's reasoning as a ThinkingBlock,
            # placed first so the next request carries it as
            # reasoning_content on this assistant message.
            thinking_block = ThinkingBlock(text="".join(iter_thinking))
            self._stamp_block(thinking_block, origin)
            assistant_content.append(thinking_block)
        if full_iter_text:
            text_block = TextBlock(text=full_iter_text)
            self._stamp_block(text_block, origin)
            assistant_content.append(text_block)

        if self._tool_executor is None:
            raise ConfigError(
                "tool_executor not configured — set tool_executor= on SR2 to handle tool calls"
            )

        # Build all ToolUseBlocks in order (preserves mapping for result ordering).
        # obsidian-1fmv: tool calls whose arguments failed to parse are flagged by
        # the LLM integration via the typed ``tool_input_error`` field
        # (obsidian-2sr3). They are kept in
        # the assistant message (so the wire pairs their tool result) but never
        # sent to the executor — the model receives a tool result explaining the
        # failure and can retry.
        # obsidian-2sr3 repair: a length-boundary notice on a call whose
        # arguments parsed cleanly (``arguments_complete``) is not that signal —
        # such a call still executes, as it did before the typed contract.
        tool_use_blocks: list[ToolUseBlock] = []
        tool_result_blocks: list[ToolResultBlock] = []
        for tool_block in self._tool_call_blocks(iter_tool_use, origin):
            assistant_content.append(tool_block)
            tool_input_error = tool_block.tool_input_error
            if is_malformed(tool_input_error):
                malformed_result = ToolResultBlock(
                    tool_use_id=tool_block.id,
                    content=_malformed_tool_call_message(
                        tool_name=tool_block.name,
                        tool_input_error=tool_input_error,
                    ),
                    is_error=True,
                )
                self._stamp_block(malformed_result, origin)
                tool_result_blocks.append(malformed_result)
            else:
                tool_use_blocks.append(tool_block)

        # Execute (valid) tools concurrently.
        if tool_use_blocks:
            tool_result_blocks.extend(await self._execute_tools(tool_use_blocks, origin))

        # sr2-138 (spec FR3, AC2): snapshot the RECEIVED payload of each
        # executed result before anything substitutes it. The guard walk
        # below and the tripwire note in turn() mutate these blocks'
        # content in place (sr2-122 / spc-1062); the archive must hold the
        # payload SR2 received, not the control substitution (FR3: "Exact
        # means the payload received by SR2"). The snapshot is a separate
        # shallow copy of the block: its ``content`` field is bound to the
        # received value NOW — strings are immutable, and a list content
        # gets its own fresh list — so a later rebinding of
        # ``result_block.content`` (what both the guard and the tripwire
        # do) cannot reach the archived copy, and neither can the
        # tripwire's list-append form, which would otherwise mutate the
        # shared list in place.
        # Malformed-call results are not in tool_use_blocks and are never
        # mutated by the guard or the tripwire, so they are absent here and
        # archive unchanged.
        received_result_blocks: dict[str, ToolResultBlock] = {}
        if tool_use_blocks and len(tool_result_blocks) >= len(tool_use_blocks):
            # tool_result_blocks holds the malformed results first, then one
            # result per executed block in tool_use_blocks order (the same
            # pairing the guard walk relies on).
            for result_block in tool_result_blocks[-len(tool_use_blocks):]:
                received_result_blocks[result_block.tool_use_id] = (
                    result_block.model_copy(
                        update={
                            "content": (
                                list(result_block.content)
                                if isinstance(result_block.content, list)
                                else result_block.content
                            )
                        }
                    )
                )

        # sr2-122 (spec spc-959 FR 7-17): the repeat guard walks the executed
        # calls in assistant order after execution (FR 9 — including calls of
        # the same message). Malformed calls are not in tool_use_blocks, so
        # they are never numbered and never reset the guard (FR 7). Results
        # are mutated in place: the note replaces the real content the model
        # sees, while the guard keeps the real result for the next comparison.
        guard_event: dict | None = None
        if guard is not None:
            # tool_result_blocks holds the malformed results first, then one
            # result per executed block in tool_use_blocks order: the zip
            # pairs each executed block with its own result.
            for block, result_block in zip(tool_use_blocks, tool_result_blocks):
                meta = guard.observe(block, result_block)
                if meta is not None:
                    guard_event = meta

        repeat_guard_event = guard_event
        repeat_guard_stop: _GuardStop | None = None
        if guard_event is not None and guard_event["action"] == "stop" and guard is not None:
            # FR 11: the guard stopped the run. turn() runs the forced final
            # answer with reason "repeat" from this trigger.
            repeat_guard_stop = _GuardStop(
                reason_text=_repeat_reason_text(
                    guard.run_start, guard.identical_calls
                ),
                meta=guard_event,
            )

        return ToolIterationResult(
            had_tool_events=True,
            text=full_iter_text,
            tool_use_blocks=tool_use_blocks,
            tool_result_blocks=tool_result_blocks,
            assistant_content=assistant_content,
            usage=usage,
            raw_events=raw_events,
            repeat_guard_event=repeat_guard_event,
            repeat_guard_stop=repeat_guard_stop,
            received_result_blocks=received_result_blocks,
        )

    # ------------------------------------------------------------------
    # Core turn loop
    # ------------------------------------------------------------------

    async def turn(self, user_input: list, *, origin: str = "") -> AsyncIterator[StreamEvent]:
        """Async generator: runs the pipeline and streams LLM events.

        Wraps ``_turn_impl``: a cancelled turn is closed in history and
        archive with the configured cancelled marker (FR 5).
        """
        try:
            async for event in self._turn_impl(user_input, origin=origin):
                yield event
        except asyncio.CancelledError:
            await self._close_cancelled_turn(origin)
            raise
        finally:
            self._turn_open = False

    async def _turn_impl(self, user_input: list, *, origin: str = "") -> AsyncIterator[StreamEvent]:
        """Async generator: runs the pipeline and streams LLM events.

        Implements the multi-iteration tool loop (FR3):
          start_turn → stream LLM → detect tool_use → execute tools →
          continue_turn → repeat until no tool_use → end_turn

        FR11: post_process is awaited once after the full loop (not per iteration).
        FR14: exactly one StreamEvent(type="end") is emitted to the caller.
        FR7:  raises ToolLoopLimitError if iterations exceed max_tool_iterations.

        sr2-80: Finalization (assistant_response + end_turn + post_process) runs
        BEFORE yielding any events in the final iteration, so an early break
        by the consumer does not silently skip session-history capture or
        memory extraction.
        """
        # FR4+FR5+FR6: Await any pending deferred post_process task from the
        # previous turn before starting a new one. This ensures turn N's
        # post_process completes before turn N+1 begins.
        # FR8: Surface deferred-task errors as StreamEvent(type="error") early
        # in the stream. CancelledError propagates unchanged.
        if self._pp_task is not None:
            try:
                await self._pp_task
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                meta = None
                if hasattr(exc, "capability"):
                    meta = {
                        "capability": exc.capability,
                        "retryable": getattr(exc, "retryable", False),
                    }
                yield StreamEvent(
                    type="error",
                    errors=[f"deferred post_process error: {exc}"],
                    meta=meta,
                )
            self._pp_task = None

        # A failed turn has no post-process task to consume its observations.
        for transformer in self._episode_transformers:
            transformer.consume_observed_events()

        # FR 2: load the conversation — one
        # conversation_head check per turn; rebuild only on a head change.
        loaded = await self.load()
        if self._on_turn_load is not None:
            self._on_turn_load(loaded)

        # Reset all pipeline components so turn 2+ re-fires them.
        self._engine.reset_execution_counts()

        # FR7: Accumulate bus errors across in-band drains.
        in_band_errors: list[str] = []

        # Start the turn via the new engine API.
        next_seq = self._engine.turn_seq + 1
        # sr2-158: resolve the turn's active frame for its origin once,
        # before any layer synthesizes provenance entries this turn.
        self._engine.set_session_frame(origin)
        await self._engine.start_turn(turn_seq=next_seq)
        # sr2-93 (FR3): per-turn archive ordering follows the engine turn.
        self._turn_archivist.turn_seq = next_seq
        in_band_errors.extend(self._engine.bus.get_errors())

        # Inject user_input as an event.
        if user_input:
            self._engine.bus.queue(
                Event(
                    name="user_input",
                    phase=EventPhase.COMPLETED,
                    source_layer="engine",
                    data=user_input,
                )
            )
            # sr2-93 (FR3/AC2): archive the user input payload — one
            # Message(role="user") per event, the turn's genesis entry —
            # before anything the model produces.
            input_id = await self._turn_archivist.archive(
                Message(role="user", content=list(user_input)),
                ContextReason.USER_INPUT,
                ContextAuthority.USER,
                author="user",
            )
            self._turn_open = input_id is not None
            self._interrupted = False
            await self._engine.run_loop()
            in_band_errors.extend(self._engine.bus.get_errors())

        # Compile the initial request after user_input is settled.
        compiled = self._engine.compile()

        # ----------------------------------------------------------------
        # Multi-iteration tool loop
        # ----------------------------------------------------------------
        iteration_seq = 0

        # Build the mutable request we'll feed to the LLM each iteration.
        # Between iterations it is recompiled from the pipeline.
        current_request = compiled

        # sr2-37: Empty-response retry budget — at most ONE retry per turn.
        empty_retry_used = False

        # sr2-122 (spec spc-959 FR 16): the repeat guard's state is per turn;
        # None when the guard is disabled — results are then never altered (FR 18).
        guard = (
            _RepeatGuard(self._repeat_guard)
            if self._repeat_guard.enabled
            else None
        )
        # spc-1062: the tripwire's state is per turn; None when disabled.
        tripwire = Tripwire(self._tripwire) if self._tripwire.enabled else None

        while True:
            iteration = await self._run_tool_iteration(
                current_request, iteration_seq, origin, guard=guard
            )

            # ---------------------------------------------------------------
            # sr2-37: Empty-response guard
            # ---------------------------------------------------------------
            # An "empty iteration" has no tool calls AND no non-whitespace
            # text (thinking-only output counts as empty). Local models
            # occasionally produce these mid-loop; without the guard the turn
            # would end silently with no output.
            if self._is_empty_iteration(iteration):
                if not empty_retry_used:
                    # Retry the SAME request exactly once. The retry does not
                    # consume a tool-loop iteration: iteration_seq is reused,
                    # so a tool call from the retry belongs to this iteration.
                    empty_retry_used = True
                    logger.warning("empty LLM response — retrying the request once")
                    yield StreamEvent(
                        type="retry",
                        iteration=iteration_seq,
                        meta={"reason": "empty_response", "attempt": 1},
                    )
                    iteration = await self._run_tool_iteration(
                        current_request, iteration_seq, origin
                    )

                if self._is_empty_iteration(iteration):
                    # Retry budget spent and still empty — finalize with the
                    # placeholder via the normal final-response path.
                    logger.warning(
                        "empty LLM response after retry — finalizing turn with placeholder"
                    )
                    placeholder_block = TextBlock(text=EMPTY_RESPONSE_PLACEHOLDER)
                    self._stamp_block(placeholder_block, origin)
                    # sr2-93 (AC2): the placeholder is the turn's final
                    # SR2-visible assistant output.
                    await self._turn_archivist.archive_text(EMPTY_RESPONSE_PLACEHOLDER)
                    self._stamp_history_pos([placeholder_block])
                    final_response = CompletionResponse(
                        id="turn-response",
                        content=[placeholder_block],
                        stop_reason="end_turn",
                        usage=iteration.usage,
                    )

                    # sr2-80: Finalize BEFORE yielding any events so an early
                    # consumer break does not skip session-history capture.
                    await self._finalize_turn(final_response)

                    yield StreamEvent(type="text", text=EMPTY_RESPONSE_PLACEHOLDER)

                    # FR7: Surface accumulated in-band bus errors before the final end event.
                    if in_band_errors:
                        yield StreamEvent(type="error", errors=in_band_errors)

                    yield StreamEvent(type="end")
                    return

            if iteration.forced_final_answer:
                # ---------------------------------------------------------------
                # sr2-121: forced final answer (spec spc-959 FR 3, 6). The
                # unexecuted tool calls and their not_run results are already in
                # the forced request's message list; the session resolver
                # captured them via the bus events queued below. Finalize like
                # the normal final iteration so session history and
                # post_process run, and emit exactly one final_answer event
                # before the final text.
                # ---------------------------------------------------------------
                content = list(iteration.assistant_content)
                # sr2-93 (FR11, spec R1): archive the forced final answer like
                # any final assistant output; control telemetry is not
                # archived.
                await self._turn_archivist.archive_text(iteration.text)
                self._stamp_history_pos(content)
                final_response = CompletionResponse(
                    id="turn-response",
                    content=content,
                    stop_reason="end_turn",
                    usage=iteration.usage,
                )

                # sr2-80: Finalize BEFORE yielding any events.
                await self._finalize_turn(final_response)

                yield StreamEvent(
                    type="final_answer",
                    iteration=iteration_seq,
                    meta={
                        "reason": iteration.reason,
                        "fallback_used": iteration.fallback_used,
                    },
                )
                for event in iteration.raw_events:
                    if event.type == "text" and event.text:
                        yield event

                # FR7: Surface accumulated in-band bus errors before the final end event.
                if in_band_errors:
                    yield StreamEvent(type="error", errors=in_band_errors)

                yield StreamEvent(type="end")
                return

            if not iteration.had_tool_events:
                # ---------------------------------------------------------------
                # Final iteration — no more tool calls. Uses had_tool_events (not
                # tool_use_blocks) so an iteration where every tool call was
                # malformed is not mistaken for a final text-only response: it
                # still feeds a tool result back to the model (obsidian-1fmv).
                # ---------------------------------------------------------------
                content: list = []
                if iteration.text:
                    block = TextBlock(text=iteration.text)
                    self._stamp_block(block, origin)
                    content.append(block)
                # sr2-93 (FR3/AC2): archive the final SR2-visible assistant
                # output before finalization.
                await self._turn_archivist.archive_text(iteration.text)
                self._stamp_history_pos(content)
                final_response = CompletionResponse(
                    id="turn-response",
                    content=content,
                    stop_reason="end_turn",
                    usage=iteration.usage,
                )

                # sr2-80: Finalize BEFORE yielding any events so an early
                # consumer break does not skip session-history capture.
                await self._finalize_turn(final_response)

                # Stream text/usage events to the caller (they were already
                # collected; yielding now preserves streaming semantics).
                for event in iteration.raw_events:
                    if event.type == "text" and event.text:
                        yield event
                    elif event.type == "usage" and event.usage is not None:
                        yield event

                # FR7: Surface accumulated in-band bus errors before the final end event.
                if in_band_errors:
                    yield StreamEvent(type="error", errors=in_band_errors)

                yield StreamEvent(type="end")
                return

            # ---------------------------------------------------------------
            # Tool-use iteration — queue bus events, yield, build next request
            # ---------------------------------------------------------------
            tool_use_blocks = iteration.tool_use_blocks
            tool_result_blocks = iteration.tool_result_blocks
            assistant_content = iteration.assistant_content

            # spc-1062 (spec agent-workflow-v3 D38): the tripwire observes the
            # executed calls in assistant order, each paired with its own
            # result by id, before any consumer sees the results: a note is
            # appended to the triggering result; a stop ends the turn below.
            # A repeat-guard stop ends the run anyway — it is not observed.
            tripwire_stop = False
            if tripwire is not None and iteration.repeat_guard_stop is None:
                results_by_id = {rb.tool_use_id: rb for rb in tool_result_blocks}
                for block in tool_use_blocks:
                    result_block = results_by_id[block.id]
                    action = tripwire.observe(block.name, block.input, result_block.content)
                    if action == "stop":
                        tripwire_stop = True
                        break
                    if action == "note":
                        note = tripwire.message(self._tripwire.note)
                        if isinstance(result_block.content, str):
                            result_block.content = f"{result_block.content}\n\n{note}"
                        else:
                            result_block.content = [*result_block.content, TextBlock(text=note)]

            # FR9: Queue tool_use_emitted on the engine bus (internal subscribers).
            # obsidian-1fmv: data carries every ToolUseBlock from this iteration,
            # including malformed ones, but never the leading TextBlock —
            # SessionResolver documents tool_use_emitted as "an assistant
            # Message containing tool_use blocks" and builds that message
            # directly from this data. Malformed calls must still be included
            # so their paired tool_result_received stays matched on the wire;
            # any preceding text is not part of that contract and is dropped
            # here exactly as it was before assistant_content existed.
            tool_use_blocks_for_bus = [
                block for block in assistant_content if isinstance(block, ToolUseBlock)
            ]
            self._engine.bus.queue(
                Event(
                    name="tool_use_emitted",
                    phase=EventPhase.COMPLETED,
                    source_layer="orchestrator",
                    data=tool_use_blocks_for_bus,
                    iteration_seq=iteration_seq,
                )
            )

            # FR10: Queue assistant_iteration_response — the intermediate CompletionResponse
            # from this tool-use iteration (NOT the final turn response).
            intermediate_response = CompletionResponse(
                id="iter-response",
                content=list(assistant_content),
                stop_reason="tool_use",
                usage=iteration.usage,
            )
            # sr2-93 (FR3/AC2): append this iteration's SR2-visible payload
            # items in occurrence order — the iteration's text (when any),
            # then each tool call, then each result.
            # sr2-138: TOOL_RESULT entries archive the content RECEIVED by
            # SR2 (FR3) — the pre-substitution snapshot taken at execution
            # — because the guard/tripwire note above is control
            # substitution: model-visible, but not received payload, and
            # never archived. Blocks without a snapshot entry
            # (malformed-call results) were never mutated and archive
            # unchanged. The live blocks below keep carrying the note for
            # the bus events, the streamed events and the next request.
            await self._turn_archivist.archive_text(iteration.text)
            self._stamp_history_pos(intermediate_response.content)
            received_by_id = iteration.received_result_blocks or {}
            for block in tool_use_blocks_for_bus:
                await self._turn_archivist.archive(
                    block,
                    ContextReason.TOOL_USE,
                    ContextAuthority.AGENT_TENTATIVE,
                )
            for block in tool_result_blocks:
                archive_block = received_by_id.get(block.tool_use_id, block)
                stored_id = await self._turn_archivist.archive(
                    archive_block,
                    ContextReason.TOOL_RESULT,
                    ContextAuthority.AGENT_TENTATIVE,
                )
                if stored_id and block is not archive_block:
                    # The resolver sees the live result, not the snapshot.
                    block.meta["history_pos"] = archive_block.meta["history_pos"]
            self._engine.bus.queue(
                Event(
                    name="assistant_iteration_response",
                    phase=EventPhase.COMPLETED,
                    source_layer="orchestrator",
                    data=intermediate_response,
                    iteration_seq=iteration_seq,
                )
            )

            # FR9: Queue tool_result_received on the engine bus (internal
            # subscribers). It follows assistant_iteration_response so the
            # session layer records the assistant message before its results
            # even when the batch is drained by end_turn (repeat-guard stop).
            self._engine.bus.queue(
                Event(
                    name="tool_result_received",
                    phase=EventPhase.COMPLETED,
                    source_layer="orchestrator",
                    data=tool_result_blocks,
                    iteration_seq=iteration_seq,
                )
            )

            # Stream text events from this iteration to the caller.
            for event in iteration.raw_events:
                if event.type == "text" and event.text:
                    yield event
                elif event.type == "usage" and event.usage is not None:
                    yield event

            # Emit tool_use_emitted after all tool blocks are collected.
            yield StreamEvent(type="tool_use_emitted", tool_uses=tool_use_blocks)

            # Emit tool_result_received after all executor results are collected.
            yield StreamEvent(type="tool_result_received", tool_results=tool_result_blocks)

            # spc-1062 (D38): the tripwire's second detection ends the turn
            # with a harness-written escalation as its final text; no further
            # LLM call or tool call runs. The bus pair queued above is drained
            # by end_turn, as on the repeat-guard stop.
            if tripwire_stop:
                escalation = tripwire.message(self._tripwire.escalation)
                await self._turn_archivist.archive_text(escalation)
                escalation_block = TextBlock(text=escalation)
                self._stamp_history_pos([escalation_block])
                self._stamp_block(escalation_block, origin)
                final_response = CompletionResponse(
                    id="turn-response",
                    content=[escalation_block],
                    stop_reason="end_turn",
                    usage=iteration.usage,
                )
                await self._finalize_turn(final_response)
                yield StreamEvent(
                    type="final_answer",
                    iteration=iteration_seq,
                    meta={"reason": "tripwire", "fallback_used": False},
                )
                yield StreamEvent(type="text", text=escalation)
                if in_band_errors:
                    yield StreamEvent(type="error", errors=in_band_errors)
                yield StreamEvent(type="end")
                return

            # sr2-122 (spec spc-959 FR 11, 17): the guard stopped the run in
            # this iteration. The stop note already replaced the triggering
            # call's result and is in the events above; emit the stop event,
            # then end the run through the forced final answer with reason
            # "repeat" — regardless of final_answer.enabled. The forced call
            # gets no guard: its reply's tool calls never execute.
            if iteration.repeat_guard_stop is not None:
                stop = iteration.repeat_guard_stop
                yield StreamEvent(type="repeat_guard", iteration=iteration_seq, meta=stop.meta)
                # sr2-123 (AC9): this iteration's calls executed — the forced
                # request keeps its assistant content and the results the
                # guard gave each call (the note, or the real result on a
                # different-result max_identical_calls stop, FR 13 amended),
                # never final_answer.not_run. The bus pair queued above is
                # the iteration's only one.
                forced = await self._forced_final_answer(
                    current_request,
                    origin,
                    iteration_seq,
                    iter_text=iteration.text,
                    iter_thinking=[],
                    iter_tool_use=[],
                    reason="repeat",
                    reason_text=stop.reason_text,
                    executed=(
                        iteration.assistant_content,
                        iteration.tool_result_blocks,
                    ),
                )
                # Finalize and stream exactly like the forced_final_answer
                # branch above (sr2-121): one final_answer event, then the
                # final text, then end.
                # sr2-93 (AC2): the forced final output is archived at its
                # own seq, after the executed iteration's calls/results.
                await self._turn_archivist.archive_text(forced.text)
                self._stamp_history_pos(forced.assistant_content)
                final_response = CompletionResponse(
                    id="turn-response",
                    content=list(forced.assistant_content),
                    stop_reason="end_turn",
                    usage=forced.usage,
                )

                # sr2-80: Finalize BEFORE yielding any events.
                await self._finalize_turn(final_response)

                yield StreamEvent(
                    type="final_answer",
                    iteration=iteration_seq,
                    meta={
                        "reason": forced.reason,
                        "fallback_used": forced.fallback_used,
                    },
                )
                for event in forced.raw_events:
                    if event.type == "text" and event.text:
                        yield event

                # FR7: Surface accumulated in-band bus errors before the final end event.
                if in_band_errors:
                    yield StreamEvent(type="error", errors=in_band_errors)

                yield StreamEvent(type="end")
                return

            # sr2-122 (spec spc-959 FR 17): emit one repeat_guard event per
            # note this iteration produced (the stop event is emitted at the
            # stop above).
            if iteration.repeat_guard_event is not None:
                yield StreamEvent(
                    type="repeat_guard",
                    iteration=iteration_seq,
                    meta=iteration.repeat_guard_event,
                )

            # Inform the engine about the tool results so session/state resolvers
            # can capture them for future turns.
            tool_result_events = [
                Event(
                    name="tool_result",
                    phase=EventPhase.COMPLETED,
                    source_layer="orchestrator",
                    data=rb,
                )
                for rb in tool_result_blocks
            ]
            await self._engine.continue_turn(tool_result_events, iteration_seq)
            in_band_errors.extend(self._engine.bus.get_errors())

            # spc-1118 (FR 6): the session layer now holds this iteration's
            # assistant message and results, so the next request is what the
            # pipeline compiles; transformers can change a running turn.
            current_request = self._engine.compile()

            # FR13: emit iteration_complete to signal the end of this tool iteration.
            yield StreamEvent(type="iteration_complete", iteration=iteration_seq)

            iteration_seq += 1

    async def _finalize_turn(self, final_response: CompletionResponse) -> None:
        """Queue assistant_response, drain via end_turn, schedule post_process.

        Called BEFORE yielding the final end event (sr2-80) so that an early
        consumer break does not silently skip session-history capture or
        memory extraction.
        """
        # The final answer is already archived. A cancellation while draining
        # its events must not append another ending to this turn.
        self._turn_open = False
        # Queue assistant_response on the engine bus so session resolver captures it.
        self._engine.bus.queue(
            Event(
                name="assistant_response",
                phase=EventPhase.COMPLETED,
                source_layer="orchestrator",
                data=final_response,
            )
        )

        # Finalize the turn: fire turn_end, drain the bus (processes
        # assistant_response subscribers: SessionResolver, MemoryExtractionTransformer),
        # compile, and return PipelineResult.
        await self._engine.end_turn()
        # sr2-196: every fire of this turn has written what it will write;
        # sweep any resolver bookkeeping a late-synthesized payload captured.
        self._purge_history_pos_from_persisted()

        # FR4+FR5+FR6: Schedule post_process as a deferred task. The client
        # is freed immediately; the next turn() will await this task before
        # proceeding. Capture final_response by argument.
        self._pp_task = asyncio.create_task(
            self._finalize_and_post_process(final_response)
        )

    # ------------------------------------------------------------------
    # Post-processing (MVP no-op)
    # ------------------------------------------------------------------

    async def _finalize_and_post_process(self, final_response: CompletionResponse) -> None:
        """Deferred post-processing: called by the scheduled task after end_turn.

        Captures final_response by argument to avoid closure issues.
        """
        await self.post_process(final_response)

    async def aclose(self) -> None:
        """Explicit shutdown: await any pending deferred post_process task.

        Safe when no task is pending (no-op). Idempotent — clears _pp_task
        so subsequent calls are also no-ops.

        FR9: Surfaces errors from the deferred task rather than swallowing them.
        """
        if self._pp_task is None:
            return

        try:
            await self._pp_task
        finally:
            self._pp_task = None

    async def post_process(self, response: CompletionResponse) -> None:
        """Post-turn processing hook.

        MVP no-op while continuity is unconfigured. sr2-96 (FR10, FR14):
        when a consolidator AND a continuity store are wired, this barrier
        consolidates the just-completed turn's archive and appends the
        typed records to the ledger. It runs deferred after turn N and the
        next turn awaits it before starting — that IS FR14's one-turn-lag
        correctness barrier, so no separate worker exists.

        A consolidation failure is logged and swallowed (degraded
        continuity, mirroring the turn archivist): it must never crash a
        turn nor raise out of this hook.
        """
        await self._judge_episode_boundaries()
        if self._continuity_consolidator is None or self._continuity_store is None:
            return
        try:
            await self._consolidate_completed_turn()
        except Exception:
            logger.exception(
                "continuity consolidation failed (session=%s); continuing "
                "in degraded continuity",
                self.session_id,
            )
        return None

    async def _judge_episode_boundaries(self) -> None:
        """Run configured episode judges inside the next-turn barrier."""
        if not self._episode_transformers:
            return

        from sr2.continuity.models import (
            ContinuityEventKind,
            ContinuityKind,
            ContinuityRecord,
        )
        from sr2.pipeline.provenance import read_turn_archive
        from sr2.pipeline.tracing import FiringRecord

        turn_seq = self._turn_archivist.turn_seq
        for transformer in self._episode_transformers:
            events = transformer.consume_observed_events()
            if not events:
                continue
            if transformer.episode_start is None:
                transformer.episode_start = turn_seq
            turns: list[tuple[int, str]] = []
            entries_by_turn: dict[int, list[Entry]] = {}
            for seq in range(transformer.episode_start, turn_seq + 1):
                entries = await read_turn_archive(
                    self._turn_archivist._store, self.session_id, seq
                )
                entries_by_turn[seq] = entries
                rendered = "\n".join(
                    entry.content.model_dump_json()
                    if hasattr(entry.content, "model_dump_json")
                    else repr(entry.content)
                    for entry in entries
                )
                turns.append((seq, rendered))

            try:
                judgement = await transformer.judge(turns)
            except Exception as exc:
                self._trace_episode_judge(
                    FiringRecord,
                    transformer,
                    turn_seq,
                    events,
                    status="failed",
                    error=str(exc),
                )
                raise
            self._trace_episode_judge(
                FiringRecord,
                transformer,
                turn_seq,
                events,
                warning_code=judgement.warning_code,
                latency_ms=judgement.latency_ms,
                input_tokens=judgement.input_tokens,
                output_tokens=judgement.output_tokens,
            )

            first_seq = transformer.episode_start
            last_seq = turn_seq - 1
            if (
                judgement.decision != "close"
                or last_seq - first_seq + 1 < transformer.min_episode_turns
                or self._continuity_store is None
            ):
                continue
            closed_entries = [
                entry
                for seq in range(first_seq, last_seq + 1)
                for entry in entries_by_turn[seq]
            ]
            episode_id = str(ULID())
            record = ContinuityRecord(
                id=str(ULID()),
                subject_id=episode_id,
                event_kind=ContinuityEventKind.FORMED,
                kind=ContinuityKind.EPISODE,
                content=judgement.summary,
                scope=ContextScope(owner_id=self.session_id, agent_id="sr2"),
                authority=ContextAuthority.DERIVED,
                provenance_ids=tuple(entry.id for entry in closed_entries),
                confidence=1.0,
                salience=1.0,
                created_at=datetime.now(timezone.utc),
                meta={
                    "episode_state": "closed",
                    "episode_id": episode_id,
                    "title": judgement.title,
                    "turn_range": [first_seq, last_seq],
                },
            )
            await self._continuity_store.append(record)
            transformer.episode_start = turn_seq

    def _trace_episode_judge(
        self,
        record_type: Any,
        transformer: Any,
        turn_seq: int,
        events: list[Event],
        *,
        status: str = "ok",
        error: str | None = None,
        warning_code: str | None = None,
        latency_ms: float | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        if self._tracer is None:
            return
        warnings = ({"code": warning_code},) if warning_code else ()
        self._tracer.on_firing(
            record_type(
                turn_seq=turn_seq,
                firing_seq=0,
                kind="transformer",
                component_name=transformer.name,
                layer="post_process",
                trigger_events=[event.name for event in events],
                content_before=[],
                content_after=[],
                tokens_before=0,
                tokens_after=0,
                tokens_delta=0,
                duration_ms=latency_ms or 0.0,
                status=status,
                error=error,
                warnings=warnings,
                judge_latency_ms=latency_ms,
                judge_input_tokens=input_tokens,
                judge_output_tokens=output_tokens,
            )
        )

    async def _consolidate_completed_turn(self) -> None:
        """Consolidate the current turn's archived entries into the ledger."""
        from ulid import ULID as _ULID  # local import: avoids module-load cycle

        from sr2.continuity.consolidation import ConsolidationRequest
        from sr2.pipeline.provenance import read_turn_archive

        turn_seq = self._turn_archivist.turn_seq
        entries = await read_turn_archive(
            self._turn_archivist._store, self.session_id, turn_seq
        )
        request = ConsolidationRequest(
            turn_id=f"{self.session_id}:{turn_seq}:{_ULID()}",
            entry_ids=tuple(entry.id for entry in entries),
            owner_id=self.session_id,  # the SR2 session owns the archive
            agent_id="sr2",
        )
        records = await self._continuity_consolidator.consolidate(request)
        for record in records:
            await self._continuity_store.append(record)
