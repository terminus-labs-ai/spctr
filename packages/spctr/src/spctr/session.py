"""Session — per-frame conversation state.

Each Session owns an SR2 instance (session_id = frame_id) and a per-frame
asyncio.Lock serializing turns. SR2 owns the conversation history: it
archives every turn to the provenance store and loads it back from there.
The SR2 shares the Runtime's tool registry and LLM callable but maintains
independent conversation state.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
import weakref
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable

if TYPE_CHECKING:
    from sr2.memory import MemoryStore
    from sr2.pipeline.provenance import ProvenanceStore
    from sr2.pipeline.tracing import Tracer
    from sr2.protocols.llm import LLMCallable

from sr2.config.models import BrokenToolCallError, ToolLoopLimitError
from sr2.models import ContentBlock, Message, TextBlock, ToolResultBlock, ToolUseBlock
from sr2.orchestrator import LoadResult, SR2
from sr2.pipeline.events import Event, EventPhase
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.tool_call_text import detect_tool_call_text

from spctr.config import SpctrConfig
from spctr.pipeline.image_injection import SpctrSR2

# The construction seam pre-existing tests patch; keep the original name.
SR2 = SpctrSR2

from spctr.core import RunContext, TurnResult
from spctr.hooks import HOOK_TIMEOUT_S, run_hooks
from spctr.events import (
    AgentDone,
    AgentEvent,
    AgentThinkingDelta,
    AgentTextDelta,
    AgentToolResult,
    AgentToolStart,
)
from spctr.live_llm import LoggedLLM, RetryingLLM
from spctr.permissions import denying_policy
from spctr.run_log import SessionLog, SessionLogManager, SessionTracer
from spctr.session_identity import current_interface, current_session_id
from spctr.tools.output import ToolOutput
from spctr.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def _ms_since(started: float) -> float:
    return round((time.monotonic() - started) * 1000, 3)


class _BrokenCallObserver:
    """Classify model text without retaining it in a turn's signal state."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._current: list[dict[str, Any]] | None = None
        self._retry_observations: list[dict[str, Any]] = []

    async def complete(self, request: Any) -> Any:
        return await self._inner.complete(request)

    def observe_turn(self, observations: list[dict[str, Any]]) -> None:
        self._current = observations
        self._retry_observations = []

    def observe_retry(self, meta: dict[str, Any]) -> None:
        self._retry_observations.append(
            {"group": meta.get("group"), "tool_name": meta.get("tool_name")}
        )

    async def stream(self, request: Any) -> AsyncIterator[Any]:
        text_parts: list[str] = []
        has_tool_events = False
        async for event in self._inner.stream(request):
            if event.type == "text" and event.text:
                text_parts.append(event.text)
            elif event.type in {"tool_use", "tool_use_emitted"}:
                has_tool_events = True
            yield event
        # A reply that also carries a structured call is not corrected by
        # SR2 (FR 9): only classify text-only iterations, mirroring the
        # orchestrator's `not iteration.had_tool_events` gate.
        if has_tool_events:
            return
        detection = detect_tool_call_text("".join(text_parts))
        if detection.verdict not in {"broken", "stray"}:
            return
        if detection.verdict == "stray":
            # FR 8: SR2 strips the stray tag and yields exactly one retry
            # event, meta reason stray_tool_tag, group stray_tag, and no
            # new request (attempt 0). That event alone carries the signal;
            # recording the iteration again would double-count it, and
            # forcing tools_off here would misreport a stray tag when the
            # request offered no tools. Trust the retry meta instead.
            return
        if not request.tools:
            # SR2 uses tools_off when no tools were offered. The request's
            # tool list distinguishes that case from an unreadable call
            # without inspecting reply contents here.
            group, tool_name = "tools_off", None
        else:
            group = detection.group or "unreadable"
            tool_name = detection.tool_name
        if self._current is not None:
            self._current.append({"group": group, "tool_name": tool_name})


@dataclass
class HandoffHandle:
    """The caller-visible controls for one running handoff."""

    frame_id: str
    agent: str
    started: float
    _cancel: Callable[[], None] = field(repr=False)
    _cancel_requested: bool = field(default=False, init=False, repr=False)

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested

    def cancel(self) -> None:
        if not self._cancel_requested:
            self._cancel_requested = True
            self._cancel()


class Session:
    """Per-frame conversation state.

    Owns:
    - frame_id: stable identity (= SR2 session_id)
    - SR2 instance: constructed per-frame with shared provenance injected
    - _lock: asyncio.Lock — serializes turns within this frame

    spctr-47: SR2 owns the frame's conversation history — the session
    reads it through ``sr2.conversation()`` and never writes it itself.
    """

    def __init__(
        self,
        frame_id: str,
        config: SpctrConfig,
        llm: "LLMCallable",
        registry: ToolRegistry,
        tracer: "Tracer | None" = None,
        active_frame_provider: Callable[[str], str | None] | None = None,
        provenance_store: "ProvenanceStore | None" = None,
        memory_store: "MemoryStore | None" = None,
        log_manager: SessionLogManager | None = None,
        skill_catalog_provider: Callable[[], list[tuple[str, str]]] | None = None,
        skill_content_provider: Callable[[str], str | None] | None = None,
    ) -> None:
        self.frame_id = frame_id
        self.config = config
        self._registry = registry
        self._lock = asyncio.Lock()
        # spc-1187: the CURRENT turn's assistant text fragments for the Stop
        # hook payload (spec FR 4). Declared before any turn runs; each
        # stream_message call rebinds it to its own fresh list at turn start
        # (see the invariant comment at the accumulation site).
        self._stop_text_acc: list[str] = []
        self._restore_failed_notice: str | None = None
        self._restore_notice_shown = False
        self._reset_pending = False

        # Kept so the SR2 can be rebuilt when a config reload changes the
        # pipeline. Everything here is either shared process-wide (stores, the
        # LLM handle) or fixed for this frame (tracer, providers), so a rebuild
        # only re-reads the pipeline.
        self._llm = llm
        self._tracer = tracer
        self._active_frame_provider = active_frame_provider
        self._provenance_store = provenance_store
        self._memory_store = memory_store
        # Set by apply_config(); consumed at the top of the next turn, under
        # the lock, so an in-flight reply never has the SR2 swapped underneath
        # it (its tool executor publishes onto sr2.bus while it runs).
        self._sr2_stale = False

        # Live session log: opened lazily on the first run context (which is
        # when the interface is known) and released when this Session is
        # garbage collected. None when no manager was supplied or opening failed.
        self._log_manager = log_manager
        self._log: SessionLog | None = None
        self._log_attempted = False
        # Turns between turn.start and stream_message exit (queued ones count);
        # a close() requested meanwhile is deferred until the last one ends.
        self._turns_in_flight = 0
        self._close_requested = False
        self._handoff_events: asyncio.Queue[AgentEvent] = asyncio.Queue()
        self.active_handoff: HandoffHandle | None = None
        self.is_handoff_target = False

        # Run context — set by the Interface at start(); None until then.
        self._run_context: RunContext | None = None

        # Fire-and-forget hook tasks (spc-1181); strong refs so the scheduled
        # run_hooks tasks are not garbage-collected mid-flight.
        self._hook_tasks: set[asyncio.Task] = set()
        # BrokenToolCall tasks are drained by Runtime.aclose before an exiting
        # process can cancel them (sr2-216, FR 11).
        self._broken_tool_call_tasks: set[asyncio.Task] = set()

        # Build the run_context_provider callback that reads self._run_context
        # at resolve time (not at construction time).  SR2 stores the callable
        # and passes it to resolvers via Dependencies.run_context_provider.
        def _run_context_provider() -> dict[str, str] | None:
            ctx = self._run_context
            if ctx is None:
                return None
            out = {
                "mode": ctx.mode,
                "source": ctx.source or "",
                "interface": ctx.interface,
                "agent_name": self.config.agent.name,
                # spctr-132: the active model profile name (e.g. "default",
                # "glm-5.3") so layers can condition instruction injection on
                # the running model via `condition: "model=..."` syntax.
                "model": self.config.active_model,
            }
            if ctx.area is not None:
                out["area"] = ctx.area
            return out

        self._run_context_provider = _run_context_provider
        self._skill_catalog_provider = skill_catalog_provider
        self._skill_content_provider = skill_content_provider
        self.sr2 = self._build_sr2()

    def _build_sr2(self) -> SR2:
        """Construct an SR2 for this frame from the config in force.

        SR2 owns context compilation, tool definition injection, and LLM calls.
        When a shared provenance_store is provided (from Runtime), all sessions
        write pipeline provenance to the same persistent store. The shared
        memory_store (when provided) backs the memory resolver/transformer so
        agents accrue cross-session memory within the process.

        Safe to call more than once (spctr-47): the store holds the
        authoritative history and a rebuilt SR2 loads it from there, so a
        fresh SR2 loses no conversation state.
        """
        llm = self._llm
        tracer = self._tracer
        if self._log_manager is not None:
            # Both read self._log at call time: the log opens lazily, after
            # this SR2 is built, and a reload-driven rebuild must keep logging.
            tracer = SessionTracer(lambda: self._log, self._tracer)
            if hasattr(llm, "retarget"):
                llm = LoggedLLM(llm, lambda: self._log, lambda: self.config.active_model)
        if hasattr(self._llm, "retarget"):
            live = self._llm
            llm = RetryingLLM(llm, lambda: live.model_config)
        sr2 = SR2(
            pipeline_config=self.config.pipeline,
            llm={"default": llm},
            token_counter=CharacterTokenCounter(),
            session_id=self.frame_id,
            agent_name=self.config.agent.name,
            on_turn_load=self._on_turn_load,
            tool_source=self._registry,
            tracer=tracer,
            tool_executor=self._execute_tool,
            active_frame_provider=self._active_frame_provider,
            run_context_provider=self._run_context_provider,
            skill_catalog_provider=self._skill_catalog_provider,
            skill_content_provider=self._skill_content_provider,
            provenance_store=self._provenance_store,
            memory_store=self._memory_store,
        )
        # sr2-216: observe the final reply too. SR2 raises on the third broken
        # call before forwarding earlier retry events; this observer retains
        # typed classifications only, never the classified text. A rebuild
        # (config reload) constructs a fresh SR2, so the observer must be
        # re-wrapped here — otherwise the rebuilt SR2 streams through the
        # unobserved inner LLM and a mid-session rebuild loses the signal.
        self._broken_call_observer = _BrokenCallObserver(sr2._llm)
        sr2._llm = self._broken_call_observer
        return sr2

    def attach_provenance_store(self, store: "ProvenanceStore") -> None:
        """Attach the Runtime's store when initialization finishes."""
        self._provenance_store = store
        self._sr2_stale = True

    @property
    def history(self) -> list[Message]:
        """Read-only view of the conversation SR2 has loaded (spctr-47).

        Mutating this list does not reach the model; SR2's own copy is
        rebuilt from the store.
        """
        return self.sr2.conversation()

    @property
    def turn_seq(self) -> int:
        """The frame's current archive turn number (obsidian-qaf0).

        Public read of the SR2 engine's ``turn_seq``: the highest archived
        turn number this frame holds, -1 before its first turn. Interfaces
        that resume (Discord channel rewind, REPL takeover re-seat) read the
        frame's archive state through this instead of the private
        ``SR2._engine`` path.
        """
        return self.sr2._engine.turn_seq

    def seed_turn_seq(self, turn_seq: int) -> None:
        """Re-seat the frame's archive turn number (obsidian-qaf0).

        Public wrapper over the engine's ``seed_turn_seq``: restores the last
        archived turn number before the frame's next turn, so that number is
        one above the highest archived turn — the same number a fresh
        frame's first-turn load seats from the archive.
        """
        self.sr2._engine.seed_turn_seq(turn_seq)

    async def restore_history(self) -> LoadResult:
        """Load this frame's conversation from the store (spctr-47, FR 10).

        Returns SR2's LoadResult. A failed read leaves the session usable
        with empty history and parks a one-shot notice that leads the next
        reply.
        """
        async with self._lock:
            self._refresh_sr2_if_stale()
            result = await self.sr2.load()
            self._park_restore_notice(result)
            return result

    def _on_turn_load(self, result: LoadResult) -> None:
        """Observe SR2's freshness check without reading the store twice."""
        self._park_restore_notice(result)
        for record in self.sr2.drain_load_records():
            self._log_event("session.rebuild", record)

    def defer_reset(self) -> None:
        """Rewind this frame's archive on the next turn (spctr-47, FR 8).

        ``Agent.new_session`` keeps the facade's contract — fresh history
        under the same identity — without making a synchronous call await
        the store write. The rewind lands on the first turn of the new
        Session, before any load, so the old conversation never surfaces.
        """
        self._reset_pending = True

    def _park_restore_notice(self, result: LoadResult) -> None:
        """Park the one-shot restore-failed notice for the next reply (once)."""
        if result.failed and not self._restore_notice_shown:
            self._restore_failed_notice = self.config.agent.resume.restore_failed_notice
            self._restore_notice_shown = True

    def apply_config(
        self,
        config: SpctrConfig,
        rebuild_sr2: bool = False,
        active_frame_provider: Callable[[str], str | None] | None = None,
    ) -> None:
        """Adopt a reloaded config for the next turn.

        Args:
            config: The config now in force process-wide.
            rebuild_sr2: True when the pipeline changed, so this frame's SR2
                has to be rebuilt. The rebuild is deferred to the next turn
                rather than done here — see ``_sr2_stale``.
            active_frame_provider: The provider the Runtime holds now. A
                pipeline edit can add or remove the plan resolver this comes
                from, so it is re-supplied alongside the rebuild instead of
                being frozen at construction.
        """
        self.config = config
        if rebuild_sr2:
            self._active_frame_provider = active_frame_provider
            self._sr2_stale = True

    def _refresh_sr2_if_stale(self) -> None:
        """Rebuild the SR2 if a config reload invalidated it. Call under lock."""
        if not self._sr2_stale:
            return
        self.sr2 = self._build_sr2()
        self._sr2_stale = False
        logger.info("Rebuilt SR2 for frame '%s' — pipeline changed", self.frame_id)

    @property
    def run_context(self) -> RunContext | None:
        """Return the run context set by the Interface, or None."""
        return self._run_context

    def set_run_context(self, ctx: RunContext) -> None:
        """Set the run context. Called by the Interface during start()."""
        self._run_context = ctx
        if self._log is not None:
            self._log.set_interface(ctx.interface)
        elif not self._log_attempted:
            self._open_log(ctx)

    def _open_log(self, ctx: RunContext) -> None:
        """Create this Session's log, announce its path, record session.start."""
        self._log_attempted = True
        if self._log_manager is None:
            return
        try:
            log = self._log_manager.open_session(self.frame_id, self.config.agent.name)
        except Exception as exc:
            logger.warning(
                "Session log unavailable in %s: %s", self._log_manager.directory, exc
            )
            return
        weakref.finalize(self, log.close)
        self._log = log
        log.set_interface(ctx.interface)
        log.append("session.start", {"agent": self.config.agent.name})
        print(f"Session log: {log.path}", file=sys.stderr)

    def close(self) -> None:
        """Close this Session's log; idempotent. Other Sessions are untouched.

        Closes immediately when no turn is in flight; otherwise defers until
        the last in-flight turn ends so its remaining events are not dropped.
        """
        self._close_requested = True
        if self._turns_in_flight == 0:
            self._close_log_now()

    def _close_log_now(self) -> None:
        if self._log is not None:
            self._log.close()

    def _log_event(self, event: str, data: dict[str, Any]) -> None:
        if self._log is not None:
            self._log.append(event, data)

    async def _execute_tool(self, block: ToolUseBlock) -> ToolResultBlock:
        """SR2 tool_executor callback: run the tool, logging actual start/end."""
        self._log_event(
            "tool.start",
            {"tool_use_id": block.id, "name": block.name, "arguments": block.input},
        )
        started = time.monotonic()
        result, original_bytes = await self._run_tool(block)
        self._log_event(
            "tool.complete",
            {
                "tool_use_id": block.id,
                "name": block.name,
                "is_error": bool(result.is_error),
                "result_bytes": original_bytes,
                "result": str(result.content),
                "duration_ms": round((time.monotonic() - started) * 1000, 3),
            },
        )
        return result

    async def _run_tool(self, block: ToolUseBlock) -> tuple[ToolResultBlock, int]:
        """Execute a tool via the shared registry, if permissions let it run.

        Truncates oversized results before they enter context.
        Dispatches post-execute bus events declared in ``ToolOutput`` wrappers.
        Returns the result and the original (pre-truncation) UTF-8 size in bytes.
        """
        max_bytes = self.config.agent.tool_result_max_bytes
        original_bytes = 0

        def _truncate(content: str, name: str) -> str:
            nonlocal original_bytes
            encoded = content.encode("utf-8")
            original_bytes = len(encoded)
            if original_bytes <= max_bytes:
                return content
            truncated = encoded[:max_bytes].decode("utf-8", errors="ignore")
            return (
                f"{truncated}\n\n"
                f"[TRUNCATED: output exceeded {max_bytes} bytes "
                f"(original size: {original_bytes} bytes, tool: {name})]"
            )

        try:
            denied_by = denying_policy(
                self.config.agent.permissions,
                self._registry.names_for(block.name),
                block.input,
            )
            if denied_by is not None:
                logger.info("Tool %r denied by agent.permissions", block.name)
                content = _truncate(
                    denied_by.denied_message.format(tool=block.name), block.name
                )
                return (
                    ToolResultBlock(
                        tool_use_id=block.id, content=content, is_error=True
                    ),
                    original_bytes,
                )

            if block.name == "handoff":
                from spctr.tools.builtins.handoff import bind_caller

                with bind_caller(self):
                    out = await self._registry.execute(block.name, block.input)
            else:
                out = await self._registry.execute(block.name, block.input)

            # Check for post-execute events (generic dispatch — no name-magic)
            events_to_dispatch: list[Any] = []
            if isinstance(out, ToolOutput):
                events_to_dispatch = out.events
                out = out.result

            content = _truncate(str(out), block.name)
            result = ToolResultBlock(tool_use_id=block.id, content=content)

            # Dispatch any post-execute events declared by the tool
            for pe_event in events_to_dispatch:
                self.sr2.bus.queue(
                    Event(
                        name=pe_event.event_name,
                        phase=getattr(
                            EventPhase,
                            pe_event.phase.upper(),
                            EventPhase.COMPLETED,
                        ),
                        source_layer=pe_event.source_layer,
                        data=pe_event.data,
                    )
                )

            return result, original_bytes
        except Exception as exc:
            logger.warning("Tool %r failed: %s", block.name, exc)
            content = _truncate(f"ERROR: {exc}", block.name)
            return (
                ToolResultBlock(tool_use_id=block.id, content=content, is_error=True),
                original_bytes,
            )

    def emit_handoff_event(self, event: AgentEvent) -> None:
        """Forward a target-frame event into this Session's active stream."""
        self._handoff_events.put_nowait(event)

    async def _with_handoff_events(self, stream: Any) -> AsyncIterator[Any]:
        """Yield SR2 events while interleaving events emitted by a handoff tool."""
        iterator = stream.__aiter__()
        next_event = asyncio.create_task(iterator.__anext__())
        forwarded: asyncio.Task | None = None
        try:
            while True:
                forwarded = asyncio.create_task(self._handoff_events.get())
                done, _ = await asyncio.wait(
                    {next_event, forwarded}, return_when=asyncio.FIRST_COMPLETED
                )
                if forwarded in done:
                    yield forwarded.result()
                    while not self._handoff_events.empty():
                        yield self._handoff_events.get_nowait()
                else:
                    forwarded.cancel()
                    with suppress(asyncio.CancelledError):
                        await forwarded

                if next_event not in done:
                    continue
                try:
                    event = next_event.result()
                except StopAsyncIteration:
                    while not self._handoff_events.empty():
                        yield self._handoff_events.get_nowait()
                    return
                yield event
                next_event = asyncio.create_task(iterator.__anext__())
        finally:
            for task in (next_event, forwarded):
                if task is not None and not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

    async def stream_message(
        self, text: str, images: list[ContentBlock] | None = None
    ) -> AsyncIterator[AgentEvent]:
        """Stream agent events for a user message, logging turn boundaries.

        ``images`` (spctr-22, spec FR 8) is an optional list of extra
        content blocks — ``ImageBlock``s of this turn's attachments —
        appended to the user Message after the text block, so the
        outgoing request carries them as image parts. It is optional and
        the public seams (``Agent.stream_message``, this method,
        ``handle_user_message``) accept it both positionally and by
        keyword, so existing text-only callers and test doubles keep
        working. The logged turn input stays the text.
        """
        self._log_event("turn.start", {"input": text})
        self._turns_in_flight += 1
        # UserPromptSubmit hook (spc-1181, FR 4/FR 5): fire-and-forget at turn
        # start. Guarded so with no hooks configured no event-loop call
        # happens at all (FR 6).
        prompt_hooks = self.config.hooks.get("UserPromptSubmit")
        if prompt_hooks:
            interface = self._run_context.interface if self._run_context else None
            task = asyncio.create_task(
                run_hooks(
                    prompt_hooks,
                    "UserPromptSubmit",
                    {
                        "session_id": self.frame_id,
                        "hook_event_name": "UserPromptSubmit",
                        "interface": interface,
                        "input": text,
                    },
                    interface,
                )
            )
            self._hook_tasks.add(task)
            task.add_done_callback(self._hook_tasks.discard)
        # spc-137: name this session for tools launched during the turn (the
        # terminal tool exports it to subprocesses). Set in this async
        # generator, whose context attaches to the consuming task (PEP 550),
        # so concurrent turns in other tasks never see it — same reasoning
        # as the ``turn_scope`` idiom in spctr.reminders.tool. The
        # SR2 pipeline awaits the tool executor inline, so tool calls made
        # during this turn read this value. Restored on exit.
        previous_session_id = current_session_id.get()
        current_session_id.set(
            self._log.path.stem if self._log is not None else self.frame_id
        )
        # spctr-38: name the current interface for this turn (the resolver's
        # guidance gating and the media tools' delivery instruction both read
        # it). None when no run context is set — consumers treat it as
        # "no interface", exactly as today's behavior. Restored on exit.
        previous_interface = current_interface.get()
        current_interface.set(
            self._run_context.interface if self._run_context is not None else None
        )
        try:
            started = time.monotonic()
            tool_calls = 0
            # spc-1181 (AC5): accumulate the turn's AgentTextDelta fragments so
            # the Stop hook at turn.complete can report last_assistant_message.
            # spc-1187 invariant: this call accumulates into its OWN list and
            # rebinds it onto self._stop_text_acc at turn start. _stream_turn
            # produces AgentTextDelta only while holding self._lock, and appends
            # happen only in this generator frame — so a concurrent
            # stream_message on this Session can neither interleave deltas into
            # this turn's fragments nor leak a previous turn's leftovers into
            # this turn's Stop payload (a shared-list reset alone does not
            # cover that: another call's body reset can run mid-turn).
            turn_stop_text: list[str] = []
            self._stop_text_acc = turn_stop_text  # reset per turn
            # sr2-216: retain only typed retry metadata for this turn. The
            # list belongs to this generator frame, just like turn_stop_text,
            # so concurrent turns cannot share a signal or its classification.
            broken_tool_calls: list[dict[str, Any]] = []
            turn_completed = False
            turn_cancelled = False
            turn_error: Exception | None = None
            try:
                async for ev in self._stream_turn(
                    text, images=images, broken_tool_calls=broken_tool_calls
                ):
                    if isinstance(ev, AgentDone):
                        tool_calls = ev.tool_calls_executed
                    elif isinstance(ev, AgentTextDelta):
                        turn_stop_text.append(ev.text)
                    yield ev
            except asyncio.CancelledError:
                turn_cancelled = True
                self._log_event("turn.cancel", {"duration_ms": _ms_since(started)})
                raise
            except Exception as exc:
                turn_error = exc
                self._log_event(
                    "turn.error",
                    {
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                        "duration_ms": _ms_since(started),
                    },
                )
                raise
            self._log_event(
                "turn.complete",
                {"duration_ms": _ms_since(started), "tool_calls": tool_calls},
            )
            turn_completed = True
            # Stop hook (spc-1181, FR 4/FR 5): fire-and-forget at the
            # turn.complete anchor only — error and cancel paths re-raise
            # before reaching it, so a failed turn schedules no Stop chain.
            # Emitted synchronously (no `await` between the turn.complete
            # anchor and create_task) so the Stop chain is scheduled at the
            # anchor, not merely sometime after the generator resumes.
            stop_hooks = self.config.hooks.get("Stop")
            if stop_hooks:
                interface = self._run_context.interface if self._run_context else None
                # spc-1187: joining turn_stop_text — this call's own
                # accumulator — is race-free by construction: the list lives in
                # this generator frame, so no concurrent stream_message on this
                # Session can append into it or read from it. The
                # self._stop_text_acc attribute mirrors only the most recently
                # started turn; _stream_turn's self._lock serializes delta
                # production across turns. See the accumulation-site invariant.
                last_text = "".join(turn_stop_text)
                task = asyncio.create_task(
                    run_hooks(
                        stop_hooks,
                        "Stop",
                        {
                            "session_id": self.frame_id,
                            "hook_event_name": "Stop",
                            "interface": interface,
                            "last_assistant_message": last_text or None,
                            "background_tasks": [],
                        },
                        interface,
                    )
                )
                self._hook_tasks.add(task)
                task.add_done_callback(self._hook_tasks.discard)
        finally:
            # BrokenToolCall (sr2-216, FR 11): exactly one signal per turn
            # with a broken call or stray tag, on completion and on the
            # BrokenToolCallError path. No reply text enters this metadata.
            # Cancellation is deliberately excluded: an interrupted turn is
            # not a completed interaction. Other errors are not recoveries.
            broken_hooks = self.config.hooks.get("BrokenToolCall")
            if broken_tool_calls and not turn_cancelled:
                last = broken_tool_calls[-1]
                recovered = turn_completed
                interface = self._run_context.interface if self._run_context else None
                agent = self.config.agent.name
                model = self.config.active_model_config.model
                group = last.get("group") or "unreadable"
                tool_name = last.get("tool_name")
                tool = f", tool {tool_name}" if tool_name else ""
                outcome = "recovered" if recovered else "not recovered"
                observed = (
                    f"Broken tool call in session {self.frame_id} "
                    f"(agent {agent}, model {model}, group {group}{tool}, "
                    f"{outcome})."
                )
                logger.info(
                    "BrokenToolCall signal: session=%s agent=%s model=%s "
                    "group=%s tool_name=%s recovered=%s",
                    self.frame_id,
                    agent,
                    model,
                    group,
                    tool_name,
                    recovered,
                )
                if broken_hooks:
                    task = asyncio.create_task(
                        run_hooks(
                            broken_hooks,
                            "BrokenToolCall",
                            {
                                "session_id": self.frame_id,
                                "hook_event_name": "BrokenToolCall",
                                "interface": interface,
                                "agent": agent,
                                "model": model,
                                "group": group,
                                "tool_name": tool_name,
                                "recovered": recovered,
                                "observed": observed,
                            },
                            interface,
                        )
                    )
                    self._hook_tasks.add(task)
                    self._broken_tool_call_tasks.add(task)
                    task.add_done_callback(self._hook_tasks.discard)
                    task.add_done_callback(self._broken_tool_call_tasks.discard)
            current_session_id.set(previous_session_id)
            current_interface.set(previous_interface)
            self._turns_in_flight -= 1
            if self._close_requested and self._turns_in_flight == 0:
                self._close_log_now()

    async def drain_broken_tool_call_hooks(self) -> None:
        """Finish this session's BrokenToolCall chains, bounded by hook timeout.

        Other lifecycle hooks remain fire-and-forget. A timeout cancels only
        the pending signal tasks; run_hooks has already logged command
        failures and timeouts without raising them.

        The drain bound is strictly larger than HOOK_TIMEOUT_S so that
        run_hooks' own per-entry wait_for (same HOOK_TIMEOUT_S) always
        fires first and emits its "timed out after" log line (AC5-r2)
        before this drain cancels the task. Equal bounds race: the drain's
        cancellation typically wins and the timeout log never appears.
        """
        tasks = list(self._broken_tool_call_tasks)
        if not tasks:
            return
        # run_hooks runs one entry per wait_for(HOOK_TIMEOUT_S); allow one
        # full entry plus a grace margin for process-group kill and reap.
        done, pending = await asyncio.wait(
            tasks, timeout=2 * HOOK_TIMEOUT_S + 1.0
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        # Done callbacks may not have run yet; discard explicitly so aclose
        # cannot retain completed tasks.
        self._broken_tool_call_tasks.difference_update(done | pending)

    async def _stream_turn(
        self,
        text: str,
        images: list[ContentBlock] | None = None,
        broken_tool_calls: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Stream agent events for a user message, serialized by _lock."""
        async with self._lock:
            self._refresh_sr2_if_stale()
            if broken_tool_calls is not None:
                # Bind AFTER any deferred rebuild: _refresh_sr2_if_stale may
                # replace self._broken_call_observer with a fresh wrapper,
                # and only the current wrapper receives this turn's list.
                self._broken_call_observer.observe_turn(broken_tool_calls)
            if self._reset_pending:
                # spctr-47: new_session() rewinds the frame's archive on the
                # first turn — the session_rewind entry persists the reset so
                # a later load never brings the old turns back.
                await self.sr2.reset()
                self._reset_pending = False
            # spctr-22 (FR 8): the current turn's user Message carries the
            # image blocks alongside the text, so the request's final user
            # message holds text + image parts, not a text-only claim.
            user_content: list[ContentBlock] = [TextBlock(text=text)]
            if images:
                user_content.extend(images)
            increment = user_content

            text_acc: list[str] = []
            thinking_acc: list[str] = []
            total_tool_calls = 0
            tool_id_to_name: dict[str, str] = {}

            try:
                async for ev in self._with_handoff_events(
                    self.sr2.turn(user_input=increment)
                ):
                    if self._restore_failed_notice is not None:
                        notice = self._restore_failed_notice
                        self._restore_failed_notice = None
                        yield AgentTextDelta(text=notice + "\n\n")
                    if isinstance(ev, AgentEvent):
                        yield ev
                        continue
                    if ev.type == "text" and ev.text:
                        text_acc.append(ev.text)
                        yield AgentTextDelta(text=ev.text)
                    elif ev.type == "thinking" and ev.text:
                        thinking_acc.append(ev.text)
                        yield AgentThinkingDelta(text=ev.text)
                    elif ev.type == "retry":
                        meta = ev.meta or {}
                        self._log_event(
                            "sr2.retry",
                            {**meta, "iteration": ev.iteration},
                        )
                        if (
                            broken_tool_calls is not None
                            and meta.get("reason")
                            in {"broken_tool_call", "stray_tool_tag"}
                        ):
                            self._broken_call_observer.observe_retry(meta)
                            broken_tool_calls.append(
                                {
                                    "group": meta.get("group"),
                                    "tool_name": meta.get("tool_name"),
                                }
                            )
                    elif ev.type == "repeat_guard":
                        self._log_event("tool.repeat_guard", dict(ev.meta or {}))
                    elif ev.type == "final_answer":
                        self._log_event("sr2.final_answer", dict(ev.meta or {}))
                    elif ev.type == "error" and ev.errors:
                        self._log_event(
                            "pipeline.error",
                            {"errors": list(ev.errors), "iteration": ev.iteration},
                        )
                    elif ev.type == "tool_use_emitted" and ev.tool_uses:
                        for tu in ev.tool_uses:
                            total_tool_calls += 1
                            tool_id_to_name[tu.id] = tu.name
                            yield AgentToolStart(
                                tool_id=tu.id, name=tu.name, input=tu.input
                            )
                    elif ev.type == "tool_result_received" and ev.tool_results:
                        for tr in ev.tool_results:
                            yield AgentToolResult(
                                tool_id=tr.tool_use_id,
                                name=tool_id_to_name.get(tr.tool_use_id, ""),
                                content=tr.content,
                                is_error=getattr(tr, "is_error", False),
                            )
            except ToolLoopLimitError:
                notice = self.config.agent.tool_limit_notice
                text_acc.append(notice)
                yield AgentTextDelta(text=notice)

            logger.debug(
                "Turn complete, %d tool calls",
                total_tool_calls,
            )
            yield AgentDone(tool_calls_executed=total_tool_calls)

    async def handle_user_message(
        self, text: str, images: list[ContentBlock] | None = None
    ) -> TurnResult:
        """Process a user message and return a TurnResult.

        ``TurnResult.text`` is the agent's final message: the text produced
        after the last tool result of the turn. Narration emitted before or
        between tool calls is working monologue, not part of the message —
        dispatch envelopes and chat replies deliver this text verbatim. If
        the turn ends on a tool result with no closing text, the full turn
        text is the best available message.
        """
        text_parts: list[str] = []
        all_parts: list[str] = []
        total = 0
        async for ev in self.stream_message(text, images):
            if isinstance(ev, AgentTextDelta):
                text_parts.append(ev.text)
                all_parts.append(ev.text)
            elif isinstance(ev, AgentToolResult):
                text_parts.clear()
            elif isinstance(ev, AgentDone):
                total = ev.tool_calls_executed
        text = "".join(text_parts) or "".join(all_parts)
        return TurnResult(text=text, tool_calls_executed=total)
