"""Per-session event hub — the turn lifecycle of the mobile remote client.

FR-1/FR-3: every turn's events (turn start/end, text deltas, thinking,
tool start/result, the user message) publish to all subscribers of that
session, including clients that did not issue the request.

FR-4/FR-5/FR-6: the turn is a hub-owned task, not the requesting HTTP
handler's child — a requester disconnect never cancels it. Interrupt is
the only server-side cancel. A second send to a session with a turn in
flight is rejected by the endpoint's 409 guard; the guard clears when the
turn ends.

TS-1/TS-2: terminal publication is turn-scoped. Each turn carries a
monotonic generation, and the hub's done callback publishes ``turn_end``
only while that generation is still current. A prior turn's late done
callback can therefore never publish a stale empty ``turn_end`` into a
replacement turn started directly from a ``turn_end`` subscriber, and it
cannot produce a duplicate when no replacement turn has started.

The hub keeps only the in-flight turn's event buffer plus the per-session
``seq`` counter (spec NFR); completed turns are replayed from the SR2
shared store by the attach stream slice, not recorded here.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

from spctr.events import (
    AgentDone,
    AgentEvent,
    AgentTextDelta,
    AgentThinkingDelta,
    AgentToolResult,
    AgentToolStart,
)
from spctr.interface.agent_adapter import TurnRunner
from spctr.interface.markup import StreamingMarkupStripper, strip_companion_markup

logger = logging.getLogger("spctr.interface.hub")


class TurnState:
    """One in-flight turn: its generation, task, buffer and final text."""

    def __init__(self, generation: int) -> None:
        self.generation = generation
        self.task: asyncio.Task[None] | None = None
        # In-flight buffer: every event of the current turn in seq order.
        self.buffer: list[dict[str, Any]] = []
        # Final text of the turn (concatenated text deltas), for the
        # sync response path.
        self.final_text = ""
        self.error: BaseException | None = None
        self.done: asyncio.Future[None] = asyncio.get_running_loop().create_future()


class SessionHub:
    """Per-session-key turn hub with subscriber fan-out and replay."""

    def __init__(self) -> None:
        self._states: dict[str, TurnState] = {}
        # Last completed turn's buffer, kept for replay to late subscribers
        # (AC3-r2); the SR2 store owns the durable history (spec NFR).
        self._last_buffer: dict[str, list[dict[str, Any]]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._seq: dict[str, int] = {}
        self._generation: dict[str, int] = {}

    # -- subscribers -----------------------------------------------------

    async def subscribe(
        self,
        session_key: str,
        last_event_id: int | None = None,
        *,
        include_completed: bool = True,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield this session's buffered events, then live events.

        The in-flight turn's buffer is replayed first, in per-session
        monotonically increasing ``seq`` order; live events follow.
        ``last_event_id`` (the SSE Last-Event-ID of a reconnect) resumes at
        the next seq: events the client already rendered are skipped, so a
        reconnect yields no duplicates. The queue is registered before the
        backlog is read so an event published during the replay is neither
        lost nor delivered twice (its seq is past the backlog).

        ``include_completed=False`` (the attach stream) replays only the
        in-flight turn's buffer: completed turns come from the SR2 store's
        history frame, not from the hub (spec NFR — the hub keeps only the
        in-flight turn's buffer plus the seq counter).
        """
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        state = self._states.get(session_key)
        if state is not None:
            backlog = list(state.buffer)
        elif include_completed:
            backlog = list(self._last_buffer.get(session_key, []))
        else:
            backlog = []
        self._subscribers.setdefault(session_key, []).append(queue)
        try:
            for event in backlog:
                if last_event_id is not None and event["seq"] <= last_event_id:
                    continue
                yield event
            while True:
                event = await queue.get()
                if last_event_id is not None and event["seq"] <= last_event_id:
                    continue
                yield event
        finally:
            subscribers = self._subscribers.get(session_key)
            if subscribers is not None and queue in subscribers:
                subscribers.remove(queue)

    def _publish(self, session_key: str, event: dict[str, Any]) -> None:
        """Assign the next seq and fan the event out to all subscribers."""
        seq = self._seq.get(session_key, 0) + 1
        self._seq[session_key] = seq
        frame = {"seq": seq, **event}
        state = self._states.get(session_key)
        if state is not None:
            state.buffer.append(frame)
        for queue in list(self._subscribers.get(session_key, [])):
            queue.put_nowait(frame)

    # -- turn lifecycle --------------------------------------------------

    def in_flight(self, session_key: str) -> bool:
        """Whether a turn is currently running on this session."""
        state = self._states.get(session_key)
        return state is not None and state.task is not None and not state.task.done()

    def current_state(self, session_key: str) -> TurnState | None:
        """The current turn's state, if any (endpoint response seam)."""
        return self._states.get(session_key)

    def buffered_seq_range(self, session_key: str) -> tuple[int, int] | None:
        """(first, last) seq of the current replay buffer, or None if empty.

        The attach stream uses this to decide whether a reconnect with a
        Last-Event-ID older than the current turn needs the history frame
        (AC2-r3): the client is missing the start of the turn.
        """
        state = self._states.get(session_key)
        if state is not None and state.buffer:
            return state.buffer[0]["seq"], state.buffer[-1]["seq"]
        last = self._last_buffer.get(session_key)
        if last:
            return last[0]["seq"], last[-1]["seq"]
        return None

    async def start_turn(
        self,
        session_key: str,
        session: Any,
        runner: TurnRunner,
        user_text: str,
    ) -> TurnState:
        """Start a turn as a hub-owned task and return its state.

        Safe to call reentrantly from a ``turn_end`` subscriber: the new
        turn gets the next generation, so the previous turn's late done
        callback can no longer publish into it (TS-1).
        """
        generation = self._generation.get(session_key, 0) + 1
        self._generation[session_key] = generation
        state = TurnState(generation)
        self._states[session_key] = state
        self._publish(session_key, {"type": "turn_start"})
        self._publish(
            session_key,
            {"type": "user_message", "text": strip_companion_markup(user_text)},
        )
        state.task = asyncio.create_task(
            self._drive(session_key, state, session, runner, user_text)
        )
        return state

    async def _drive(
        self,
        session_key: str,
        state: TurnState,
        session: Any,
        runner: TurnRunner,
        user_text: str,
    ) -> None:
        """Run one turn, mapping runner events onto hub events.

        The done callback publishes ``turn_end`` only for the turn it
        belongs to: it is scoped by the turn's generation and is a no-op
        once a replacement turn has taken over the session (TS-1/TS-2).
        """
        text_parts: list[str] = []
        all_parts: list[str] = []
        # AC1-r2: the hub stream strips companion markup like the OpenAI
        # chunk stream, even when a tag straddles delta boundaries. The
        # stripper is per turn; anything still held is flushed before
        # turn_end so no text is lost.
        stripper = StreamingMarkupStripper()
        try:
            async with _aclosing(runner.stream_turn(session, user_text)) as events:
                async for event in events:
                    if isinstance(event, AgentTextDelta):
                        text_parts.append(event.text)
                        all_parts.append(event.text)
                    elif isinstance(event, AgentToolResult):
                        # Mirror TurnResult: the last text run after any
                        # tool result is the turn's message.
                        text_parts.clear()
                    mapped = _map_event(event, stripper)
                    if mapped is not None:
                        self._publish(session_key, mapped)
            tail = stripper.flush()
            if tail:
                self._publish(session_key, {"type": "text_delta", "text": tail})
            # The final text is the turn's message.
            state.final_text = "".join(text_parts) or "".join(all_parts)
        except asyncio.CancelledError:
            # Interrupt (or app shutdown): partial output already emitted
            # stays in the buffer; the turn still ends.
            tail = stripper.flush()
            if tail:
                self._publish(session_key, {"type": "text_delta", "text": tail})
            state.final_text = "".join(text_parts) or "".join(all_parts)
            raise
        except Exception as exc:
            # No exception detail leaves the hub: the traceback goes to the
            # server log only, and the next send to the session succeeds.
            logger.exception("agent turn failed for session %r", session_key)
            state.error = exc
            self._publish(session_key, {"type": "error", "message": "turn failed"})
        finally:
            # Turn-scoped terminal publication (TS-1/TS-2): only the turn
            # that owns this generation may publish turn_end, and only
            # while it is still the current turn of the session.
            if self._generation.get(session_key) == state.generation:
                self._publish(session_key, {"type": "turn_end"})
                if self._states.get(session_key) is state:
                    self._last_buffer[session_key] = list(state.buffer)
                    self._states.pop(session_key, None)
            if not state.done.done():
                state.done.set_result(None)

    async def interrupt(self, session_key: str) -> bool:
        """Cancel the in-flight turn; False when none is running."""
        state = self._states.get(session_key)
        if state is None or state.task is None or state.task.done():
            return False
        if state.task.cancelling():
            # Already being cancelled: a second interrupt is a no-turn
            # response (AC4-r3: exactly one 200, one 409).
            return False
        state.task.cancel()
        return True


def _map_event(
    event: AgentEvent, stripper: StreamingMarkupStripper | None = None
) -> dict[str, Any] | None:
    """Map a runner AgentEvent onto a hub event (spec Interfaces).

    ``stripper`` (the per-turn streaming markup stripper) is applied to
    text deltas so a tag straddling delta boundaries never escapes onto
    the hub stream (AC1-r2).
    """
    if isinstance(event, AgentTextDelta):
        if stripper is not None:
            return {"type": "text_delta", "text": stripper.feed(event.text)}
        return {"type": "text_delta", "text": strip_companion_markup(event.text)}
    if isinstance(event, AgentThinkingDelta):
        return {"type": "thinking", "text": event.text}
    if isinstance(event, AgentToolStart):
        return {
            "type": "tool_start",
            "tool_id": event.tool_id,
            "name": event.name,
            "input": event.input,
        }
    if isinstance(event, AgentToolResult):
        return {
            "type": "tool_result",
            "tool_id": event.tool_id,
            "name": event.name,
            "summary": event.content[:200],
            "is_error": event.is_error,
        }
    if isinstance(event, AgentDone):
        return None
    return None


class _aclosing:
    """Minimal async context manager closing an async generator."""

    def __init__(self, iterator: Any) -> None:
        self._iterator = iterator

    async def __aenter__(self) -> Any:
        return self._iterator

    async def __aexit__(self, *exc: Any) -> None:
        aclose = getattr(self._iterator, "aclose", None)
        if aclose is not None:
            await aclose()
