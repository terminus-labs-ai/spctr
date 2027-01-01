"""Per-session turn ownership for the endpoint.

The HTTP handler is a subscriber, not the owner of the agent turn.  The hub
keeps one task per in-flight turn, buffers its events, and fans them out to
in-process subscribers.  SR2 still owns conversation history; this module
only buffers events for delivery.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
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

logger = logging.getLogger("spctr.interface.hub")


@dataclass
class _SessionState:
    buffer: list[dict[str, Any]] = field(default_factory=list)
    subscribers: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)
    task: asyncio.Task[None] | None = None
    seq: int = 0
    interrupt_requested: bool = False


class SessionHub:
    """Own one turn per session and publish seq-ordered event envelopes."""

    def __init__(self) -> None:
        self._states: dict[str, _SessionState] = {}

    def _state(self, session_key: str) -> _SessionState:
        return self._states.setdefault(session_key, _SessionState())

    def subscribe(self, session_key: str) -> AsyncIterator[dict[str, Any]]:
        """Replay the current/last turn, then deliver live events until turn-end.

        Registration and the replay snapshot are synchronous, so no event can
        be missed between them.  Sequence numbers suppress events that arrived
        on the live queue while replay was being consumed.
        """
        state = self._state(session_key)
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        state.subscribers.add(queue)
        replay = list(state.buffer)

        async def events() -> AsyncIterator[dict[str, Any]]:
            last_seq = 0
            try:
                for event in replay:
                    last_seq = event["seq"]
                    yield event
                    if event.get("type") == "turn_end":
                        return
                while True:
                    event = await queue.get()
                    if event["seq"] <= last_seq:
                        continue
                    last_seq = event["seq"]
                    yield event
                    if event.get("type") == "turn_end":
                        return
            finally:
                state.subscribers.discard(queue)

        return events()

    def in_flight(self, session_key: str) -> bool:
        state = self._states.get(session_key)
        return bool(state and state.task is not None and not state.task.done())

    async def start_turn(
        self,
        session_key: str,
        session: Any,
        runner: TurnRunner,
        user_text: str,
    ) -> None:
        """Start a hub-owned turn, raising ``TurnBusyError`` if one is active."""
        state = self._state(session_key)
        if state.task is not None and not state.task.done():
            raise TurnBusyError(session_key)
        state.buffer = []
        state.interrupt_requested = False
        self._publish(state, session_key, {"type": "user_message", "text": user_text})
        self._publish(state, session_key, {"type": "turn_start"})
        state.task = asyncio.create_task(
            self._run_turn(state, session_key, session, runner, user_text)
        )

    def _publish(
        self, state: _SessionState, session_key: str, event: dict[str, Any]
    ) -> None:
        state.seq += 1
        envelope = {"seq": state.seq, "session_key": session_key, **event}
        state.buffer.append(envelope)
        for queue in tuple(state.subscribers):
            queue.put_nowait(envelope)

    async def _run_turn(
        self,
        state: _SessionState,
        session_key: str,
        session: Any,
        runner: TurnRunner,
        user_text: str,
    ) -> None:
        text_parts: list[str] = []
        all_parts: list[str] = []
        status = "completed"
        try:
            stream = runner.stream_turn(session, user_text)
            try:
                async for event in stream:
                    if isinstance(event, AgentTextDelta):
                        text_parts.append(event.text)
                        all_parts.append(event.text)
                        self._publish(
                            state, session_key,
                            {"type": "text_delta", "text": event.text},
                        )
                    elif isinstance(event, AgentThinkingDelta):
                        self._publish(
                            state, session_key,
                            {"type": "thinking_delta", "text": event.text},
                        )
                    elif isinstance(event, AgentToolStart):
                        self._publish(
                            state, session_key,
                            {
                                "type": "tool_start", "tool_id": event.tool_id,
                                "name": event.name, "input": event.input,
                            },
                        )
                    elif isinstance(event, AgentToolResult):
                        text_parts.clear()
                        self._publish(
                            state, session_key,
                            {
                                "type": "tool_result", "tool_id": event.tool_id,
                                "name": event.name, "content": event.content,
                                "is_error": event.is_error,
                            },
                        )
                    elif isinstance(event, AgentDone):
                        continue
                    elif isinstance(event, AgentEvent):
                        self._publish(
                            state, session_key,
                            {"type": getattr(event, "type", "event")},
                        )
            finally:
                close = getattr(stream, "aclose", None)
                if close is not None:
                    await close()
        except asyncio.CancelledError:
            status = "interrupted"
            logger.info("agent turn interrupted for session %r", session_key)
        except Exception:
            # Only the configured endpoint error may reach a client.  The
            # traceback stays in this server-side log.
            logger.exception("agent turn failed for session %r", session_key)
            status = "error"
        finally:
            final_text = "".join(text_parts) or "".join(all_parts)
            self._publish(
                state, session_key,
                {"type": "turn_end", "text": final_text, "status": status},
            )

    async def interrupt(self, session_key: str) -> bool:
        """Cancel one in-flight turn; concurrent callers get exactly one True."""
        state = self._states.get(session_key)
        if (
            state is None or state.task is None or state.task.done()
            or state.interrupt_requested
        ):
            return False
        state.interrupt_requested = True
        if not state.task.cancel():
            return False
        await asyncio.gather(state.task, return_exceptions=True)
        return True

    async def aclose(self) -> None:
        """Cancel and reap all hub-owned tasks at application shutdown."""
        tasks = [
            state.task for state in self._states.values()
            if state.task is not None and not state.task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


class TurnBusyError(Exception):
    """A second send targeted a session with a turn in flight."""
