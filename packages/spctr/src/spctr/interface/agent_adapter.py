"""Agent-run adapter — the seam between the endpoint and a spctr agent turn.

The server knows request/response shapes and session routing; this module
knows how one full agent turn (tool use included) is driven: through the
Session's public API, whose ``TurnResult.text`` is the agent's final
message. Tests stand a fake session in at this seam — the runner itself is
always real code.
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol

from spctr.agent import Agent
from spctr.config import SpctrConfig
from spctr.events import AgentEvent


class TurnRunner(Protocol):
    """Drives one full agent turn on a session."""

    async def run_turn(self, session: Any, user_text: str) -> str: ...

    def stream_turn(
        self, session: Any, user_text: str
    ) -> AsyncIterator[AgentEvent]:
        """Stream the turn's events (afterlife-55)."""


class RuntimeTurnRunner:
    """Runs a turn through SR2's public API and returns the final text."""

    async def run_turn(self, session: Any, user_text: str) -> str:
        result = await session.handle_user_message(user_text)
        return result.text

    def stream_turn(
        self, session: Any, user_text: str
    ) -> AsyncIterator[AgentEvent]:
        # Delegated directly (no wrapper generator) so a cancelled handler
        # task delivers GeneratorExit straight into the session's stream
        # generator, whose own cleanup cancels the in-flight turn.
        stream = getattr(session, "stream_message", None)
        if stream is not None:
            return stream(user_text)
        # Sessions that only expose the sync seam (handle_user_message)
        # are adapted: the final text becomes a single text delta.
        return self._sync_fallback(session, user_text)

    async def _sync_fallback(
        self, session: Any, user_text: str
    ) -> AsyncIterator[AgentEvent]:
        from spctr.events import AgentDone, AgentTextDelta

        result = await session.handle_user_message(user_text)
        if result.text:
            yield AgentTextDelta(text=result.text)
        yield AgentDone(tool_calls_executed=result.tool_calls_executed)


class RuntimeSessionFactory:
    """Creates Sessions through a shared Agent's Runtime.

    One Agent per server process: its Runtime (config, LLM, MCP clients,
    tool registry, memory) is shared; each endpoint conversation gets its
    own Session (frame) whose history SR2 owns.
    """

    def __init__(self, config: SpctrConfig) -> None:
        self._agent = Agent(config)

    async def start(self) -> None:
        """Connect MCP clients and register their tool bridges."""
        await self._agent.initialize()

    async def stop(self) -> None:
        await self._agent.aclose()

    def __call__(self, frame_id: str) -> Any:
        return self._agent.create_session(frame_id)
