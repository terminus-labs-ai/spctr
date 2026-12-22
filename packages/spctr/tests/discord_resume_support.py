"""Shared Discord session double for test_discord_interface, test_discord_auto_thread, test_discord_channel_area and test_discord_tool_line_renderer (obsidian-nl72)."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from sr2 import LoadResult
from sr2.models import ImageBlock, Message, TextBlock


class FakeChannelSession:
    """Per-channel spctr Session double (spctr-47).

    SR2 owns history now: the double keeps a Message-shaped ``history`` its
    ``stream_message`` grows per turn (user + assistant), exposes the
    ``restore_history``/``turn_seq`` surface the interface drives, and
    carries an ``sr2`` namespace whose ``reset``/``retract_last_turn``
    rewinds the same list — the seams ``_rewind_channel`` consumes.
    """

    def __init__(self, frame_id: str, events: list | None = None) -> None:
        self.frame_id = frame_id
        self.session_id = frame_id
        self.history: list[Message] = []
        self.turn_seq = -1
        self.context: Any = None
        self.turns: list[str] = []
        self._events = events
        self._closed = False

        async def _reset() -> None:
            self.history.clear()

        async def _retract() -> list | None:
            for index in range(len(self.history) - 1, -1, -1):
                message = self.history[index]
                if message.role != "user":
                    continue
                texts = [b for b in message.content
                         if isinstance(b, TextBlock) and b.text]
                images = [b for b in message.content
                          if isinstance(b, ImageBlock)]
                if not texts and not images:
                    continue
                del self.history[index:]
                self.turn_seq -= 1
                return texts + images
            return None

        self.sr2 = SimpleNamespace(
            reset=AsyncMock(side_effect=_reset),
            retract_last_turn=AsyncMock(side_effect=_retract),
        )

    def seed_turn_seq(self, turn_seq: int) -> None:
        self.turn_seq = turn_seq

    async def restore_history(self) -> LoadResult:
        return LoadResult(len(self.history), interrupted=False, failed=False)

    def set_run_context(self, context: Any) -> None:
        self.context = context

    async def stream_message(self, text: str, images: list | None = None):
        self.turns.append(text)
        content: list = [TextBlock(text=text)]
        if images:
            content.extend(images)
        self.history.append(Message(role="user", content=content))
        events = self._events
        if events is None:
            events = []
        reply: list[str] = []

        async def _replay() -> Any:
            nonlocal events
            if callable(events):  # a test's scripted stream function
                events = events(text, images=images)
            if hasattr(events, "__aiter__"):
                source = events
            else:

                async def _from_list() -> Any:
                    for ev in events:
                        yield ev

                source = _from_list()
            async for ev in source:
                text_delta = getattr(ev, "text", None)
                if text_delta:
                    reply.append(text_delta)
                yield ev

        try:
            async for ev in _replay():
                yield ev
        finally:
            # Like SR2's turn close: the assistant turn lands even when the
            # stream is cancelled or fails mid-way, keeping history paired.
            self.turn_seq += 1
            self.history.append(
                Message(role="assistant", content=[TextBlock(text="".join(reply))])
            )

    def close(self) -> None:
        self._closed = True


def _seed_pair(obj: MagicMock, turn_seq: int) -> None:
    """Give a bare MagicMock the public turn-seq accessor pair (obsidian-qaf0).

    ``seed_turn_seq(n)`` updates what ``turn_seq`` reads, as the real
    accessor pair does, so the double presents the public surface without
    the ``SR2``-private indirection (4508421's REPL takeover stub).
    """
    obj.turn_seq = turn_seq
    def _seed(n: int) -> None:
        obj.turn_seq = n
    obj.seed_turn_seq = _seed


def _seed_resume_doubles(agent: MagicMock) -> MagicMock:
    """Teach a bare MagicMock agent the spctr-47 per-channel contracts.

    ``create_session`` returns a fresh :class:`FakeChannelSession` per
    frame (SR2 loads each channel's history from the shared store — one
    shared ``return_value`` could not model isolation). Events the test
    parks on ``agent._turn_events`` are replayed by each session's
    ``stream_message``.
    """
    def _create(frame_id: str) -> FakeChannelSession:
        return FakeChannelSession(
            frame_id, events=getattr(agent, "_turn_events", None)
        )

    agent.create_session = MagicMock(side_effect=_create)
    _seed_pair(agent, 0)
    # The rewind writer takes the Runtime's shared store (the agent's
    # ``provenance_store`` passthrough) — its ``write`` is awaitable.
    agent.provenance_store = MagicMock()
    agent.provenance_store.write = AsyncMock()
    return agent
