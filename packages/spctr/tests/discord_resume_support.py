"""Shared Discord resume double for test_discord_interface, test_discord_auto_thread, test_discord_channel_area and test_discord_tool_line_renderer (obsidian-nl72)."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from spctr.resume import ResumeResult


def _seed_pair(obj: MagicMock, turn_seq: int) -> None:
    """Give a bare MagicMock the public turn-seq accessor pair (obsidian-qaf0).

    ``seed_turn_seq(n)`` updates what ``turn_seq`` reads, as the real
    accessor pair does, so the double presents the public surface without
    the ``SR2``-private indirection (4508421's REPL takeover stub).
    """
    obj._seq = turn_seq
    obj.turn_seq = turn_seq
    def _seed(n: int) -> None:
        obj._seq = n
        obj.turn_seq = n
    obj.seed_turn_seq = _seed


def _seed_resume_doubles(agent: MagicMock) -> MagicMock:
    """Teach a bare MagicMock agent the spc-1026 resume contracts.

    A fresh channel's first turn restores its archive through a created
    Session: an awaitable ``restore_history`` (empty archive), an awaitable
    archive continuation leaving the channel at turn -1, a synchronous
    ``close``. Rewinds write through the shared provenance store. Since
    obsidian-qaf0 the created Session and the facade agent present the
    public turn-seq surface instead of the private engine path:
    ``seed_turn_seq(n)`` on each updates what its ``turn_seq`` reads.
    """
    restored = agent.create_session.return_value
    restored.restore_history = AsyncMock(return_value=ResumeResult([], False, False))
    restored.sr2.continue_archive = AsyncMock()
    _seed_pair(restored, -1)
    restored.close = MagicMock()
    _seed_pair(agent, 0)
    # The rewind writer takes the Runtime's shared store (the agent's
    # ``provenance_store`` passthrough) — its ``write`` is awaitable.
    agent.provenance_store = MagicMock()
    agent.provenance_store.write = AsyncMock()
    return agent
