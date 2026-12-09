"""Shared Discord resume double for test_discord_interface, test_discord_auto_thread, test_discord_channel_area and test_discord_tool_line_renderer (obsidian-nl72)."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from spctr.resume import ResumeResult


def _seed_resume_doubles(agent: MagicMock) -> MagicMock:
    """Teach a bare MagicMock agent the spc-1026 resume contracts.

    A fresh channel's first turn restores its archive through a created
    Session: an awaitable ``restore_history`` (empty archive), an awaitable
    archive continuation leaving the channel at turn -1, a synchronous
    ``close``. Rewinds write through the shared provenance store.
    """
    restored = agent.create_session.return_value
    restored.restore_history = AsyncMock(return_value=ResumeResult([], False, False))
    restored.sr2.continue_archive = AsyncMock()
    restored.sr2._engine.turn_seq = -1
    restored.close = MagicMock()
    agent.sr2._engine.turn_seq = 0
    # The rewind writer takes the Runtime's shared store (the agent's
    # ``provenance_store`` passthrough) — its ``write`` is awaitable.
    agent.provenance_store = MagicMock()
    agent.provenance_store.write = AsyncMock()
    return agent
