"""SR2-shaped double for spctr tests that fake the SR2 boundary (spctr-47).

The real surface a Session drives is wider than the old ``turn()``/``seed``
pair: ``load()`` runs the freshness check at the top of every turn,
``drain_load_records()`` feeds the session log, ``conversation()`` is the
read-only history view, and ``reset()``/``retract_last_turn()`` back the
rewind commands. This module wires that surface onto a MagicMock the way
the real SR2 behaves: scripted turn events replayed, user/assistant/tool
messages accumulated into the history the ``conversation()`` view returns,
and a ``_round(events)`` factory for tests that replace ``turn`` mid-test.
"""

from unittest.mock import AsyncMock, MagicMock

from sr2 import LoadResult
from sr2.models import Message, TextBlock


def record_turn(history: list, user_input, events) -> None:
    """Mirror SessionResolver's per-turn capture into ``history``."""
    if user_input:
        history.append(Message(role="user", content=list(user_input)))
    for ev in events:
        ev_type = getattr(ev, "type", None)
        if ev_type == "text" and getattr(ev, "text", None):
            history.append(
                Message(role="assistant", content=[TextBlock(text=ev.text)])
            )
        elif ev_type == "tool_use_emitted" and getattr(ev, "tool_uses", None):
            history.append(
                Message(role="assistant", content=list(ev.tool_uses))
            )
        elif ev_type == "tool_result_received" and getattr(
            ev, "tool_results", None
        ):
            history.append(Message(role="user", content=list(ev.tool_results)))


def attach(mock_sr2: MagicMock) -> MagicMock:
    """Give ``mock_sr2`` the SR2 surface Session drives (spctr-47).

    Adds ``load``/``drain_load_records``/``conversation``/``reset``/
    ``retract_last_turn``/``import_history`` and a history list at
    ``mock_sr2._history`` plus ``mock_sr2._round(events)`` — an async
    generator factory that records the turn's messages then replays the
    events, for tests that replace ``mock_sr2.turn`` mid-test.
    """
    history: list = []

    mock_sr2.load = AsyncMock(
        return_value=LoadResult(0, interrupted=False, failed=False)
    )
    mock_sr2.drain_load_records = MagicMock(return_value=[])
    mock_sr2.conversation = MagicMock(side_effect=lambda: list(history))
    mock_sr2.reset = AsyncMock(side_effect=lambda: history.clear())
    mock_sr2.retract_last_turn = AsyncMock(return_value=None)

    async def _import(messages):
        history.extend(m.model_copy() for m in messages)

    mock_sr2.import_history = AsyncMock(side_effect=_import)
    mock_sr2._history = history

    def _round(events):
        async def _turn(user_input=None, **_kwargs):
            await mock_sr2.load()
            record_turn(history, user_input, events)
            for ev in events:
                yield ev

        return _turn

    mock_sr2._round = _round
    return mock_sr2
