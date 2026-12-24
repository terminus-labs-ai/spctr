"""spctr-86 — explicit reply states for the Zulip placeholder.

A placeholder reads exactly one of working (footer on every progress
render), ended (explicit edit when the answer went out as new messages)
or died (startup reconciliation of a process that exited mid-turn) —
never a stale progress render that looks like a reply still being
written. One test per behavior; the harness mirrors
``test_zulip_progress._drive`` with an injectable client.
"""
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from spctr.events import AgentTextDelta
from spctr.interfaces.zulip import ZulipConfig, ZulipInterface
from spctr.interfaces.zulip.client import ZulipAuthError, ZulipCredentials
from sr2 import LoadResult

from test_zulip_progress import (  # noqa: E402
    BOT_ID,
    CHANNEL,
    DIEGO_ID,
    _FakeAgent,
    _delta,
    _yield_to_loop,
)

FOOTER = "\n\n⏳ working — started {time}"
ENDED = "✓ turn ended {time} — reply below"
DIED = "⚠ turn died around {time} (process exited mid-reply)"


class _StateClient:
    """Fake transport logging every send and edit as (op, id, content).

    ``fail_edits_of`` makes ``update_message`` raise for exactly the given
    contents (modeling the realm's edit-time limit), so the fallback path
    runs; every other edit lands.
    """

    def __init__(self, interface: Any, log: list, fail_edits_of: set[str] | None = None):
        self._interface = interface
        self._log = log
        self._fail_edits_of = fail_edits_of or set()
        self._batches = [[{
            "id": 101, "type": "stream", "stream_id": CHANNEL,
            "display_recipient": "sandbox", "subject": "t",
            "sender_id": DIEGO_ID, "content": "go",
        }]]

    async def register(self) -> dict:
        return {"queue_id": "q", "last_event_id": 0, "user_id": BOT_ID,
                "full_name": "Miranda",
                "realm_users": [{"user_id": DIEGO_ID, "is_bot": False},
                                {"user_id": BOT_ID, "is_bot": True}]}

    async def get_events(self, queue_id: str, last_event_id: int) -> dict:
        if not self._batches:
            await _yield_to_loop(10)
            self._interface._running = False
            return {"events": []}
        messages = self._batches.pop(0)
        return {"events": [{"id": m["id"], "type": "message", "message": m}
                           for m in messages]}

    async def get_topic_messages(self, channel_id: int, topic: str, **_q) -> dict:
        return {"messages": []}

    async def send_message(self, **kwargs: Any) -> int:
        self._log.append(("POST", 0, kwargs["content"]))
        return 500

    async def update_message(self, message_id: int, content: str) -> None:
        if content in self._fail_edits_of:
            raise ZulipAuthError("edit window expired")
        self._log.append(("PATCH", message_id, content))

    async def aclose(self) -> None:
        pass


async def _drive(monkeypatch, client: Any, script: list[tuple[float, Any]],
                 **over: Any) -> list:
    """Run the real poll loop over one message with *client*; return the log."""
    import spctr.interfaces.zulip.interface as iface_mod

    clock = [0.0]
    log: list = []
    interface = ZulipInterface(
        ZulipConfig(zuliprc="/unused.zuliprc", users=[DIEGO_ID], **over),
        clock=lambda: clock[0],
    )
    client._interface = interface
    iface_mod.load_zulip_credentials = lambda path: ZulipCredentials(
        email="bot@test.local", api_key="k", site="http://127.0.0.1:1")
    iface_mod.ZulipClient = lambda **kw: client
    agent = _FakeAgent(clock, script)
    try:
        await interface.start(agent)
        await asyncio.wait_for(interface.run(agent), timeout=5)
    finally:
        await interface.stop()
    return client._log


def _edits(log: list, message_id: int = 500) -> list[str]:
    return [c for op, mid, c in log if op == "PATCH" and mid == message_id]


def _posts(log: list) -> list[str]:
    return [c for op, _mid, c in log if op == "POST"]


# ---------------------------------------------------------------------------
# working — every progress render carries the footer; the answer does not
# ---------------------------------------------------------------------------


async def test_working_footer_on_progress_and_absent_on_answer(monkeypatch, tmp_path):
    log = await _drive(
        monkeypatch, _StateClient(None, []),
        [(0.0, _delta("a")), (0.0, _delta("b"))],
        working_footer=FOOTER,
    )
    edits = _edits(log)
    assert len(edits) >= 2  # progress renders + final answer
    for edit in edits[:-1]:
        assert "⏳ working — started " in edit  # {time} filled with real HH:MM
    assert edits[-1] == "ab"  # the answer carries no footer


async def test_no_footer_by_default(monkeypatch):
    log = await _drive(monkeypatch, _StateClient(None, []),
                       [(0.0, _delta("a"))])
    assert _edits(log) == ["a...", "a"]


# ---------------------------------------------------------------------------
# ended — the fallback path edits the placeholder out of its working state
# ---------------------------------------------------------------------------


async def test_ended_edit_when_answer_goes_out_as_new_messages(monkeypatch):
    log = await _drive(
        monkeypatch, _StateClient(None, [], fail_edits_of={"done"}),
        [(0.0, _delta("done"))],
        working_footer=FOOTER, ended_message=ENDED,
    )
    edits = _edits(log)
    assert edits[-1].startswith("✓ turn ended ")  # placeholder reads ended
    assert edits[-1].endswith("— reply below")
    # the answer itself arrived as a new message, not as an edit
    assert "done" in _posts(log)
    assert edits[-1] != "done"


# ---------------------------------------------------------------------------
# died — a dead process's in-flight placeholder is marked at next startup
# ---------------------------------------------------------------------------


def _write_state(tmp_path, entries):
    path = tmp_path / "turns.json"
    path.write_text(json.dumps({"turns": entries}), encoding="utf-8")
    return str(path)


def _read_state(path):
    return json.loads(open(path, encoding="utf-8").read()).get("turns", [])


async def test_dead_process_turn_marked_and_cleared(monkeypatch, tmp_path):
    state = _write_state(tmp_path, [
        {"message_id": 4242, "pid": 999999999, "topic": "t", "started": "03:14"},
    ])
    client = _StateClient(None, [])
    log = await _drive(
        monkeypatch, client, [(0.0, _delta("hi"))],
        crash_state_path=state, died_message=DIED,
    )
    marked = [c for _op, mid, c in log if mid == 4242]
    assert marked == ["⚠ turn died around 03:14 (process exited mid-reply)"]
    assert _read_state(state) == []  # attempted entries are dropped


async def test_live_process_turn_left_alone(monkeypatch, tmp_path):
    state = _write_state(tmp_path, [
        {"message_id": 4242, "pid": os.getpid(), "topic": "t", "started": "03:14"},
    ])
    client = _StateClient(None, [])
    log = await _drive(
        monkeypatch, client, [(0.0, _delta("hi"))],
        crash_state_path=state, died_message=DIED,
    )
    assert not [entry for entry in log if entry[1] == 4242]
    assert len(_read_state(state)) == 1  # untouched for the live owner


async def test_turn_recorded_while_in_flight_and_cleared_at_end(monkeypatch, tmp_path):
    state = str(tmp_path / "turns.json")
    seen: list = []

    class RecordingClient(_StateClient):
        async def update_message(self, message_id: int, content: str) -> None:
            seen.append(_read_state(state))
            await super().update_message(message_id, content)

    log = await _drive(
        monkeypatch, RecordingClient(None, []), [(0.0, _delta("hi"))],
        crash_state_path=state, working_footer=FOOTER,
    )
    assert any(500 in [t.get("message_id") for t in snap] for snap in seen)
    assert _read_state(state) == []


async def test_crash_marking_disabled_by_default(monkeypatch, tmp_path):
    """No path configured → no state file, no died edits, no error."""
    log = await _drive(monkeypatch, _StateClient(None, []),
                       [(0.0, _delta("hi"))], died_message=DIED)
    assert _edits(log) == ["hi...", "hi"]  # only this turn's own edits
