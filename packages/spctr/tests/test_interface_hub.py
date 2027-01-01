"""spctr-192 — hub lifecycle: turn survival, interrupt, 409 send-guard,
and turn-scoped terminal publication (TS-1/TS-2).

Case table rows AC3-r1..r3, AC4-r1..r4, AC5-r1..r3, TS-1, TS-2.
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from spctr.core import TurnResult
from spctr.events import AgentDone, AgentTextDelta
from spctr.interface.agent_adapter import RuntimeTurnRunner
from spctr.interface.config import ServeConfig
from spctr.interface.server import create_app

_AUTH = {"Authorization": "Bearer test-token"}
_URL = "/v1/chat/completions"


def _chat_body(text: str = "hi", **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "spctr",
        "messages": [{"role": "user", "content": text}],
    }
    body.update(extra)
    return body


async def _until(predicate, timeout_s: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not predicate():
        assert loop.time() < deadline, "condition not met in time"
        await asyncio.sleep(0.01)


class ControlledSession:
    """Fake agent whose turns are driven by test-controlled events.

    Each ``stream_message`` call waits on a per-frame-id gate before
    emitting its scripted deltas, so the test can hold a turn in flight,
    disconnect the requester, interrupt, etc. Gates and scripts are
    keyed by frame id so different session keys are independent.
    """

    def __init__(self, scripts: list[list[str]] | None = None) -> None:
        # Default scripts for the "openai-default" frame; other frames
        # start empty and the test adds turns via add_turn.
        self._default_scripts = scripts or [["final text"]]
        self.received: list[str] = []
        self._scripts: dict[str, list[list[str]]] = {}
        self._gates: dict[str, list[asyncio.Event]] = {}
        self._counts: dict[str, int] = {}
        self.cancelled_turns = 0
        self.closed_generators = 0

    def add_turn(self, deltas: list[str], frame_id: str = "openai-default") -> asyncio.Event:
        """Add a scripted turn. Returns the gate that turn will wait on.

        The default scripts (passed to the constructor) occupy indices
        0..n-1; ``add_turn`` appends after them. Gates are created lazily
        by ``gate_for`` so the returned gate is always the right one.
        """
        scripts = self._scripts.setdefault(frame_id, [])
        default_count = (
            len(self._default_scripts) if frame_id == "openai-default" else 0
        )
        index = default_count + len(scripts)
        scripts.append(deltas)
        return self.gate_for(index, frame_id)

    def gate_for(self, index: int, frame_id: str = "openai-default") -> asyncio.Event:
        gates = self._gates.setdefault(frame_id, [])
        while len(gates) <= index:
            gates.append(asyncio.Event())
        return gates[index]

    async def stream_message(self, text: str, images: list[Any] | None = None):
        frame_id = getattr(self, "frame_id", "openai-default")
        index = self._counts.get(frame_id, 0)
        self._counts[frame_id] = index + 1
        self.received.append(text)
        gate = self.gate_for(index, frame_id)
        default_count = (
            len(self._default_scripts) if frame_id == "openai-default" else 0
        )
        scripts = self._scripts.get(frame_id, [])
        # Default scripts occupy the first default_count indices; added
        # scripts follow.
        all_scripts = list(self._default_scripts) + scripts if frame_id == "openai-default" else scripts
        deltas = all_scripts[index] if index < len(all_scripts) else ["final"]
        try:
            await gate.wait()
            for delta in deltas:
                yield AgentTextDelta(text=delta)
            yield AgentDone(tool_calls_executed=0)
        except asyncio.CancelledError:
            self.cancelled_turns += 1
            raise
        finally:
            self.closed_generators += 1

    async def handle_user_message(self, text: str, images=None):
        # Sync path fallback: drive the stream to completion.
        parts: list[str] = []
        async for ev in self.stream_message(text, images):
            if isinstance(ev, AgentTextDelta):
                parts.append(ev.text)
        return TurnResult(text="".join(parts))


def _app(session: ControlledSession):
    config = ServeConfig(token="test-token")

    def factory(frame_id: str):
        session.frame_id = frame_id
        return session

    return create_app(
        config, session_factory=factory, runner=RuntimeTurnRunner()
    )


# ---------------------------------------------------------------------------
# AC3 — turn survives requester disconnect (FR-4)
# ---------------------------------------------------------------------------


async def test_ac3_r1_turn_continues_after_requester_disconnect():
    """Client disconnects mid-stream; the turn runs to completion and the
    server keeps serving."""
    session = ControlledSession([["partial "]])
    gate = session.gate_for(0)
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.post(
            _URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        assert response.status == 200
        await response.content.readline()
        await response.content.readline()
        response.close()
        # Let the handler notice the disconnect.
        await asyncio.sleep(0.2)
        # The turn is still running (gate not opened, not cancelled).
        assert session.cancelled_turns == 0
        # Open the gate: the turn completes server-side.
        gate.set()
        await _until(lambda: session.closed_generators >= 1)
        assert session.cancelled_turns == 0
        # Server keeps serving: a new send succeeds.
        gate2 = session.add_turn(["all good"], frame_id="openai-other")
        followup = await client.post(
            _URL,
            json=_chat_body("next", stream=True),
            headers={**_AUTH, "X-Session-Id": "other"},
        )
        assert followup.status == 200
        gate2.set()
        raw = await followup.text()
        assert 'data: [DONE]' in raw


async def test_ac3_r2_subscriber_after_completion_sees_buffered_events():
    """A subscriber attaches after the turn completed; the hub replays the
    completed turn's buffered events per hub replay semantics."""
    session = ControlledSession([["hello ", "world"]])
    hub_app = _app(session)
    async with TestClient(TestServer(hub_app)) as client:
        # Start a turn via the hub directly and let it complete.
        hub = hub_app[_HUB_KEY]
        state = await hub.start_turn(
            "default", session, RuntimeTurnRunner(), "hi"
        )
        session.gate_for(0).set()
        await state.done
        # Now subscribe: the buffer holds the completed turn's events.
        events: list[dict[str, Any]] = []
        subscription = hub.subscribe("default")
        for _ in range(5):  # turn_start, user_message, 2 text_deltas, turn_end
            event = await asyncio.wait_for(subscription.__anext__(), timeout=2)
            events.append(event)
            if event["type"] == "turn_end":
                break
        await subscription.aclose()
    types = [e["type"] for e in events]
    assert types == ["turn_start", "user_message", "text_delta", "text_delta", "turn_end"]
    texts = [e.get("text", "") for e in events if e["type"] == "text_delta"]
    assert "".join(texts) == "hello world"
    # Per-session monotonically increasing seq.
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


async def test_ac3_r3_turn_exception_after_requester_gone_next_send_succeeds():
    """The turn raises after the requester is gone: no orphaned task, the
    next send to the session succeeds."""

    class ExplodingSession:
        def __init__(self) -> None:
            self.calls = 0

        async def stream_message(self, text: str, images=None):
            self.calls += 1
            if self.calls == 1:
                yield AgentTextDelta(text="partial ")
                raise RuntimeError("boom-secret")
            yield AgentTextDelta(text="recovered")
            yield AgentDone(tool_calls_executed=0)

    session = ExplodingSession()
    config = ServeConfig(token="test-token")
    app = create_app(
        config, session_factory=lambda frame_id: session, runner=RuntimeTurnRunner()
    )
    async with TestClient(TestServer(app)) as client:
        response = await client.post(
            _URL, json=_chat_body("break", stream=True), headers=_AUTH
        )
        assert response.status == 200
        raw = await response.text()
        assert "boom-secret" not in raw
        assert "The agent failed to complete this turn." in raw
        # The next send to the same session succeeds.
        followup = await client.post(
            _URL, json=_chat_body("again", stream=True), headers=_AUTH
        )
        assert followup.status == 200
        raw2 = await followup.text()
        assert "recovered" in raw2
        assert "data: [DONE]" in raw2


# ---------------------------------------------------------------------------
# AC4 — interrupt (FR-5)
# ---------------------------------------------------------------------------


async def test_ac4_r1_interrupt_ends_turn_partial_output_kept_next_send_succeeds():
    session = ControlledSession([["partial output"]])
    gate = session.gate_for(0)
    async with TestClient(TestServer(_app(session))) as client:
        # Start a streaming turn and read the first frames.
        response = await client.post(
            _URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        assert response.status == 200
        await response.content.readline()
        await response.content.readline()
        # Interrupt while the turn is in flight (gate still closed).
        interrupt = await client.post("/v1/sessions/default/interrupt", headers=_AUTH)
        assert interrupt.status == 200
        assert (await interrupt.json()) == {"interrupted": True}
        await _until(lambda: session.cancelled_turns == 1)
        # The next send to the session succeeds. The interrupted turn was
        # turn index 0; the retry is turn index 1 on the same frame.
        # add_turn places the script at index 1 (the default scripts had
        # only index 0), and its gate is gates[1].
        session.add_turn(["after interrupt"], frame_id="openai-default")
        retry = await client.post(
            _URL, json=_chat_body("next", stream=True), headers=_AUTH
        )
        assert retry.status == 200
        session.gate_for(1).set()
        raw = await retry.text()
        assert "after interrupt" in raw
        assert "data: [DONE]" in raw


async def test_ac4_r2_interrupt_with_no_turn_in_flight_is_409():
    session = ControlledSession()
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.post("/v1/sessions/default/interrupt", headers=_AUTH)
        assert response.status == 409
        body = await response.json()
        assert body["error"]["type"] == "invalid_request_error"
        assert "no turn in flight" in body["error"]["message"].lower()


async def test_ac4_r3_two_concurrent_interrupts_exactly_one_200():
    session = ControlledSession([["slow"]])
    gate = session.gate_for(0)
    async with TestClient(TestServer(_app(session))) as client:
        # Start a turn in the background (don't await the response body).
        response = await client.post(
            _URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        assert response.status == 200
        await response.content.readline()
        await response.content.readline()
        # Two concurrent interrupts.
        results = await asyncio.gather(
            client.post("/v1/sessions/default/interrupt", headers=_AUTH),
            client.post("/v1/sessions/default/interrupt", headers=_AUTH),
        )
        statuses = sorted(r.status for r in results)
        assert statuses == [200, 409]
        await _until(lambda: session.cancelled_turns == 1)
        # Turn cancelled exactly once.
        assert session.cancelled_turns == 1
        response.close()
        gate.set()


async def test_ac4_r4_interrupt_racing_completion_never_both():
    """Interrupt racing turn completion: exactly one of turn-end or the
    409 no-turn response, never both; no crash."""
    session = ControlledSession([["fast"]])
    gate = session.gate_for(0)
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.post(
            _URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        assert response.status == 200
        await response.content.readline()
        await response.content.readline()
        # Open the gate and interrupt at the same time.
        gate.set()
        interrupt = await client.post("/v1/sessions/default/interrupt", headers=_AUTH)
        # Either the turn already ended (409) or the interrupt won (200).
        assert interrupt.status in (200, 409)
        if interrupt.status == 409:
            body = await interrupt.json()
            assert body["error"]["type"] == "invalid_request_error"
        response.close()
        # The server is still healthy.
        gate2 = session.add_turn(["ok"])
        followup = await client.post(
            _URL, json=_chat_body("next", stream=True), headers=_AUTH
        )
        assert followup.status == 200
        gate2.set()
        await followup.text()


# ---------------------------------------------------------------------------
# AC5 — single-flight send guard (FR-6)
# ---------------------------------------------------------------------------


async def test_ac5_r1_second_send_same_session_gets_409_and_turn_unaffected():
    session = ControlledSession([["turn one"]])
    gate = session.gate_for(0)
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.post(
            _URL, json=_chat_body("first", stream=True), headers=_AUTH
        )
        assert response.status == 200
        await response.content.readline()
        await response.content.readline()
        # Second send to the same session while the turn is in flight.
        second = await client.post(
            _URL, json=_chat_body("second", stream=True), headers=_AUTH
        )
        assert second.status == 409
        body = await second.json()
        assert body["error"]["type"] == "invalid_request_error"
        assert "default" in body["error"]["message"]
        # The running turn is undisturbed: only one turn started.
        assert session.received == ["first"]
        # Complete the first turn; it finishes normally.
        gate.set()
        raw = await response.text()
        assert "turn one" in raw
        assert "data: [DONE]" in raw


async def test_ac5_r2_send_to_different_session_is_not_guarded():
    session = ControlledSession([["slow"], ["fast"]])
    gate = session.gate_for(0)
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.post(
            _URL, json=_chat_body("first", stream=True), headers=_AUTH
        )
        assert response.status == 200
        await response.content.readline()
        await response.content.readline()
        # A send to a DIFFERENT session key proceeds normally. The fake
        # session is shared, so its second turn (index 1) is gated
        # separately; open it immediately.
        gate2 = session.add_turn(["other session done"], frame_id="openai-other")
        other = await client.post(
            _URL,
            json=_chat_body("other", stream=True),
            headers={**_AUTH, "X-Session-Id": "other"},
        )
        assert other.status == 200
        gate2.set()
        raw = await other.text()
        assert "other session done" in raw
        # The first turn is still in flight.
        assert not gate.is_set()
        response.close()
        gate.set()


async def test_ac5_r3_send_after_turn_ended_succeeds():
    session = ControlledSession([["first"], ["second"]])
    async with TestClient(TestServer(_app(session))) as client:
        first = await client.post(
            _URL, json=_chat_body("one", stream=True), headers=_AUTH
        )
        assert first.status == 200
        session.gate_for(0).set()
        await first.text()
        # The guard cleared with the turn: the next send succeeds.
        second = await client.post(
            _URL, json=_chat_body("two", stream=True), headers=_AUTH
        )
        assert second.status == 200
        session.gate_for(1).set()
        raw = await second.text()
        assert "second" in raw
        assert "data: [DONE]" in raw


# ---------------------------------------------------------------------------
# TS-1 / TS-2 — turn-scoped terminal publication
# ---------------------------------------------------------------------------


async def test_ts1_reentrant_turn_from_turn_end_subscriber_no_stale_turn_end():
    """TS-1: the next turn is started directly from a turn_end subscriber;
    the prior turn's late done callback fires late. The replacement turn's
    replay carries its final text; no stale empty turn_end lands in it."""
    session = ControlledSession([["turn one text"], ["turn two text"]])
    hub_app = _app(session)
    hub = hub_app[_HUB_KEY]
    runner = RuntimeTurnRunner()
    async with TestClient(TestServer(hub_app)) as client:
        events: list[dict[str, Any]] = []
        done = asyncio.Event()

        async def watcher():
            subscription = hub.subscribe("default")
            turn_count = 0
            async for event in subscription:
                events.append(event)
                if event["type"] == "turn_end":
                    turn_count += 1
                    if turn_count == 1:
                        # Start the next turn directly from the turn_end
                        # subscriber (reentrant start_turn).
                        state2 = await hub.start_turn(
                            "default", session, runner, "second"
                        )
                        session.gate_for(1).set()
                        await state2.done
                    elif turn_count == 2:
                        done.set()
                        break
            await subscription.aclose()

        watcher_task = asyncio.create_task(watcher())
        state1 = await hub.start_turn("default", session, runner, "first")
        session.gate_for(0).set()
        await asyncio.wait_for(done.wait(), timeout=5)
        await asyncio.wait_for(watcher_task, timeout=5)
        # Let any late done callback from turn 0 fire.
        await asyncio.sleep(0.1)

    # The replacement turn's events carry its own final text.
    turn2_text = [
        e["text"] for e in events
        if e.get("type") == "text_delta" and "turn two" in e.get("text", "")
    ]
    assert turn2_text, f"no turn-two text in events: {events}"
    # Exactly one turn_end per turn; no stale empty turn_end.
    turn_end_count = sum(1 for e in events if e["type"] == "turn_end")
    assert turn_end_count == 2, f"expected 2 turn_end events: {events}"
    # Seq is monotonically increasing across both turns.
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs)


async def test_ts2_prior_done_before_replacement_single_turn_end_no_duplicate():
    """TS-2: the prior done callback fires before any replacement turn
    starts; current behavior is unchanged (single turn_end, no duplicate)."""
    session = ControlledSession([["only turn"]])
    hub_app = _app(session)
    hub = hub_app[_HUB_KEY]
    runner = RuntimeTurnRunner()
    async with TestClient(TestServer(hub_app)) as client:
        events: list[dict[str, Any]] = []

        async def watcher():
            subscription = hub.subscribe("default")
            async for event in subscription:
                events.append(event)
                if event["type"] == "turn_end":
                    break
            await subscription.aclose()

        watcher_task = asyncio.create_task(watcher())
        state = await hub.start_turn("default", session, runner, "hi")
        session.gate_for(0).set()
        await asyncio.wait_for(state.done, timeout=5)
        await asyncio.wait_for(watcher_task, timeout=5)
        # Let any late done callback fire.
        await asyncio.sleep(0.1)

    turn_end_count = sum(1 for e in events if e["type"] == "turn_end")
    assert turn_end_count == 1, f"expected exactly 1 turn_end: {events}"
    types = [e["type"] for e in events]
    assert types == ["turn_start", "user_message", "text_delta", "turn_end"]


# Late import to avoid a circular import at module load.
from spctr.interface.server import _HUB_KEY  # noqa: E402
