"""AC3/AC4/AC5 — hub-owned turns, replay, interrupt and the per-session guard.

The fake session records completed turns itself, standing in for SR2's
persistent conversation history.  The hub remains the real producer for
these in-process subscriber tests.
"""
from __future__ import annotations

import asyncio
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
from spctr.core import TurnResult
from spctr.events import AgentDone, AgentTextDelta
from spctr.interface.agent_adapter import RuntimeTurnRunner
from spctr.interface.config import ServeConfig
from spctr.interface.hub import SessionHub, TurnBusyError
from spctr.interface.server import _HUB_KEY, create_app

_AUTH = {"Authorization": "Bearer test-token"}
_CHAT_URL = "/v1/chat/completions"
_INTERRUPT_URL = "/v1/sessions/{key}/interrupt"
_FAILURE_MARKER = "secret-agent-internal-detail"


class HubSession:
    """A controllable fake at the real TurnRunner/session seam."""

    def __init__(self) -> None:
        self.received: list[str] = []
        self.history: list[dict[str, str]] = []
        self.release = asyncio.Event()
        self.release.set()
        self.started = asyncio.Event()
        self.finished = 0
        self.cancelled = 0

    async def stream_message(self, text: str, images: list[Any] | None = None):
        self.received.append(text)
        self.started.set()
        try:
            yield AgentTextDelta(text="partial ")
            await self.release.wait()
            yield AgentTextDelta(text="finished")
            yield AgentDone(tool_calls_executed=0)
        except asyncio.CancelledError:
            self.cancelled += 1
            # AC4: partial output already emitted remains in SR2 history.
            self.history.extend(
                [
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": "partial "},
                ]
            )
            raise
        else:
            self.history.extend(
                [
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": "partial finished"},
                ]
            )
            self.finished += 1

    async def handle_user_message(
        self, text: str, images: list[Any] | None = None
    ) -> TurnResult:
        self.received.append(text)
        self.history.extend(
            [
                {"role": "user", "content": text},
                {"role": "assistant", "content": "sync reply"},
            ]
        )
        return TurnResult(text="sync reply")


class ExplodingSession:
    def __init__(self, failures: int = 1) -> None:
        self.calls = 0
        self.failures = failures

    async def stream_message(self, text: str, images: list[Any] | None = None):
        self.calls += 1
        if self.calls <= self.failures:
            yield AgentTextDelta(text="before failure")
            raise RuntimeError(_FAILURE_MARKER)
        # A later send succeeds: the agent recovered and produced final text.
        yield AgentTextDelta(text="recovered reply")
        yield AgentDone(tool_calls_executed=0)


class SyncSession:
    def __init__(self) -> None:
        self.received: list[str] = []
        self.history: list[dict[str, str]] = []

    async def handle_user_message(
        self, text: str, images: list[Any] | None = None
    ) -> TurnResult:
        self.received.append(text)
        self.history.extend(
            [
                {"role": "user", "content": text},
                {"role": "assistant", "content": f"reply to {text}"},
            ]
        )
        return TurnResult(text=f"reply to {text}")


def _app(session: Any, sessions: dict[str, Any] | None = None):
    by_frame: dict[str, Any] = sessions if sessions is not None else {}

    def factory(frame_id: str) -> Any:
        return by_frame.setdefault(frame_id, session)

    return create_app(
        ServeConfig(token="test-token"),
        session_factory=factory,
        runner=RuntimeTurnRunner(),
    )


def _body(text: str = "hello", stream: bool = False) -> dict[str, Any]:
    return {
        "messages": [{"role": "user", "content": text}],
        "stream": stream,
    }


async def _events(hub: SessionHub, key: str) -> list[dict[str, Any]]:
    return [event async for event in hub.subscribe(key)]


async def _wait_for(predicate, timeout_s: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not predicate():
        assert loop.time() < deadline, "condition not met in time"
        await asyncio.sleep(0.005)


# ---------------------------------------------------------------------------
# AC3-r1/r2 — disconnect leaves the turn running; late subscribers replay it
# ---------------------------------------------------------------------------


async def test_disconnect_leaves_turn_running_and_late_subscriber_replays_it():
    session = HubSession()
    session.release.clear()
    app = _app(session)
    hub = app[_HUB_KEY]
    async with TestClient(TestServer(app)) as client:
        response = await client.post(
            _CHAT_URL, json=_body("first", stream=True), headers=_AUTH
        )
        assert response.status == 200
        await response.content.readline()
        await response.content.readline()
        response.close()
        await asyncio.wait_for(session.started.wait(), timeout=2)
        await asyncio.sleep(0.05)
        assert not session.cancelled
        assert hub.in_flight("default")

        session.release.set()
        await _wait_for(lambda: session.finished == 1)
        assert not hub.in_flight("default")
        assert session.history[-1] == {
            "role": "assistant",
            "content": "partial finished",
        }

        replay = await _events(hub, "default")
        assert [event["seq"] for event in replay] == list(
            range(1, len(replay) + 1)
        )
        assert [event["type"] for event in replay] == [
            "user_message",
            "turn_start",
            "text_delta",
            "text_delta",
            "turn_end",
        ]
        assert replay[-1]["text"] == "partial finished"
        assert replay[-1]["status"] == "completed"

        # A fresh request still works after the disconnected requester.
        followup = await client.post(
            _CHAT_URL, json=_body("second"), headers=_AUTH
        )
        assert followup.status == 200
        assert (await followup.json())["choices"][0]["message"]["content"] == (
            "partial finished"
        )


async def test_failed_turn_after_disconnect_has_no_orphan_and_next_send_works(
    caplog,
):
    session = ExplodingSession()
    app = _app(session)
    hub = app[_HUB_KEY]
    async with TestClient(TestServer(app)) as client:
        response = await client.post(
            _CHAT_URL, json=_body("break", stream=True), headers=_AUTH
        )
        assert response.status == 200
        await response.content.readline()
        await response.content.readline()
        response.close()
        await _wait_for(lambda: not hub.in_flight("default"))

        replay = await _events(hub, "default")
        assert replay[-1]["type"] == "turn_end"
        assert replay[-1]["status"] == "error"
        assert replay[-1]["text"] == "before failure"
        assert _FAILURE_MARKER not in str(replay)
        assert _FAILURE_MARKER in caplog.text

        # The first turn failed server-side, but the next send now SUCCEEDS:
        # the guard cleared and the runner produced a final answer (AC3-r3).
        followup = await client.post(
            _CHAT_URL, json=_body("again"), headers=_AUTH
        )
        assert followup.status == 200
        assert (await followup.json())["choices"][0]["message"]["content"] == (
            "recovered reply"
        )
        assert session.calls == 2
        assert _FAILURE_MARKER not in await followup.text()


# ---------------------------------------------------------------------------
# AC4-r1..r4 — explicit interrupt semantics
# ---------------------------------------------------------------------------


async def test_interrupt_ends_turn_preserves_partial_output_and_allows_next_send():
    session = HubSession()
    session.release.clear()
    app = _app(session)
    hub = app[_HUB_KEY]
    async with TestClient(TestServer(app)) as client:
        streaming = await client.post(
            _CHAT_URL, json=_body("first", stream=True), headers=_AUTH
        )
        assert streaming.status == 200
        await streaming.content.readline()
        await streaming.content.readline()
        await asyncio.wait_for(session.started.wait(), timeout=2)

        interrupted = await client.post(
            _INTERRUPT_URL.format(key="default"), headers=_AUTH
        )
        assert interrupted.status == 200
        assert await interrupted.json() == {"interrupted": True}
        await streaming.text()
        assert session.cancelled == 1
        assert not hub.in_flight("default")

        replay = await _events(hub, "default")
        assert replay[-1]["type"] == "turn_end"
        assert replay[-1]["status"] == "interrupted"
        assert replay[-1]["text"] == "partial "
        assert [event["text"] for event in replay if event["type"] == "text_delta"] == [
            "partial "
        ]

        # The next send succeeds.  Release it so the test does not hang.
        session.release.set()
        followup = await client.post(
            _CHAT_URL, json=_body("next"), headers=_AUTH
        )
        assert followup.status == 200
        assert session.received == ["first", "next"]
        assert session.history[0:2] == [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "partial "},
        ]


async def test_interrupt_without_turn_is_409_and_requires_auth():
    session = HubSession()
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.post(
            _INTERRUPT_URL.format(key="default"), headers=_AUTH
        )
        assert response.status == 409
        assert await response.json() == {
            "error": {
                "message": "No turn is in flight for session default.",
                "type": "invalid_request_error",
            }
        }
        unauthorized = await client.post(
            _INTERRUPT_URL.format(key="default")
        )
        assert unauthorized.status == 401


async def test_concurrent_interrupts_have_exactly_one_winner():
    session = HubSession()
    session.release.clear()
    app = _app(session)
    hub = app[_HUB_KEY]
    async with TestClient(TestServer(app)) as client:
        streaming = await client.post(
            _CHAT_URL, json=_body("first", stream=True), headers=_AUTH
        )
        await streaming.content.readline()
        await streaming.content.readline()
        await asyncio.wait_for(session.started.wait(), timeout=2)
        first, second = await asyncio.gather(
            client.post(_INTERRUPT_URL.format(key="default"), headers=_AUTH),
            client.post(_INTERRUPT_URL.format(key="default"), headers=_AUTH),
        )
        assert sorted([first.status, second.status]) == [200, 409]
        assert session.cancelled == 1
        await streaming.text()


async def test_interrupt_racing_completion_never_reports_both_outcomes():
    session = HubSession()
    app = _app(session)
    hub = app[_HUB_KEY]
    async with TestClient(TestServer(app)) as client:
        for _ in range(10):
            response = await client.post(
                _CHAT_URL, json=_body("quick", stream=True), headers=_AUTH
            )
            # Let the producer and the interrupt request race at the same
            # event-loop turn rather than waiting for completion first.
            interrupt_task = asyncio.create_task(
                client.post(_INTERRUPT_URL.format(key="default"), headers=_AUTH)
            )
            await response.text()
            interrupt = await interrupt_task
            assert interrupt.status in {200, 409}
            replay = await _events(hub, "default")
            ends = [event for event in replay if event["type"] == "turn_end"]
            assert len(ends) == 1
            if interrupt.status == 200:
                assert ends[0]["status"] == "interrupted"
            else:
                assert ends[0]["status"] == "completed"


async def test_interrupt_immediately_after_start_turn_still_publishes_turn_end():
    """AC4 pre-start window: interrupt before _run_turn's first step.

    ``start_turn`` creates the task but does not yield to the loop, so an
    immediate ``interrupt`` cancels it before its coroutine ever enters.
    A subscriber must still receive exactly one terminal turn_end.
    """
    session = HubSession()
    session.release.clear()
    hub = SessionHub()
    runner = RuntimeTurnRunner()
    events_task = asyncio.create_task(_events(hub, "direct"))
    await hub.start_turn("direct", session, runner, "hello")
    # No await between start and interrupt: the pre-start cancellation window.
    assert await hub.interrupt("direct") is True
    assert not hub.in_flight("direct")
    events = await asyncio.wait_for(events_task, timeout=2)
    ends = [event for event in events if event["type"] == "turn_end"]
    assert len(ends) == 1
    assert ends[0]["status"] == "interrupted"
    assert [event["type"] for event in events] == [
        "user_message",
        "turn_start",
        "turn_end",
    ]
    # The next send succeeds after the pre-start interrupt.
    session.release.set()
    await hub.start_turn("direct", session, runner, "next")
    events = await asyncio.wait_for(_events(hub, "direct"), timeout=2)
    assert events[-1]["type"] == "turn_end"
    assert events[-1]["status"] == "completed"
    await hub.aclose()


# ---------------------------------------------------------------------------
# AC5-r1..r3 — the send guard is per-session and clears with the turn
# ---------------------------------------------------------------------------


async def test_second_send_gets_409_without_disturbing_running_turn():
    session = HubSession()
    session.release.clear()
    app = _app(session)
    async with TestClient(TestServer(app)) as client:
        first = await client.post(
            _CHAT_URL, json=_body("first", stream=True), headers=_AUTH
        )
        await first.content.readline()
        await first.content.readline()
        await asyncio.wait_for(session.started.wait(), timeout=2)

        second = await client.post(
            _CHAT_URL, json=_body("second"), headers=_AUTH
        )
        assert second.status == 409
        assert await second.json() == {
            "error": {
                "message": "A turn is already in flight for session default.",
                "type": "invalid_request_error",
            }
        }
        assert session.received == ["first"]

        # The original stream is still live and completes normally.
        session.release.set()
        raw = await first.text()
        assert "partial " in raw
        assert "finished" in raw
        assert raw.rstrip().endswith("data: [DONE]")
        assert session.finished == 1

        # Once it ends, the same session accepts another send (AC5-r3).
        followup = await client.post(
            _CHAT_URL, json=_body("third"), headers=_AUTH
        )
        assert followup.status == 200
        assert session.received == ["first", "third"]


async def test_guard_is_per_session():
    default = HubSession()
    other = HubSession()
    default.release.clear()
    sessions = {
        "openai-default": default,
        "openai-other": other,
    }
    app = _app(default, sessions)
    async with TestClient(TestServer(app)) as client:
        first = await client.post(
            _CHAT_URL, json=_body("first", stream=True), headers=_AUTH
        )
        await first.content.readline()
        await first.content.readline()
        await asyncio.wait_for(default.started.wait(), timeout=2)

        response = await client.post(
            _CHAT_URL,
            json=_body("other"),
            headers={**_AUTH, "X-Session-Id": "other"},
        )
        assert response.status == 200
        assert (await response.json())["choices"][0]["message"]["content"] == (
            "partial finished"
        )
        assert other.received == ["other"]
        assert default.received == ["first"]

        default.release.set()
        await first.text()


async def test_hub_start_turn_rejects_busy_and_supports_direct_subscribers():
    session = HubSession()
    session.release.clear()
    hub = SessionHub()
    runner = RuntimeTurnRunner()
    await hub.start_turn("direct", session, runner, "hello")
    try:
        try:
            await hub.start_turn("direct", session, runner, "busy")
        except TurnBusyError:
            pass
        else:
            raise AssertionError("a busy session accepted a second turn")
        await asyncio.sleep(0)
        assert session.received == ["hello"]
        events_task = asyncio.create_task(_events(hub, "direct"))
        session.release.set()
        events = await asyncio.wait_for(events_task, timeout=2)
        assert events[-1]["status"] == "completed"
        assert session.history[-1]["content"] == "partial finished"
    finally:
        session.release.set()
        await hub.aclose()


async def test_reentrant_next_send_on_turn_end_keeps_replacement_final_text():
    """A done callback from the old turn cannot terminate its replacement."""
    session = SyncSession()
    hub = SessionHub()
    runner = RuntimeTurnRunner()
    first_events: list[dict[str, Any]] = []

    async def reentrant_subscriber() -> None:
        async for event in hub.subscribe("direct"):
            first_events.append(event)
            if event["type"] == "turn_end":
                await hub.start_turn("direct", session, runner, "next")
                return

    subscriber = asyncio.create_task(reentrant_subscriber())
    await asyncio.sleep(0)  # Register before the first turn starts.
    await hub.start_turn("direct", session, runner, "first")
    await asyncio.wait_for(subscriber, timeout=2)

    replay = await asyncio.wait_for(_events(hub, "direct"), timeout=2)
    assert [event["type"] for event in replay] == [
        "user_message",
        "turn_start",
        "text_delta",
        "turn_end",
    ]
    assert replay[-1]["text"] == "reply to next"
    assert len([event for event in replay if event["type"] == "turn_end"]) == 1
    assert first_events[-1]["text"] == "reply to first"
    await hub.aclose()


async def test_sync_only_runner_seam_still_produces_final_text():
    session = SyncSession()
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.post(
            _CHAT_URL, json=_body("hello"), headers=_AUTH
        )
        assert response.status == 200
        assert (await response.json())["choices"][0]["message"]["content"] == (
            "reply to hello"
        )
        assert session.history[-1]["content"] == "reply to hello"
