"""spctr-180 — the attach stream: GET /v1/sessions/{key}/stream.

Case table rows AC1-r1..r4, AC2-r1..r4, AC6-r1..r2. The attach stream is
bearer-guarded SSE that replays the session's prior turns (history frame
from the SR2 store), then the in-flight turn's buffered events, then live
events, with per-session monotonic seq and Last-Event-ID resume.

Fakes stand at the TurnRunner / session seam; no services or credentials.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from spctr.core import TurnResult
from spctr.events import (
    AgentDone,
    AgentTextDelta,
    AgentThinkingDelta,
    AgentToolResult,
    AgentToolStart,
)
from spctr.interface.agent_adapter import RuntimeTurnRunner
from spctr.interface.config import ServeConfig
from spctr.interface.server import create_app
from spctr.interface.server import _HUB_KEY

_AUTH = {"Authorization": "Bearer test-token"}
_CHAT_URL = "/v1/chat/completions"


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


def _delta_count(hub: Any, session_key: str) -> int:
    """How many text_delta events the hub has buffered for this session."""
    state = hub.current_state(session_key)
    if state is None:
        return 0
    return sum(1 for e in state.buffer if e["type"] == "text_delta")


class GateSession:
    """Fake session whose turns wait on per-frame gates before emitting.

    Scripts are a flat list; each ``stream_message`` call consumes the
    next script and waits on its gate. A ``history`` attribute stands in
    for the SR2-loaded conversation. With ``drip=True``, each event in a
    turn waits on its own gate so the test can hold the turn in flight
    across a disconnect/reconnect.
    """

    def __init__(self, drip: bool = False) -> None:
        self.drip = drip
        self.frame_id = "openai-default"
        self.received: list[str] = []
        self.history: list[Any] = []
        self._scripts: list[list[Any]] = []
        self._gates: list[asyncio.Event] = []
        self._drip_gates: list[list[asyncio.Event]] = []
        self._count = 0

    def add_turn(self, events: list[Any]) -> asyncio.Event:
        """Script a turn; returns the gate it waits on before emitting."""
        self._scripts.append(events)
        index = len(self._scripts) - 1
        return self.gate_for(index)

    def add_drip_turn(self, events: list[Any]) -> tuple[asyncio.Event, list[asyncio.Event]]:
        """Script a drip turn: the turn waits on a gate, then each event
        waits on its own gate.

        Returns ``(turn_gate, event_gates)``. Set ``turn_gate`` to let the
        turn start, then set ``event_gates[i]`` one at a time to release
        each event while keeping the turn in flight.
        """
        self._scripts.append(events)
        index = len(self._scripts) - 1
        turn_gate = self.gate_for(index)
        event_gates = [asyncio.Event() for _ in events]
        self._drip_gates.append(event_gates)
        return turn_gate, event_gates

    def gate_for(self, index: int) -> asyncio.Event:
        gates = self._gates
        while len(gates) <= index:
            gates.append(asyncio.Event())
        return gates[index]

    async def stream_message(self, text: str, images: list[Any] | None = None):
        index = self._count
        self._count += 1
        self.received.append(text)
        gate = self.gate_for(index)
        events = self._scripts[index] if index < len(self._scripts) else [AgentTextDelta(text="final")]
        await gate.wait()
        drip_gates = None
        if self.drip and index < len(self._drip_gates):
            drip_gates = self._drip_gates[index]
        for i, event in enumerate(events):
            if drip_gates is not None and i < len(drip_gates):
                await drip_gates[i].wait()
            yield event
        yield AgentDone(tool_calls_executed=0)

    async def handle_user_message(self, text: str, images=None):
        parts: list[str] = []
        async for ev in self.stream_message(text, images):
            if isinstance(ev, AgentTextDelta):
                parts.append(ev.text)
        return TurnResult(text="".join(parts))


class _HistoryMessage:
    """A minimal SR2 Message stand-in: role + list of text blocks."""

    def __init__(self, role: str, text: str) -> None:
        self.role = role
        self.content = [_TextBlock(text)]


class _TextBlock:
    type = "text"

    def __init__(self, text: str) -> None:
        self.text = text


def _app(session: GateSession, token: str = "test-token"):
    def factory(frame_id: str):
        session.frame_id = frame_id
        return session

    return create_app(
        ServeConfig(token=token),
        session_factory=factory,
        runner=RuntimeTurnRunner(),
    )

async def _read_frames(response, limit: int, timeout_s: float = 5.0) -> list[dict[str, Any]]:
    """Read ``limit`` SSE frames from a stream response.

    Each frame is ``id: <seq>`` + ``data: {json}`` + blank line. Reads
    line-by-line so aiohttp's chunk boundaries cannot split a frame.
    Returns the parsed data payloads.
    """
    frames: list[dict[str, Any]] = []

    async def _collect():
        while len(frames) < limit:
            line = await response.content.readline()
            if not line:
                break
            text = line.decode().strip()
            if text.startswith("data: "):
                frames.append(json.loads(text[len("data: ") :]))

    await asyncio.wait_for(_collect(), timeout=timeout_s)
    return frames


async def _read_all(response, timeout_s: float = 5.0) -> list[dict[str, Any]]:
    """Read a stream response to EOF and parse every frame."""
    raw = await asyncio.wait_for(response.text(), timeout=timeout_s)
    return [
        json.loads(line[len("data: ") :])
        for line in raw.splitlines()
        if line.startswith("data: ")
    ]


# ---------------------------------------------------------------------------
# AC1 — two clients attached to one session key see the same turn live
# ---------------------------------------------------------------------------


async def test_ac1_r1_two_clients_see_same_turn_events_in_seq_order():
    """Two SSE clients attached to one session key each render a turn's
    text, thinking and tool events live, in seq order (AC1-r1)."""
    session = GateSession()
    gate = session.add_turn(
        [
            AgentTextDelta(text="Hello "),
            AgentThinkingDelta(text="thinking..."),
            AgentTextDelta(text="world"),
            AgentToolStart(tool_id="t1", name="lookup", input={"q": "x"}),
            AgentToolResult(tool_id="t1", name="lookup", content="result", is_error=False),
            AgentTextDelta(text=" done"),
        ]
    )
    async with TestClient(TestServer(_app(session))) as client:
        # Client A attaches first.
        resp_a = await client.get("/v1/sessions/default/stream", headers=_AUTH)
        assert resp_a.status == 200
        assert resp_a.headers["Content-Type"] == "text/event-stream"
        # Client B attaches to the same key.
        resp_b = await client.get("/v1/sessions/default/stream", headers=_AUTH)
        assert resp_b.status == 200
        # A POST drives the turn; both clients must see every event.
        post = await client.post(
            _CHAT_URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        assert post.status == 200
        gate.set()
        frames_a = await _read_frames(resp_a, 9)  # turn_start, user_message, 6 events, turn_end
        frames_b = await _read_frames(resp_b, 9)
        post.close()
        resp_a.close()
        resp_b.close()

    expected_types = [
        "turn_start", "user_message", "text_delta",
        "thinking", "text_delta", "tool_start", "tool_result", "text_delta",
        "turn_end",
    ]
    # Both clients see the same sequence of turn events.
    for frames in (frames_a, frames_b):
        types = [f["type"] for f in frames if f["type"] != "history"]
        assert types == expected_types, f"client saw {types}"
        seqs = [f["seq"] for f in frames if f["type"] != "history"]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        texts = [f.get("text", "") for f in frames if f["type"] == "text_delta"]
        assert "".join(texts) == "Hello world done"
        thinking = [f.get("text", "") for f in frames if f["type"] == "thinking"]
        assert "".join(thinking) == "thinking..."


async def test_ac1_r2_markup_stripped_on_hub_stream_across_delta_boundaries():
    """AC1-r2: companion markup straddling delta boundaries never escapes
    onto the attach stream (the streaming stripper applies on the hub)."""
    session = GateSession()
    gate = session.add_turn(
        [
            AgentTextDelta(text="emo [[hap"),
            AgentTextDelta(text="py:0.9]] rest"),
        ]
    )
    async with TestClient(TestServer(_app(session))) as client:
        resp = await client.get("/v1/sessions/default/stream", headers=_AUTH)
        post = await client.post(
            _CHAT_URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        gate.set()
        frames = await _read_frames(resp, 5)  # turn_start, user_message, 2 text_deltas, turn_end
        post.close()
        resp.close()
    raw_text = "".join(f.get("text", "") for f in frames if f["type"] == "text_delta")
    assert "[[" not in raw_text
    assert "]]" not in raw_text
    assert raw_text == "emo  rest"


async def test_ac1_r3_tool_start_and_result_carry_dataclass_fields():
    """AC1-r3: tool_start carries tool_id/name/input; tool_result carries
    tool_id/name and a short content summary with is_error."""
    session = GateSession()
    gate = session.add_turn(
        [
            AgentToolStart(tool_id="call-42", name="search", input={"q": "weather"}),
            AgentToolResult(
                tool_id="call-42", name="search",
                content="It is sunny in Berlin.", is_error=False,
            ),
        ]
    )
    async with TestClient(TestServer(_app(session))) as client:
        resp = await client.get("/v1/sessions/default/stream", headers=_AUTH)
        post = await client.post(
            _CHAT_URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        gate.set()
        frames = await _read_frames(resp, 5)  # turn_start, user_message, tool_start, tool_result, turn_end
        post.close()
        resp.close()
    tool_start = next(f for f in frames if f["type"] == "tool_start")
    assert tool_start["tool_id"] == "call-42"
    assert tool_start["name"] == "search"
    assert tool_start["input"] == {"q": "weather"}
    tool_result = next(f for f in frames if f["type"] == "tool_result")
    assert tool_result["tool_id"] == "call-42"
    assert tool_result["name"] == "search"
    assert tool_result["summary"] == "It is sunny in Berlin."
    assert tool_result["is_error"] is False


async def test_ac1_r4_client_b_post_is_visible_to_client_a():
    """AC1-r4: client B POSTs while client A is attached; A receives B's
    user_message followed by the turn's events."""
    session = GateSession()
    gate = session.add_turn([AgentTextDelta(text="reply from B")])
    async with TestClient(TestServer(_app(session))) as client:
        # Client A attaches and waits.
        resp_a = await client.get("/v1/sessions/default/stream", headers=_AUTH)
        # Client B (a separate request) sends the message.
        post_b = await client.post(
            _CHAT_URL, json=_chat_body("hello from B", stream=True), headers=_AUTH
        )
        gate.set()
        frames_a = await _read_frames(resp_a, 4)  # turn_start, user_message, text_delta, turn_end
        post_b.close()
        resp_a.close()
    types = [f["type"] for f in frames_a if f["type"] != "history"]
    assert types == ["turn_start", "user_message", "text_delta", "turn_end"][:len(types)]
    user_msg = next(f for f in frames_a if f["type"] == "user_message")
    assert user_msg["text"] == "hello from B"
    texts = [f.get("text", "") for f in frames_a if f["type"] == "text_delta"]
    assert "".join(texts) == "reply from B"


# ---------------------------------------------------------------------------
# AC2 — replay, history frame, Last-Event-ID resume
# ---------------------------------------------------------------------------


async def test_ac2_r1_attach_mid_turn_gets_history_then_buffer_then_live():
    """AC2-r1: attach mid-turn to a session with prior turns; history frame
    first, then the in-flight turn's buffered events, then live, seq-ordered."""
    session = GateSession()
    session.history = [
        _HistoryMessage("user", "first question"),
        _HistoryMessage("assistant", "first answer"),
    ]
    gate = session.add_turn(
        [AgentTextDelta(text="part one "), AgentTextDelta(text="part two")]
    )
    async with TestClient(TestServer(_app(session))) as client:
        # Start a turn via POST so it is in flight.
        post = await client.post(
            _CHAT_URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        # Let the turn start (turn_start + user_message published).
        await _until(lambda: session.received == ["hi"])
        # Attach mid-turn, before the gate opens.
        resp = await client.get("/v1/sessions/default/stream", headers=_AUTH)
        gate.set()
        frames = await _read_frames(resp, 6)  # history + turn_start, user_message, 2 text_deltas, turn_end
        post.close()
        resp.close()
    # History frame is first and carries the prior turns.
    assert frames[0]["type"] == "history"
    assert frames[0]["messages"] == [
        {"role": "user", "text": "first question"},
        {"role": "assistant", "text": "first answer"},
    ]
    rest = frames[1:]
    types = [f["type"] for f in rest]
    assert types == ["turn_start", "user_message", "text_delta", "text_delta", "turn_end"]
    seqs = [f["seq"] for f in rest]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    texts = [f.get("text", "") for f in rest if f["type"] == "text_delta"]
    assert "".join(texts) == "part one part two"


async def test_ac2_r2_reconnect_with_last_event_id_resumes_without_duplicates():
    """AC2-r2: disconnect mid-turn, reconnect with Last-Event-ID=<seq>;
    the stream resumes at seq+1 with no duplicate events."""
    session = GateSession(drip=True)
    turn_gate, drip_gates = session.add_drip_turn(
        [AgentTextDelta(text="alpha "), AgentTextDelta(text="beta "), AgentTextDelta(text="gamma")]
    )
    async with TestClient(TestServer(_app(session))) as client:
        post = await client.post(
            _CHAT_URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        await _until(lambda: session.received == ["hi"])
        # Attach first (sees the buffered turn_start + user_message).
        resp1 = await client.get("/v1/sessions/default/stream", headers=_AUTH)
        # Start the turn and release the first delta only.
        turn_gate.set()
        drip_gates[0].set()
        hub = client.server.app[_HUB_KEY]
        await _until(lambda: _delta_count(hub, "default") >= 1)
        # Read the first three frames, then disconnect mid-turn.
        frames1 = await _read_frames(resp1, 3)  # turn_start, user_message, first delta
        resp1.close()
        last_seq = max(f["seq"] for f in frames1)
        # Reconnect with Last-Event-ID = last seen seq.
        resp2 = await client.get(
            "/v1/sessions/default/stream",
            headers={**_AUTH, "Last-Event-ID": str(last_seq)},
        )
        # Release the remaining deltas.
        drip_gates[1].set()
        drip_gates[2].set()
        frames2 = await _read_frames(resp2, 3)  # 2nd delta, 3rd delta, turn_end
        post.close()
        resp2.close()
    # No duplicates: every seq in the second stream is > last_seq.
    seqs2 = [f["seq"] for f in frames2]
    assert all(s > last_seq for s in seqs2), f"duplicate seqs: {seqs2} vs {last_seq}"
    # The remaining text arrives exactly once across both streams.
    all_texts = [
        f.get("text", "")
        for f in frames1 + frames2
        if f["type"] == "text_delta"
    ]
    assert "".join(all_texts) == "alpha beta gamma"


async def test_ac2_r3_reconnect_with_old_last_event_id_gets_history_and_full_buffer():
    """AC2-r3: reconnect with a Last-Event-ID older than the current turn;
    history + the full current-turn buffer, no duplicates."""
    session = GateSession()
    session.history = [_HistoryMessage("user", "prior"), _HistoryMessage("assistant", "prior reply")]
    gate = session.add_turn([AgentTextDelta(text="current turn text")])
    async with TestClient(TestServer(_app(session))) as client:
        post = await client.post(
            _CHAT_URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        await _until(lambda: session.received == ["hi"])
        # Reconnect with Last-Event-ID=0: older than the current turn.
        resp = await client.get(
            "/v1/sessions/default/stream",
            headers={**_AUTH, "Last-Event-ID": "0"},
        )
        gate.set()
        frames = await _read_frames(resp, 5)  # history + turn_start, user_message, text_delta, turn_end
        post.close()
        resp.close()
    assert frames[0]["type"] == "history"
    assert frames[0]["messages"] == [
        {"role": "user", "text": "prior"},
        {"role": "assistant", "text": "prior reply"},
    ]
    types = [f["type"] for f in frames[1:]]
    assert types == ["turn_start", "user_message", "text_delta", "turn_end"]
    seqs = [f["seq"] for f in frames[1:]]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


async def test_ac2_r4_attach_to_fresh_session_key_gets_empty_history_then_live():
    """AC2-r4: attach to a fresh session key; empty history, then live only."""
    session = GateSession(drip=True)
    turn_gate, drip_gates = session.add_drip_turn([AgentTextDelta(text="live only")])
    async with TestClient(TestServer(_app(session))) as client:
        resp = await client.get("/v1/sessions/brand-new/stream", headers=_AUTH)
        # Drive a turn on the same session key.
        post = await client.post(
            _CHAT_URL,
            json=_chat_body("hi", stream=True),
            headers={**_AUTH, "X-Session-Id": "brand-new"},
        )
        await _until(lambda: session.received == ["hi"])
        turn_gate.set()
        drip_gates[0].set()
        frames = await _read_frames(resp, 4)  # turn_start, user_message, text_delta, turn_end
        post.close()
        resp.close()
    # No history frame (empty history is omitted, or present but empty).
    non_history = [f for f in frames if f["type"] != "history"]
    if frames and frames[0]["type"] == "history":
        assert frames[0]["messages"] == []
    types = [f["type"] for f in non_history]
    assert types == ["turn_start", "user_message", "text_delta", "turn_end"]
    texts = [f.get("text", "") for f in non_history if f["type"] == "text_delta"]
    assert "".join(texts) == "live only"


# ---------------------------------------------------------------------------
# AC6 — auth on the new routes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
async def test_ac6_r1_stream_requires_bearer_token(headers):
    """AC6-r1: GET stream with a missing or wrong bearer token returns 401
    with the configured unauthorized_error body."""
    session = GateSession()
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.get("/v1/sessions/default/stream", headers=headers)
        assert response.status == 401
        body = await response.json()
        assert body["error"]["message"] == "Invalid or missing API key."
        assert body["error"]["type"] == "authentication_error"


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
async def test_ac6_r1_interrupt_requires_bearer_token(headers):
    """AC6-r1: POST interrupt with a missing or wrong bearer token returns
    401 with the configured unauthorized_error body."""
    session = GateSession()
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.post("/v1/sessions/default/interrupt", headers=headers)
        assert response.status == 401
        body = await response.json()
        assert body["error"]["message"] == "Invalid or missing API key."


async def test_ac6_r2_no_token_configured_fails_closed_on_all_routes():
    """AC6-r2: with no token configured, every route fails closed (401)."""
    session = GateSession()
    async with TestClient(TestServer(_app(session, token=""))) as client:
        stream = await client.get("/v1/sessions/default/stream")
        assert stream.status == 401
        interrupt = await client.post("/v1/sessions/default/interrupt")
        assert interrupt.status == 401
        chat = await client.post(_CHAT_URL, json=_chat_body("hi"))
        assert chat.status == 401
        for response in (stream, interrupt, chat):
            body = await response.json()
            assert body["error"]["message"] == "Invalid or missing API key."
