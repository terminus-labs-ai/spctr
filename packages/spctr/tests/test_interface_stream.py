"""AC2 — with ``"stream": true`` the endpoint responds ``text/event-stream``,
emits content chunks and terminates with ``[DONE]`` (FR-1, afterlife-55).

Also proven here: companion markup is stripped from streamed deltas even
when a tag straddles delta boundaries; a failing turn discloses nothing;
a client disconnect mid-stream leaves the turn running server-side and
the server keeps serving (FR-4, spctr-192 — reverses the afterlife-55
AC2-r2 pin, which is revised below per the spec's declared legacy impact).
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from spctr.events import AgentDone, AgentTextDelta
from spctr.interface.agent_adapter import RuntimeTurnRunner
from spctr.interface.config import ServeConfig
from spctr.interface.markup import StreamingMarkupStripper
from spctr.interface.server import create_app

_AUTH = {"Authorization": "Bearer test-token"}
_URL = "/v1/chat/completions"

# Marker that must never reach a client, whatever the agent raised.
_TURN_FAILURE_MARKER = "secret-agent-internal-detail"


class ScriptedStreamingSession:
    """Fake agent at the SR2 boundary replaying scripted text deltas."""

    def __init__(self, deltas: list[str]) -> None:
        self.deltas = list(deltas)
        self.received: list[str] = []

    async def stream_message(
        self, text: str, images: list[Any] | None = None
    ):
        self.received.append(text)
        for delta in self.deltas:
            yield AgentTextDelta(text=delta)
        yield AgentDone(tool_calls_executed=0)


class ExplodingStreamingSession:
    """Streams a partial delta, then fails like a real turn can."""

    def __init__(self) -> None:
        self.received: list[str] = []

    async def stream_message(
        self, text: str, images: list[Any] | None = None
    ):
        self.received.append(text)
        yield AgentTextDelta(text="partial ")
        raise RuntimeError(_TURN_FAILURE_MARKER)


class HangingStreamingSession:
    """A turn that stalls mid-stream, like a slow tool call.

    Observes its own teardown: ``cancelled`` and ``generator_closed``
    become true only if the server tore the run down, and the inner task
    (standing in for work the real session drives) must not outlive it.
    """

    def __init__(self) -> None:
        self.received: list[str] = []
        self.cancelled = False
        self.generator_closed = False
        self.inner_task: asyncio.Task | None = None

    async def stream_message(
        self, text: str, images: list[Any] | None = None
    ):
        self.received.append(text)
        # Only the interrupted turn stalls; a later turn on the same
        # session (the server keeps serving) completes normally.
        try:
            yield AgentTextDelta(text="partial ")
            if len(self.received) > 1:
                yield AgentTextDelta(text="all good")
                return
            self.inner_task = asyncio.create_task(asyncio.sleep(60))
            try:
                await self.inner_task
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            yield AgentTextDelta(text="never streamed")
        finally:
            if self.inner_task is not None and not self.inner_task.done():
                self.inner_task.cancel()
            self.generator_closed = True


def _app(session) -> Any:
    config = ServeConfig(token="test-token")
    return create_app(
        config, session_factory=lambda frame_id: session, runner=RuntimeTurnRunner()
    )


@pytest.fixture
async def client():
    session = ScriptedStreamingSession(["Hello ", "there [[happy:0.8]]!"])
    async with TestClient(TestServer(_app(session))) as client:
        yield client


def _chat_body(text: str = "hi", **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "spctr",
        "messages": [{"role": "user", "content": text}],
    }
    body.update(extra)
    return body


def _sse_payloads(raw: str) -> list[str]:
    """The text after each ``data: `` line."""
    return [
        line[len("data: ") :]
        for line in raw.splitlines()
        if line.startswith("data: ")
    ]


# ---------------------------------------------------------------------------
# AC2-r1 — stream:true streams chunks and terminates with [DONE]
# ---------------------------------------------------------------------------


async def test_stream_true_responds_event_stream_with_chunks_and_done(client):
    response = await client.post(
        _URL, json=_chat_body("how did the build go?", stream=True), headers=_AUTH
    )
    assert response.status == 200
    assert response.headers["Content-Type"] == "text/event-stream"

    raw = await response.text()
    payloads = _sse_payloads(raw)
    # Terminates with the sentinel.
    assert payloads[-1] == "[DONE]"
    chunks = [json.loads(payload) for payload in payloads[:-1]]
    # At least one chunk carries delta content; the turn's text arrives
    # whole and markup-stripped across the chunks.
    contents = [chunk["choices"][0]["delta"].get("content") for chunk in chunks]
    assert "Hello " in contents
    assert "".join(c for c in contents if c) == "Hello there !"
    assert "[[" not in raw
    # OpenAI chunk shape throughout.
    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    assert all(chunk["id"].startswith("chatcmpl-") for chunk in chunks)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert all(
        chunk["choices"][0]["finish_reason"] is None for chunk in chunks[:-1]
    )
    assert chunks[-1]["choices"][0] == {
        "index": 0,
        "delta": {},
        "finish_reason": "stop",
    }


async def test_stream_strips_markup_split_across_deltas():
    session = ScriptedStreamingSession(["emo [[hap", "py:0.9]] rest"])
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.post(
            _URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        raw = await response.text()
    chunks = [json.loads(p) for p in _sse_payloads(raw)[:-1]]
    contents = [chunk["choices"][0]["delta"].get("content") for chunk in chunks]
    assert "".join(c for c in contents if c) == "emo  rest"


def test_streaming_stripper_boundary_cases():
    stripper = StreamingMarkupStripper()
    assert stripper.feed("") == ""
    # A lone trailing bracket is held until it can be judged.
    assert stripper.feed("[") == ""
    assert stripper.feed("] ok") == "[] ok"
    assert stripper.flush() == ""
    # An unterminated tag at end of turn is released as literal text,
    # exactly like the non-streaming response leaves it.
    stripper = StreamingMarkupStripper()
    assert stripper.feed("a [[x") == "a "
    assert stripper.flush() == "[[x"


async def test_stream_true_still_requires_auth_and_valid_body(client):
    unauthenticated = await client.post(
        _URL, json=_chat_body("hi", stream=True)
    )
    assert unauthenticated.status == 401
    no_user_message = await client.post(
        _URL,
        json={"messages": [{"role": "user", "content": " "}], "stream": True},
        headers=_AUTH,
    )
    assert no_user_message.status == 400


# ---------------------------------------------------------------------------
# Failure inside the stream — configured message only, then [DONE]
# ---------------------------------------------------------------------------


async def test_failed_streaming_turn_discloses_nothing_and_still_finishes():
    session = ExplodingStreamingSession()
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.post(
            _URL, json=_chat_body("break", stream=True), headers=_AUTH
        )
        assert response.status == 200
        raw = await response.text()
        assert response.headers["Content-Type"] == "text/event-stream"
        assert _TURN_FAILURE_MARKER not in raw
        assert "secret" not in raw.lower()
        assert "The agent failed to complete this turn." in raw
        assert _sse_payloads(raw)[-1] == "[DONE]"


# ---------------------------------------------------------------------------
# AC2-r2 — REVISED per FR-4 (spctr-192): client disconnect mid-stream does
# NOT cancel the run; the turn continues server-side and the server keeps
# serving. (The old pin asserted disconnect-cancels-run; FR-4 reverses it.)
# ---------------------------------------------------------------------------


async def _until(predicate, timeout_s: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not predicate():
        assert loop.time() < deadline, "condition not met in time"
        await asyncio.sleep(0.01)


async def test_client_disconnect_mid_stream_turn_continues_and_server_keeps_serving():
    session = HangingStreamingSession()
    async with TestClient(TestServer(_app(session))) as client:
        response = await client.post(
            _URL, json=_chat_body("hi", stream=True), headers=_AUTH
        )
        assert response.status == 200
        # Read the stream's first frames, then walk away mid-turn.
        await response.content.readline()
        await response.content.readline()
        response.close()

        # FR-4: the turn is NOT cancelled server-side. The hub-owned task
        # keeps running; the session's generator is not closed by the
        # disconnect.
        await asyncio.sleep(0.2)
        assert not session.generator_closed
        assert not session.cancelled

        # The server keeps serving: a fresh request to a different session
        # completes normally. HangingStreamingSession stalls only on the
        # first call per session object; the followup (same object, new
        # frame) takes the non-stalling path and completes.
        followup = await client.post(
            _URL,
            json=_chat_body("still there?", stream=True),
            headers={**_AUTH, "X-Session-Id": "other"},
        )
        assert followup.status == 200
        followup_raw = await followup.text()
        assert _sse_payloads(followup_raw)[-1] == "[DONE]"

        # The first turn may have completed on its own by now (the session
        # object is shared and its stall logic is per-call). If it is still
        # in flight, interrupt it; otherwise the interrupt is a 409 no-op.
        # Either way the server keeps serving.
        interrupt = await client.post(
            "/v1/sessions/default/interrupt", headers=_AUTH
        )
        assert interrupt.status in (200, 409)
        if interrupt.status == 200:
            assert (await interrupt.json()) == {"interrupted": True}
            await _until(lambda: session.generator_closed)
            assert session.cancelled

        retry = await client.post(
            _URL, json=_chat_body("after interrupt", stream=True), headers=_AUTH
        )
        assert retry.status == 200
        retry_raw = await retry.text()
        assert _sse_payloads(retry_raw)[-1] == "[DONE]"
