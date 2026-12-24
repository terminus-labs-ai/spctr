"""spctr-88 FR 1-6 — numeric-anchor fallback for silent-empty history.

The client rows use a real loopback HTTP server. Its finite reply script is
consumed in request order; an unexpected extra request receives an error
instead of repeating the last reply. The consumer rows use the real
``ZulipClient`` and real ``ZulipInterface`` with only Agent/Session doubles.

AC -> case-row map
------------------
AC1 / AC1-r1: test_ac1_r1_empty_string_anchor_retries_one_bounded_numeric_window
AC2 / AC2-r1: test_ac2_r1_numeric_messages_are_returned_and_logged_once
AC3 / AC3-r1: test_ac3_r1_two_empty_answers_mean_exactly_two_requests
AC4 / AC4-r1: test_ac4_r1_owner_seed_consumes_numeric_history
              test_ac4_r1_cold_topic_restore_consumes_numeric_history
AC5 / AC5-r1: test_ac5_r1_nonempty_first_response_needs_no_fallback
              test_ac5_r1_transport_and_authentication_failures_do_not_retry
              test_ac5_r1_dropped_connection_does_not_retry
              test_ac5_r1_malformed_success_body_does_not_retry
              test_ac5_r1_seed_failure_stays_fail_open
              test_ac5_r1_probe_failure_still_blocks_the_turn

E2E-tests: no journeys declared
"""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import web
from spctr.events import AgentTextDelta
from spctr.interfaces.zulip import (
    ZulipAuthError,
    ZulipClient,
    ZulipConfig,
    ZulipCredentials,
    ZulipInterface,
    ZulipTransportError,
)
from spctr.interfaces.zulip.interface import TopicOwner
from sr2 import LoadResult

CHANNEL = 42
TOPIC = 'castle "plans" & next'
BOT_EMAIL = "miranda-bot@zulip.example"
API_KEY = "synthetic-anchor-fallback-key"
MESSAGES_PATH = "/api/v1/messages"
EXPECTED_NARROW = [
    {"operator": "channel", "operand": CHANNEL},
    {"operator": "topic", "operand": TOPIC},
]


def _message(message_id: int, content: str, *, sender_id: int = 8,
             sender_name: str = "Diego") -> dict[str, Any]:
    return {
        "id": message_id,
        "sender_id": sender_id,
        "sender_full_name": sender_name,
        "content": content,
        "timestamp": 1760000000 + message_id,
        "type": "stream",
        "stream_id": CHANNEL,
        "topic": TOPIC,
        "subject": TOPIC,
    }


def _success(messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {"result": "success", "msg": "", "messages": messages}


def _numeric_anchor(value: str) -> bool:
    try:
        return int(value) >= 0
    except ValueError:
        return False


async def _start_server(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app, handle_signals=False)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    assert site._server is not None
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


class _Loopback:
    """Finite Zulip replies, with request recording and reply/edit routes."""

    def __init__(self, replies: list[dict[str, Any] | bytes | Exception]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, str]] = []
        self.sends: list[dict[str, str]] = []
        self.runner: web.AppRunner | None = None
        self.url = ""

    async def start(self) -> None:
        app = web.Application()

        async def history(request: web.Request) -> web.Response:
            assert request.path == MESSAGES_PATH
            self.requests.append(dict(request.query))
            if not self.replies:
                return web.json_response(
                    {"result": "error", "msg": "unexpected extra history request"},
                    status=500,
                )
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                # Match the existing loopback harness's real disconnect.
                raise RuntimeError("simulated connection drop")  # noqa: TRY004
            if isinstance(reply, bytes):
                return web.Response(body=reply, content_type="application/json")
            return web.json_response(reply)

        async def send(request: web.Request) -> web.Response:
            self.sends.append(dict(await request.post()))
            return web.json_response(
                {"id": len(self.sends), "result": "success", "msg": ""}
            )

        async def edit(request: web.Request) -> web.Response:
            return web.json_response({"result": "success", "msg": ""})

        app.router.add_get(MESSAGES_PATH, history)
        app.router.add_post(MESSAGES_PATH, send)
        app.router.add_patch(f"{MESSAGES_PATH}/{{message_id}}", edit)
        self.runner, self.url = await _start_server(app)

    async def stop(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()


@pytest.fixture
async def loopback():
    servers: list[_Loopback] = []

    async def make(replies: list[dict[str, Any] | bytes | Exception]) -> _Loopback:
        server = _Loopback(replies)
        await server.start()
        servers.append(server)
        return server

    yield make
    for server in servers:
        await server.stop()


@pytest.fixture
async def client_factory():
    clients: list[ZulipClient] = []

    def make(origin: str) -> ZulipClient:
        client = ZulipClient(
            credentials=ZulipCredentials(
                email=BOT_EMAIL, api_key=API_KEY, site="https://unused.invalid"
            ),
            config=ZulipConfig(
                zuliprc="/unused.zuliprc", api_url=origin, users=[8]
            ),
        )
        clients.append(client)
        return client

    yield make
    for client in clients:
        await client.aclose()


def _history_queries(server: _Loopback) -> list[dict[str, str]]:
    return [
        request for request in server.requests
        if json.loads(request.get("narrow", "null")) == EXPECTED_NARROW
    ]


async def test_ac1_r1_empty_string_anchor_retries_one_bounded_numeric_window(
    loopback, client_factory
):
    """AC1-r1: exact narrow/raw reads, one numeric retry, same window."""
    server = await loopback([
        _success([]),
        _success([_message(10, "ten"), _message(11, "eleven")]),
    ])
    client = client_factory(server.url)

    result = await client.get_topic_messages(CHANNEL, TOPIC, num_before=7)

    assert [message["id"] for message in result["messages"]] == [10, 11]
    assert len(server.requests) == 2, server.requests
    first, retry = server.requests
    for query in (first, retry):
        assert json.loads(query["narrow"]) == EXPECTED_NARROW
        assert query["apply_markdown"] == "false"
    assert first["anchor"] == "newest"
    assert first["num_before"] == "7"
    assert first["num_after"] == "0"
    assert _numeric_anchor(retry["anchor"]), retry
    assert retry["num_before"] == first["num_before"]
    assert retry["num_after"] == first["num_after"]


async def test_ac2_r1_numeric_messages_are_returned_and_logged_once(
    loopback, client_factory, caplog: pytest.LogCaptureFixture
):
    """AC2-r1: numeric ids 10 and 11 are returned with one fallback record."""
    server = await loopback([
        _success([]),
        _success([_message(10, "ten"), _message(11, "eleven")]),
    ])
    client = client_factory(server.url)

    with caplog.at_level(logging.INFO):
        result = await client.get_topic_messages(CHANNEL, TOPIC, num_before=2)

    assert [message["id"] for message in result["messages"]] == [10, 11]
    records = [
        record for record in caplog.records
        if record.levelno in (logging.INFO, logging.WARNING)
        and any(word in record.getMessage().lower()
                for word in ("fallback", "retry"))
    ]
    assert len(records) == 1, [record.getMessage() for record in caplog.records]
    text = records[0].getMessage().lower()
    assert str(CHANNEL) in text
    assert TOPIC.lower() in text
    assert "fallback" in text or "retry" in text
    assert "numeric" in text or "anchor" in text
    assert API_KEY not in records[0].getMessage()
    assert "ten" not in records[0].getMessage()
    assert "eleven" not in records[0].getMessage()
    assert "messages=" not in records[0].getMessage()


async def test_ac3_r1_two_empty_answers_mean_exactly_two_requests(
    loopback, client_factory
):
    """AC3-r1: an actually empty topic stays empty after one fallback."""
    server = await loopback([_success([]), _success([])])
    client = client_factory(server.url)

    result = await client.get_topic_messages(CHANNEL, TOPIC, num_before=3)

    assert result["messages"] == []
    assert len(server.requests) == 2, server.requests
    assert _numeric_anchor(server.requests[1]["anchor"])


# ---------------------------------------------------------------------------
# AC4: real public client reads over loopback, real interface
# ---------------------------------------------------------------------------


class _Session:
    def __init__(self) -> None:
        self.history: list[Any] = []
        self.turns: list[str] = []
        self.context: Any = None
        self.sr2 = SimpleNamespace(import_history=self._import_history)

    async def restore_history(self) -> LoadResult:
        return LoadResult(0, interrupted=False, failed=False)

    async def _import_history(self, messages: list[Any]) -> None:
        self.history.extend(messages)

    def set_run_context(self, context: Any) -> None:
        self.context = context

    async def stream_message(self, text: str):
        self.turns.append(text)
        yield AgentTextDelta(text=f"answer to {text}")

    def close(self) -> None:
        return None


class _Agent:
    def __init__(self) -> None:
        self.config = SimpleNamespace(agent=SimpleNamespace(name="Miranda"))
        self.sessions: list[_Session] = []

    def create_session(self, frame_id: str) -> _Session:
        session = _Session()
        self.sessions.append(session)
        return session

    def apply_config(self, config: Any) -> None:
        return None


def _interface(client: ZulipClient, *, owner_window: int = 10,
               history_restore_limit: int = 10,
               routing: bool = True) -> tuple[ZulipInterface, _Agent]:
    interface = ZulipInterface(ZulipConfig(
        zuliprc="/unused.zuliprc",
        api_url="http://zulip.test",
        users=[8],
        topic_owner_routing=routing,
        edit_stream_interval=0,
        owner_window=owner_window,
        history_restore_limit=history_restore_limit,
    ))
    agent = _Agent()
    interface._agent = agent
    interface._client = client
    interface._credentials = ZulipCredentials(
        email=BOT_EMAIL, api_key=API_KEY, site="http://zulip.test"
    )
    interface._bot_ids = {101, 102}
    interface._bot_names = {"EDI", "Miranda"}
    interface._bot_user_id = 102
    interface._bot_full_name = "Miranda"
    return interface, agent


async def test_ac4_r1_owner_seed_consumes_numeric_history(
    loopback, client_factory
):
    """AC4-r1: the real seed read receives history the string read hid."""
    server = await loopback([
        _success([]),
        _success([
            _message(10, "older human message"),
            _message(11, "@**EDI** take this", sender_id=8,
                     sender_name="Diego"),
        ]),
    ])
    client = client_factory(server.url)
    interface, _agent = _interface(client, owner_window=10)

    dropped = await interface._dropped_by_owner(CHANNEL, TOPIC, "untagged")

    assert interface._topic_owners[(CHANNEL, TOPIC)] is TopicOwner.OTHER
    assert dropped is True, "the numeric window's EDI mention must seed OTHER"
    history = _history_queries(server)
    assert len(history) == 2, server.requests
    assert len(server.requests) == 2, server.requests
    assert all(request["num_before"] == "10" for request in history)


async def test_ac4_r1_cold_topic_restore_consumes_numeric_history(
    loopback, client_factory
):
    """AC4-r1: the real restore read imports the numeric history."""
    server = await loopback([
        _success([]),
        _success([
            _message(10, "D1"),
            _message(11, "M1", sender_id=102, sender_name="Miranda"),
            _message(12, "D2"),
        ]),
    ])
    client = client_factory(server.url)
    # Isolate the restore read from the independent owner-seed read.
    interface, agent = _interface(
        client, history_restore_limit=10, routing=False
    )
    trigger = _message(13, "TRIGGER")

    await interface._handle_message(trigger, reload=False)

    assert len(agent.sessions) == 1
    session = agent.sessions[0]
    rendered = [
        (message.role, "".join(block.text for block in message.content))
        for message in session.history
    ]
    assert rendered == [
        ("user", "Diego: D1"),
        ("assistant", "M1"),
        ("user", "Diego: D2"),
    ], rendered
    assert session.turns == ["TRIGGER"]
    history = _history_queries(server)
    assert len(history) == 2, server.requests
    assert len(server.requests) == 2, server.requests
    assert all(request["num_before"] == "10" for request in history)


# ---------------------------------------------------------------------------
# AC5: no fallback outside a successful, empty string-anchor response
# ---------------------------------------------------------------------------


async def test_ac5_r1_nonempty_first_response_needs_no_fallback(
    loopback, client_factory
):
    server = await loopback([_success([_message(10, "already here")])])
    client = client_factory(server.url)

    result = await client.get_topic_messages(CHANNEL, TOPIC)

    assert [message["id"] for message in result["messages"]] == [10]
    assert len(server.requests) == 1, server.requests


@pytest.mark.parametrize(
    ("status", "body", "error_type"),
    [
        (
            503,
            {"result": "error", "code": "INTERNAL_SERVER_ERROR", "msg": "down"},
            ZulipTransportError,
        ),
        (
            401,
            {"result": "error", "code": "INVALID_API_KEY", "msg": "bad key"},
            ZulipAuthError,
        ),
        (
            200,
            {"result": "error", "code": "INVALID_API_KEY", "msg": "bad key"},
            ZulipAuthError,
        ),
    ],
    ids=["transport-http", "authentication", "protocol-error"],
)
async def test_ac5_r1_transport_and_authentication_failures_do_not_retry(
    loopback, client_factory, status: int, body: dict[str, Any], error_type
):
    """AC5-r1: failures raise as before and never add a fallback request."""
    requests: list[dict[str, str]] = []
    app = web.Application()

    async def fail(request: web.Request) -> web.Response:
        requests.append(dict(request.query))
        return web.json_response(body, status=status)

    app.router.add_get(MESSAGES_PATH, fail)
    runner, url = await _start_server(app)
    try:
        client = client_factory(url)
        with pytest.raises(error_type):
            await client.get_topic_messages(CHANNEL, TOPIC)
        assert len(requests) == 1, requests
    finally:
        await runner.cleanup()


async def test_ac5_r1_dropped_connection_does_not_retry(
    loopback, client_factory
):
    server = await loopback([RuntimeError("simulated connection drop")])
    client = client_factory(server.url)

    with pytest.raises(ZulipTransportError):
        await client.get_topic_messages(CHANNEL, TOPIC)

    assert len(server.requests) == 1, server.requests


async def test_ac5_r1_malformed_success_body_does_not_retry(
    loopback, client_factory
):
    server = await loopback([b"not-json"])
    client = client_factory(server.url)

    with pytest.raises(ZulipTransportError):
        await client.get_topic_messages(CHANNEL, TOPIC)

    assert len(server.requests) == 1, server.requests


async def test_ac5_r1_seed_failure_stays_fail_open(
    loopback, client_factory
):
    """AC5-r1: a failed seed read still records nothing and proceeds."""
    server = await loopback([RuntimeError("simulated connection drop")])
    client = client_factory(server.url)
    interface, _agent = _interface(client)

    dropped = await interface._dropped_by_owner(CHANNEL, TOPIC, "untagged")

    assert dropped is False
    assert interface._topic_owners == {}
    assert len(server.requests) == 1, server.requests


async def test_ac5_r1_probe_failure_still_blocks_the_turn(
    loopback, client_factory
):
    """AC5-r1: a failed restore probe keeps its blocking behavior."""
    server = await loopback([RuntimeError("simulated connection drop")])
    client = client_factory(server.url)
    interface, agent = _interface(client, routing=False)

    await interface._handle_message(_message(13, "TRIGGER"), reload=False)

    assert agent.sessions[0].turns == []
    assert agent.sessions[0].history == []
    assert len(server.sends) == 1
    text = server.sends[0]["content"].lower()
    assert any(phrase in text for phrase in ("could not check", "history", "try again"))
    assert len(server.requests) == 1, server.requests
