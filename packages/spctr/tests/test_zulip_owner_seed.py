"""spc-1137 FR 38 (AC19-6 … AC19-9) — the topic-owner seed from a window.

``topic_owner_routing`` records an unrecorded topic from the topic's own
history. It no longer reads the opener alone: the seed is the most recent
bot mention among the newest ``owner_window`` messages (one bounded fetch,
newest-first), and the live rule is untouched — a later bot mention still
moves the owner, a human mention never does. No bot mention in the window
records ``unowned``; a failed window fetch records nothing and evaluation
proceeds as today (fail-open, retried by the next event).

Rows (the case table of
``topics/harbinger/specs/harbinger-increment-2-cases.md``, AC19):

- AC19-6 ``test_ac19_6_...``: opener mentions no one, a later message
  mentions edi → this process (miranda) seeds ``other`` and stays silent.
- AC19-7 ``test_ac19_7_...``: opener mentions edi, a later message mentions
  miranda → seeds ``self`` (the window's most recent mention, not the opener).
- AC19-8 ``test_ac19_8_...``: no bot mention in the window → ``unowned``,
  and the default agent still answers per its own admission config.
- AC19-9 ``test_ac19_9_...``: the window fetch fails → nothing recorded, the
  message is evaluated as today, and the next event retries the fetch.

The seed's fetch is pinned at the fake-Zulip seam — the boundary this module
has always substituted — on the two facts FR 38 states as a bounded window:
one fetch per unrecorded topic, carrying the ``owner_window`` count. The
seed's seam is the client's newest-first window fetch spelled
``num_before`` (the real ``ZulipClient``'s ``get_topic_messages`` carries
exactly that keyword; ``test_seed_window_through_real_client_and_wire_shape``
runs the same seam through the real client, so one client signature satisfies
both sides).

Real: ``ZulipInterface``'s owner gate, the claim rules of
``classify_topic_opener`` / ``_claimed_owner``, the ``mention_only`` gate.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import web

from spctr.events import AgentTextDelta
from spctr.interfaces.zulip import ZulipConfig, ZulipInterface
from spctr.interfaces.zulip.client import ZulipCredentials, ZulipTransportError
from spctr.interfaces.zulip.interface import TopicOwner
from spctr.resume import ResumeResult

EDI_ID = 101
EDI_NAME = "EDI"
MIRANDA_ID = 102
MIRANDA_NAME = "Miranda"
DIEGO_ID = 5
DIEGO_NAME = "Diego"
CHANNEL = 2
TOPIC = "handoff"


@pytest.fixture
async def zulip_endpoint():
    """Loopback Zulip server answering every GET /messages with the same
    canned window (one entry, mentioning edi) and recording each query."""
    requests: list[dict] = []

    async def handler(request: web.Request) -> web.Response:
        requests.append({"method": request.method, "path": request.path,
                         "query": dict(request.query)})
        return web.json_response({
            "messages": [{"id": 1, "sender_id": DIEGO_ID,
                          "sender_full_name": DIEGO_NAME,
                          "content": "@**EDI** take a look"}],
            "result": "success", "msg": "",
        })

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}", requests
    finally:
        await runner.cleanup()


# ---------------------------------------------------------------------------
# Harness — two fake agents, one shared fake Zulip, the real interface
# ---------------------------------------------------------------------------


class _FakeSession:
    async def restore_history(self) -> ResumeResult:
        return ResumeResult([], interrupted=False, restore_failed=False)

    def __init__(self) -> None:
        self.turns: list[str] = []
        self.context: Any = None

    def set_run_context(self, context: Any) -> None:
        self.context = context

    async def stream_message(self, text: str):
        self.turns.append(text)
        yield AgentTextDelta(text=f"reply to {text}")

    def close(self) -> None:
        pass


class _FakeAgent:
    def __init__(self, name: str) -> None:
        self.config = SimpleNamespace(agent=SimpleNamespace(name=name))
        self.sessions: dict[str, _FakeSession] = {}
        self.creations = 0

    def create_session(self, frame_id: str) -> _FakeSession:
        self.creations += 1
        session = _FakeSession()
        self.sessions[frame_id] = session
        return session

    def apply_config(self, config: Any) -> None:
        pass

    @property
    def turns(self) -> list[str]:
        return [t for s in self.sessions.values() for t in s.turns]


class _FakeZulip:
    """In-process fake Zulip API. ONE window per topic is shared by every
    interface, so both bots derive the owner from the same window; the
    fetch is recorded (with its query) and can be made to fail."""

    def __init__(self, topics: dict, *, window_fails: bool = False) -> None:
        self._topics = topics
        self._window_fails = window_fails
        self.sends: list[dict] = []
        self.window_calls: list[tuple[tuple[int, str], dict]] = []

    async def register(self) -> dict:
        return {"queue_id": "q", "last_event_id": 0}

    async def get_events(self, queue_id: str, last_event_id: int) -> dict:
        return {"events": []}

    async def get_topic_opener(self, channel_id: int, topic: str,
                               **query: Any) -> dict:
        raise AssertionError(
            "the owner seed must no longer fetch the topic opener "
            f"(channel {channel_id}, topic {topic!r})"
        )

    async def get_topic_window(
            self, channel_id: int, topic: str, *, num_before: int) -> dict:
        # The seed's bounded window read (FR 38): the ONE declared seam —
        # the client's newest-first topic fetch carrying ``num_before`` as
        # a keyword (the real ``ZulipClient``'s ``get_topic_messages``
        # spells it exactly so, so one client signature satisfies the fake
        # side and the real-client row in
        # test_zulip_topic_ownership.py together). The script holds the
        # full topic; the fake applies the bound the read carries.
        self.window_calls.append(((channel_id, topic),
                                  {"num_before": num_before}))
        if self._window_fails:
            raise ZulipTransportError("synthetic window fetch failure")
        messages = list(self._topics.get((channel_id, topic)) or [])
        bound = num_before if isinstance(num_before, int) else None
        if bound is not None:
            messages = messages[-bound:] if bound > 0 else []
        return {"messages": messages}

    async def get_topic_messages(self, channel_id: int, topic: str,
                                 **query: Any) -> dict:
        # The Session's cold-topic restore read (FR 37), capped at the
        # newest ``history_restore_limit``. Recorded with the seed's window
        # calls, so "one fetch per unrecorded topic" stays assertable while
        # the restore stays a distinct, unbounded-shape read.
        self.window_calls.append(((channel_id, topic), dict(query)))
        if self._window_fails:
            raise ZulipTransportError("synthetic window fetch failure")
        messages = list(self._topics.get((channel_id, topic)) or [])
        bound = next((query[name] for name in
                      ("num_before", "history_restore_limit")
                      if isinstance(query.get(name), int)), None)
        if bound is not None:
            messages = messages[-bound:] if bound > 0 else []
        return {"messages": messages}

    async def send_message(self, **kwargs: Any) -> int:
        self.sends.append(kwargs)
        return len(self.sends)

    async def update_message(self, message_id: int, content: str) -> None:
        self.sends[message_id - 1] = {**self.sends[message_id - 1],
                                      "content": content}

    async def aclose(self) -> None:
        pass


_next_id = [5000]


def _msg(content: str, sender: int = DIEGO_ID,
         channel: int = CHANNEL, topic: str = TOPIC) -> dict:
    _next_id[0] += 1
    return {"id": _next_id[0], "type": "stream", "stream_id": channel,
            "display_recipient": "sandbox", "subject": topic,
            "sender_id": sender, "sender_full_name": "Diego",
            "content": content}


def _iface(name: str, user_id: int, client: _FakeZulip, *,
           mention_only: bool = False, **config_over: Any):
    config = ZulipConfig(
        zuliprc="/unused.zuliprc", api_url="http://zulip.test",
        users=[DIEGO_ID], mention_only=mention_only,
        topic_owner_routing=True, edit_stream_interval=0, **config_over)
    iface = ZulipInterface(config)
    agent = _FakeAgent(name)
    iface._agent = agent
    iface._client = client
    iface._credentials = ZulipCredentials(
        email="b@test.local", api_key="k", site="http://zulip.test")
    iface._bot_ids = {EDI_ID, MIRANDA_ID}
    iface._bot_names = {EDI_NAME, MIRANDA_NAME}
    iface._bot_user_id = user_id
    iface._bot_full_name = name
    return iface, agent


def _key(channel: int = CHANNEL, topic: str = TOPIC) -> tuple[int, str]:
    return (channel, topic)


def _window_queries(client: _FakeZulip,
                    key: tuple[int, str]) -> list[dict]:
    return [q for (k, q) in client.window_calls if k == key]


async def _settle(*ifaces: ZulipInterface) -> None:
    await asyncio.gather(
        *(t for i in ifaces for t in i._topic_tails.values()),
        *(t for t in asyncio.all_tasks()
          if t is not asyncio.current_task() and not t.done()),
        return_exceptions=True,
    )


# ---------------------------------------------------------------------------
# AC19-6 — opener mentions no one, a later message mentions edi: other
# ---------------------------------------------------------------------------


async def test_ac19_6_later_edi_mention_seeds_other_and_miranda_is_silent():
    """AC19-6: unrecorded topic whose opener mentions no one while a LATER
    message mentions edi. This process is miranda: the window's most recent
    bot mention names another bot, so the topic seeds ``other`` and miranda
    answers nothing — the opener alone would have said ``unowned`` and
    admitted her."""
    opener = _msg("kicking off the disk audit")
    later_edi = _msg("@**EDI** can you take the audit?")
    topics = {_key(): [opener, later_edi]}
    client = _FakeZulip(topics)
    mir, ma = _iface(MIRANDA_NAME, MIRANDA_ID, client)

    await mir._handle_message(opener, reload=False)

    assert mir._topic_owners[_key()] is TopicOwner.OTHER, (
        f"a later edi mention must seed other, not "
        f"{mir._topic_owners.get(_key())!r}")
    assert ma.turns == [] and ma.creations == 0
    assert client.sends == []
    # One bounded window fetch for the unrecorded topic, sized by config:
    # FR 38 fixes the window SIZE and the newest-first direction, not the
    # argument spelling — the bound is however the client expresses it.
    queries = _window_queries(client, _key())
    assert len(queries) == 1, f"expected one seed fetch: {queries!r}"
    bound = next((query[name] for query in queries for name in
                  ("num_before", "owner_window")
                  if isinstance(query.get(name), int)), None)
    assert bound == mir._config.owner_window, (
        f"the seed fetch must be bounded by the configured owner_window "
        f"({mir._config.owner_window}): {queries!r}")


# ---------------------------------------------------------------------------
# AC19-7 — opener mentions edi, a later message mentions miranda: self
# ---------------------------------------------------------------------------


async def test_ac19_7_later_miranda_mention_seeds_self_not_the_opener():
    """AC19-7: unrecorded topic whose opener mentions edi and a LATER message
    mentions miranda. The most recent bot mention wins: the topic seeds
    ``self`` for miranda, who therefore answers the trigger."""
    opener = _msg("@**EDI** start the audit")
    later_mir = _msg("@**Miranda** actually you should")
    trigger = _msg("@**Miranda** and the summary too")
    topics = {_key(): [opener, later_mir]}
    client = _FakeZulip(topics)
    mir, ma = _iface(MIRANDA_NAME, MIRANDA_ID, client)

    await mir._handle_message(trigger, reload=False)

    assert mir._topic_owners[_key()] is TopicOwner.SELF, (
        "the window's most recent mention (miranda) must seed self, "
        "not the opener's edi")
    assert ma.turns == ["@**Miranda** and the summary too"]


# ---------------------------------------------------------------------------
# AC19-8 — no bot mention in the window: unowned, default agent answers
# ---------------------------------------------------------------------------


async def test_ac19_8_no_bot_mention_in_window_seeds_unowned_and_answers():
    """AC19-8: unrecorded topic, no bot mention anywhere in the window.
    The seed records ``unowned``, and the default agent answers the trigger
    per its own admission config (no ``mention_only`` gate here)."""
    opener = _msg("anyone home?")
    later = _msg(f"@**{DIEGO_NAME}** a human mention is not a bot mention")
    topics = {_key(): [opener, later]}
    client = _FakeZulip(topics)
    mir, ma = _iface(MIRANDA_NAME, MIRANDA_ID, client)

    await mir._handle_message(opener, reload=False)

    assert mir._topic_owners[_key()] is TopicOwner.UNOWNED
    assert ma.turns == ["anyone home?"], (
        f"the default agent answers an unowned topic per its admission "
        f"config: {ma.turns!r}")
    assert _window_queries(client, _key()), (
        "the seed must consult the window")


# ---------------------------------------------------------------------------
# AC19-9 — the window fetch fails: nothing recorded, evaluation proceeds
# ---------------------------------------------------------------------------


async def test_ac19_9_failed_window_fetch_records_nothing_and_proceeds():
    """AC19-9: the window fetch fails. Nothing is recorded — not even a claim
    from the trigger's own mention — and the message is evaluated exactly as
    today (miranda's self-mention admits her turn); the unrecorded topic
    retries the fetch on the next event."""
    trigger = _msg("@**Miranda** hi")
    client = _FakeZulip({}, window_fails=True)
    mir, ma = _iface(MIRANDA_NAME, MIRANDA_ID, client)

    await mir._handle_message(trigger, reload=False)

    assert mir._topic_owners == {}, (
        f"a failed window fetch records nothing: {mir._topic_owners!r}")
    assert ma.turns == ["@**Miranda** hi"], (
        "evaluation proceeds as today after a failed seed fetch")
    assert len(_window_queries(client, _key())) == 1

    # The next event retries the fetch (fail-open, never a lockout).
    await mir._handle_message(_msg("again"), reload=False)
    assert len(_window_queries(client, _key())) == 2
    assert mir._topic_owners == {}


# ---------------------------------------------------------------------------
# The live rule (FR 38: "the live rule is unchanged") on a seeded topic
# ---------------------------------------------------------------------------


async def test_live_rule_later_other_bot_mention_moves_a_seeded_owner():
    """FR 38 keeps the live rule: after a topic is seeded, a mention of
    another bot moves the owner away and this bot goes silent, including for
    the untagged follow-up that follows."""
    opener = _msg("@**Miranda** start")
    topics = {_key(): [opener]}
    client = _FakeZulip(topics)
    mir, ma = _iface(MIRANDA_NAME, MIRANDA_ID, client)

    await mir._handle_message(opener, reload=False)
    assert mir._topic_owners[_key()] is TopicOwner.SELF
    assert ma.turns == ["@**Miranda** start"]

    handover = _msg("@**EDI** you take it from here")
    await mir._handle_message(handover, reload=False)
    assert mir._topic_owners[_key()] is TopicOwner.OTHER
    await mir._handle_message(_msg("untagged tail"), reload=False)
    assert ma.turns == ["@**Miranda** start"], (
        f"miranda kept answering a topic handed to edi: {ma.turns!r}")


async def test_seed_window_count_comes_from_config_and_is_cached():
    """The window is the configured ``owner_window``, carried on the seed's
    one fetch — and that fetch happens once per topic, cached whatever it
    recorded."""
    opener = _msg("nobody named")
    topics = {_key(): [opener]}
    client = _FakeZulip(topics)
    mir, ma = _iface(MIRANDA_NAME, MIRANDA_ID, client, owner_window=13)

    for content in ("one", "two", "three"):
        await mir._handle_message(_msg(content), reload=False)

    queries = _window_queries(client, _key())
    assert len(queries) == 1, f"one seed fetch per topic: {queries!r}"
    bound = next((query[name] for query in queries for name in
                  ("num_before", "owner_window")
                  if isinstance(query.get(name), int)), None)
    assert bound == 13, (
        f"the seed fetch must be bounded by owner_window=13: {queries!r}")
    assert mir._topic_owners[_key()] is TopicOwner.UNOWNED


# ---------------------------------------------------------------------------
# Real producer at the seed seam — the window through the real client
# ---------------------------------------------------------------------------


async def test_seed_window_through_real_client_and_wire_shape(zulip_endpoint):
    """Consumer-through-real-producer (spc-1071's own rule): the seed walks
    the window the REAL ``ZulipClient`` answers — unwrapping its ``messages``
    array and its failure boundary — and the fetch it issues is a bounded
    newest-first window carrying ``num_before = owner_window``, not the
    opener read."""
    from spctr.interfaces.zulip.client import ZulipClient

    url, requests = zulip_endpoint
    client = ZulipClient(
        credentials=ZulipCredentials(
            email="b@test.local", api_key="k", site="https://x.invalid"),
        config=ZulipConfig(zuliprc="/x", api_url=url, users=[],
                           owner_window=11),
    )
    iface, _agent = _iface(MIRANDA_NAME, MIRANDA_ID, client)
    try:
        await iface._dropped_by_owner(CHANNEL, TOPIC, "untagged")
    finally:
        await client.aclose()

    seed_requests = [r for r in requests if r["path"] == "/api/v1/messages"]
    assert len(seed_requests) == 1, (
        f"the seed must issue exactly one bounded fetch: {requests!r}")
    query = seed_requests[0]["query"]
    assert query["anchor"] == "newest", (
        f"the seed fetch anchors newest, not {query.get('anchor')!r}")
    assert query["num_before"] == "11", (
        f"the seed fetch takes owner_window messages: {query!r}")
    assert json.loads(query["narrow"]) == [
        {"operator": "channel", "operand": CHANNEL},
        {"operator": "topic", "operand": TOPIC},
    ]
    # The endpoint's canned window answers the real client, and the real
    # client's answer drives the real seed rule: the window's only bot
    # mention is edi's, so miranda records other.
    assert iface._topic_owners[_key()] is TopicOwner.OTHER
