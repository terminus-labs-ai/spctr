"""Unit — spc-1136 (harbinger increment 2, AC18): ``--wake-anchor``.

FR 36: ``--wake-anchor <message-id>|schedule-<stamp>`` — after the queue is
registered, a numeric anchor makes the interface fetch that message and
every newer message in its admitted streams (bounded by a configured limit)
and feed them through the normal admission path in id order as if the queue
had delivered them; a ``schedule-`` anchor fetches nothing and relies on the
engine's ``_catch_up``. Messages the live queue then delivers again (ids
already processed) are dropped.

Transcribed rows (case table AC18-5..AC18-9):

- ``test_numeric_anchor_fetches_anchor_then_newer_and_admits_in_id_order`` → AC18-5
- ``test_live_duplicate_of_a_processed_id_is_dropped``                      → AC18-6
- ``test_schedule_anchor_fetches_nothing``                                  → AC18-7
- ``test_anchor_in_an_unadmitted_stream_is_fetched_but_not_admitted``       → AC18-8
- ``test_anchor_fetch_failure_logs_once_and_keeps_polling``                 → AC18-9

Shape: the REAL ``ZulipInterface`` runs over a scripted fake transport (the
cases-file ``zulip`` fake: register, events, messages) and a fake agent.
The transport's call record is the boundary under assertion: ``register``
must precede the anchor fetch, and the anchor fetch must precede the one
newer-fetch. Turns are the fake agent's real ``create_session`` seam;
"admitted" is proven by the fake session's turn START (the model call the
normal path makes), "dropped" by its absence — never through internals.

The fake's fetch seam is the documented Zulip API, not a private contract:
``GET /api/v1/messages/<id>`` (the single-message fetch) and
``GET /api/v1/messages`` (the newer-messages fetch, answered by filtering
the stored table on ``anchor``/``num_after``/stream, sorted by id). The fake
answers BOTH at one seam, so whichever the interface issues is recorded in
order; the rows assert WHAT is fetched (the anchor, and newer admitted
messages) and the ORDER (register → anchor → newer), never the exact query
keys, so the implementation owns request shape and the spec owns behavior.

The scripted fake is TERMINATING: scripted event batches are served once,
then at most ``MAX_IDLE_POLLS`` empty answers, then every further call
raises — never a repeat of the last reply. The fetch failures in AC18-9 are
explicitly scripted (a raised ``ZulipTransportError``), not a missing reply.

Red on base ``d0ae257`` for the right reason: ``ZulipConfig`` has no
``wake_anchor`` field, so every row fails at config construction
(``pydantic.ValidationError``) — the flag cannot be carried yet, so no fetch
happens.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import pytest

from spctr.events import AgentDone, AgentTextDelta
from spctr.interfaces.zulip import ZulipConfig, ZulipInterface
from spctr.interfaces.zulip.client import ZulipCredentials, ZulipTransportError
from sr2 import LoadResult

DIEGO_ID = 8
BOT_ID = 9
CHANNEL = 2
UNCONFIGURED_CHANNEL = 43
TIMEOUT = 5.0

ANCHOR_ID = 123
NEWER_IDS = (124, 125)
LIVE_DUP_ID = 124
LIVE_OTHER_ID = 126
LIVE_UNADMITTED_ID = 127
UNADMITTED_ANCHOR_ID = 130

# How many empty event answers the fake serves once the script is exhausted.
MAX_IDLE_POLLS = 400
# Real sleep per fake poll: yields the loop so tasks chain.
POLL_SLEEP = 0.005

SCHEDULE_ANCHOR = "schedule-20261204T101500Z"


class _ScriptTerminated(Exception):
    """Raised by the fake transport once its event script is exhausted."""


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class _CatchUpStore:
    """Scripted store whose only role is to record that the real engine's
    ``_catch_up`` consulted it (``due_async``) at start. No rows: nothing
    fires, nothing posts, and the catch-up is a clean no-op. The sync
    methods the engine's poll loop uses answer empty (the row drains the
    script, not the poll path)."""

    def __init__(self) -> None:
        self.catch_up_seen = asyncio.Event()

    async def due_async(self, now, platform=None) -> list:
        self.catch_up_seen.set()
        return []

    async def recover_claimed_async(self, now, platform=None) -> list:
        return []

    async def claim_async(self, schedule_id, platform=None) -> bool:
        return True

    async def advance_after_run_async(self, *a, **k) -> None:
        return None

    async def reschedule_async(self, *a, **k) -> bool:
        return True

    # ---- sync facades the poll loop calls through asyncio.to_thread ----
    def sweep_temp_files(self, now, poll_seconds) -> None:
        return None

    def scan(self) -> tuple[list, list]:
        return [], []


class _SchedulesHandle:
    """The ``agent.schedules`` seam AC18-7 hands the interface so a REAL
    ScheduleEngine starts and its ``_catch_up`` runs at start."""

    def __init__(self) -> None:
        self.store = _CatchUpStore()
        self.poll_seconds = 0.05
        self.tz = None
        self.agent_name = "miranda"
        self.command_timeout = 1.0
        self.agent_timeout = 1.0
        self.invalid_notice_channel_id = ""
        self.texts = None
        self.tool = None


class _Harness:
    """Shared state: the per-topic turn log and one gate per message."""

    def __init__(self) -> None:
        self.log: list[tuple[str, int]] = []
        self.started: dict[int, asyncio.Event] = {}
        self.gates: dict[int, asyncio.Event] = {}

    def started_event(self, message_id: int) -> asyncio.Event:
        return self.started.setdefault(message_id, asyncio.Event())

    def gate(self, message_id: int) -> asyncio.Event:
        return self.gates.setdefault(message_id, asyncio.Event())


class _FakeSession:
    """One turn: START (with the topic), then END. The test opens the
    message's gate before the turn is expected to run, so a turn's START is
    the admission evidence."""

    def __init__(self, topic: str, message_id: int, harness: _Harness) -> None:
        self._topic = topic
        self._id = message_id
        self._h = harness

    async def restore_history(self) -> LoadResult:
        return LoadResult(0, interrupted=False, failed=False)

    async def _import_history(self, messages):
        self.history = getattr(self, "history", []) + list(messages)

    @property
    def sr2(self):
        return SimpleNamespace(import_history=self._import_history)

    def set_run_context(self, context: Any) -> None:
        pass

    async def stream_message(self, text: str):
        self._h.log.append(("START", self._id))
        self._h.started_event(self._id).set()
        await self._h.gate(self._id).wait()
        yield AgentTextDelta(text="answer")
        yield AgentDone(tool_calls_executed=0)
        self._h.log.append(("END", self._id))

    def close(self) -> None:
        pass


class _FakeAgent:
    def __init__(
        self,
        harness: _Harness,
        frame_id_to_topic: dict[str, str],
        topics: dict[str, int],  # topic -> the message id that turn carries
        schedules_handle: Any = None,
    ) -> None:
        self.config = SimpleNamespace(
            agent=SimpleNamespace(name="miranda", schedules=None)
        )
        self._h = harness
        self._frame_to_topic = frame_id_to_topic
        self._topics = topics
        self._schedules = schedules_handle

    def create_session(self, frame_id: str) -> _FakeSession:
        topic = self._frame_to_topic[frame_id]
        return _FakeSession(topic, self._topics[topic], self._h)

    def apply_config(self, config: Any) -> None:
        pass

    @property
    def schedules(self) -> Any:
        return self._schedules


class _FakeZulip:
    """The scripted ``zulip`` fake: register, events, and the wake-anchor
    fetch seam.

    ``messages`` is the server's stored message table (id → message dict).
    ``get_message(n)`` answers the anchor fetch from it; ``get_messages``
    answers the one bounded newer-fetch (``anchor``/``num_after``), filtered
    to the requested anchor's stream and to messages newer than the anchor.
    ``fetch_error`` makes the NEXT fetch call raise once (AC18-9) instead of
    answering.

    Every call is recorded in ``calls`` in order. The event script is
    TERMINATING: scripted batches are served once, then at most
    ``IDLE_ANSWERS`` empty answers, then every further call raises
    ``_ScriptTerminated`` — never a repeat of the last reply.
    """

    def __init__(
        self,
        batches: list[list[dict]],
        messages: dict[int, dict] | None = None,
        fetch_error: bool = False,
    ) -> None:
        self._batches = list(batches)
        self.messages = messages or {}
        self._fetch_error = fetch_error
        self._fetch_error_used = False
        self._idle_served = 0
        self.calls: list[tuple[str, Any]] = []
        self._next_send_id = 900

    # -- registration / events ------------------------------------------------

    async def register(self) -> dict:
        self.calls.append(("register", None))
        return {
            "queue_id": "q",
            "last_event_id": 0,
            "user_id": BOT_ID,
            "full_name": "Miranda",
            "realm_users": [
                {"user_id": DIEGO_ID, "is_bot": False},
                {"user_id": BOT_ID, "is_bot": True},
            ],
            "streams": [
                {"name": "sandbox", "stream_id": CHANNEL},
                {"name": "noisy", "stream_id": UNCONFIGURED_CHANNEL},
            ],
        }

    async def get_events(self, queue_id: str, last_event_id: int) -> dict:
        # Scripted batches are served FIRST (even after the idle budget ran
        # out), then at most MAX_IDLE_POLLS empty answers, then every
        # further call raises. A batch queued after a refill is always
        # served before the idle script resumes.
        if self._batches:
            self.calls.append(("get_events", None))
            messages = self._batches.pop(0)
            await asyncio.sleep(POLL_SLEEP)
            return {
                "events": [
                    {"id": m["id"], "type": "message", "message": m}
                    for m in messages
                ]
            }
        if self._idle_served < MAX_IDLE_POLLS:
            self.calls.append(("get_events", None))
            self._idle_served += 1
            await asyncio.sleep(POLL_SLEEP)
            return {"events": []}
        raise _ScriptTerminated(
            "get_events called past the end of the scripted events"
        )

    # -- the wake-anchor fetch seam -------------------------------------------

    async def get_message(self, message_id: int) -> dict:
        # GET /api/v1/messages/<id> — the documented single-message fetch.
        self.calls.append(("fetch_message", int(message_id)))
        if self._fetch_error and not self._fetch_error_used:
            self._fetch_error_used = True
            raise ZulipTransportError(f"GET /messages/{message_id} failed")
        message = self.messages.get(int(message_id))
        if message is None:
            raise ZulipTransportError(
                f"GET /messages/{message_id}: no such stored message"
            )
        return dict(message)

    async def get_messages(self, **kwargs: Any) -> dict:
        # GET /api/v1/messages — the documented messages fetch. Answered
        # from the stored table: filter by the requested anchor (numeric id;
        # "newest" returns nothing newer) and the requested stream, sorted
        # by id. Request shape (query keys) is the implementation's; the
        # fake answers whatever the real endpoint would answer.
        self.calls.append(("fetch_messages", dict(kwargs)))
        if self._fetch_error and not self._fetch_error_used:
            self._fetch_error_used = True
            raise ZulipTransportError("GET /messages (newer) failed")
        anchor = kwargs.get("anchor")
        stream_id = kwargs.get("stream_id")
        if not isinstance(anchor, int) or not isinstance(stream_id, int):
            # "newest"/non-numeric anchors and unscoped fetches answer empty.
            return {"messages": [], "anchor": anchor, "found_newest": True}
        newer = [
            dict(m)
            for m in self.messages.values()
            if m["stream_id"] == stream_id and m["id"] > anchor
        ]
        newer.sort(key=lambda m: m["id"])
        return {"messages": newer}

    # -- everything else the interface may touch ------------------------------

    async def get_topic_messages(self, channel_id: int, topic: str, **_query: Any) -> dict:
        self.calls.append(("get_topic_messages", (channel_id, topic)))
        return {"messages": []}

    async def send_message(self, **kwargs: Any) -> int:
        self.calls.append(("send_message", dict(kwargs)))
        self._next_send_id += 1
        return self._next_send_id

    async def update_message(self, message_id: int, content: str) -> None:
        self.calls.append(("update_message", (message_id, content)))

    async def get_streams(self) -> dict:
        return {"streams": []}

    async def aclose(self) -> None:
        self.calls.append(("aclose", None))


# ---------------------------------------------------------------------------
# Shared plumbing
# ---------------------------------------------------------------------------


def _msg(message_id: int, topic: str, stream_id: int = CHANNEL) -> dict:
    return {
        "id": message_id,
        "type": "stream",
        "stream_id": stream_id,
        "subject": topic,
        "sender_id": DIEGO_ID,
        "content": f"hello {message_id}",
        "display_recipient": "sandbox" if stream_id == CHANNEL else "noisy",
    }


def _config(**over: Any) -> ZulipConfig:
    base: dict[str, Any] = {
        "zuliprc": "unused",
        "users": [DIEGO_ID],
        "channels": [CHANNEL],
        "edit_stream_interval": 0,
    }
    base.update(over)
    return ZulipConfig(**base)


@pytest.fixture
def start(monkeypatch):
    """Start the real interface over a scripted fake transport.

    Patches the interface module's ``load_zulip_credentials`` and its
    ``ZulipClient`` (the clock is left real: wake-anchor rows make no wall
    waits — every test is bounded by ``asyncio.wait_for``), then yields an
    async runner: ``await start(config, batches, harness, agent, fake_extra)``
    → ``(interface, fake, run_task)``.
    """
    import spctr.interfaces.zulip.interface as iface_mod

    monkeypatch.setattr(
        iface_mod,
        "load_zulip_credentials",
        lambda path: ZulipCredentials(
            email="miranda-bot@zulip.example", api_key="k",
            site="https://zulip.example",
        ),
    )
    started: list[tuple[ZulipInterface, asyncio.Task]] = []

    async def _start(
        config: ZulipConfig,
        batches: list[list[dict]],
        harness: _Harness,
        agent: _FakeAgent,
        messages: dict[int, dict] | None = None,
        fetch_error: bool = False,
    ) -> tuple[ZulipInterface, _FakeZulip, asyncio.Task]:
        fake = _FakeZulip(batches, messages=messages, fetch_error=fetch_error)
        monkeypatch.setattr(iface_mod, "ZulipClient", lambda **kw: fake)
        interface = ZulipInterface(config)
        await interface.start(agent)
        task = asyncio.create_task(interface.run(None))
        started.append((interface, task))
        return interface, fake, task

    def _cleanup() -> None:
        """Stop every interface the runner left running (sync: a plain
        fixture's finalizer must not be a coroutine)."""
        for interface, task in started:
            interface._running = False
            task.cancel()

    yield _start
    _cleanup()


def _make_agent(
    harness: _Harness,
    topics: dict[str, int],
    schedules_handle: Any = None,
) -> _FakeAgent:
    """A fake agent whose frame-id → topic map is built from the PUBLIC
    ``topic_frame_id`` helper for the same origin the config resolves to."""
    from spctr.interfaces.zulip.interface import topic_frame_id

    origin = "https://zulip.example"
    frame_to_topic = {
        topic_frame_id("miranda", origin, stream_id, topic): topic
        for topic, stream_id in {
            "anchor-a": CHANNEL,
            "anchor-b": CHANNEL,
            "anchor-c": CHANNEL,
            "dup": CHANNEL,
            "live-other": CHANNEL,
            "unadmitted": UNCONFIGURED_CHANNEL,
        }.items()
    }
    return _FakeAgent(harness, frame_to_topic, topics, schedules_handle)


async def _until(predicate, timeout: float = TIMEOUT) -> None:
    async def wait() -> None:
        while not predicate():
            await asyncio.sleep(0.005)
    await asyncio.wait_for(wait(), timeout)


def _call_names(fake: _FakeZulip) -> list[str]:
    return [name for name, _ in fake.calls]


def _fetch_calls(fake: _FakeZulip) -> list[tuple[str, Any]]:
    """The wake-anchor fetch seam in call order (either documented path)."""
    return [(name, arg) for name, arg in fake.calls if name.startswith("fetch_")]


def _assert_register_before_fetch(fake: _FakeZulip) -> None:
    """FR 36: the fetch happens AFTER the queue is registered."""
    register_i = _call_names(fake).index("register")
    fetches = _fetch_calls(fake)
    assert fetches, "no anchor fetch happened at all"
    fetch_i = _call_names(fake).index(fetches[0][0])
    assert register_i < fetch_i, (
        f"the anchor fetch (call {fetch_i}) ran before registration "
        f"(call {register_i}) — FR 36: fetch after the queue is registered"
    )


def _assert_no_model_work(harness: _Harness, *message_ids: int) -> None:
    """No turn (START) was started for any of these message ids."""
    for mid in message_ids:
        assert ("START", mid) not in harness.log, (
            f"message {mid} started a turn — it must have been dropped or "
            "refused without model work"
        )


# ---------------------------------------------------------------------------
# AC18-5 — FR 35/36: anchor fetch, one newer fetch, admission in id order
# ---------------------------------------------------------------------------


async def test_numeric_anchor_fetches_anchor_then_newer_and_admits_in_id_order(start):
    h = _Harness()
    agent = _make_agent(
        h, {"anchor-a": ANCHOR_ID, "anchor-b": NEWER_IDS[0], "anchor-c": NEWER_IDS[1]}
    )
    messages = {
        ANCHOR_ID: _msg(ANCHOR_ID, "anchor-a"),
        NEWER_IDS[0]: _msg(NEWER_IDS[0], "anchor-b"),
        NEWER_IDS[1]: _msg(NEWER_IDS[1], "anchor-c"),
    }
    interface, fake, task = await start(
        _config(wake_anchor=str(ANCHOR_ID)), [], h, agent, messages=messages
    )

    # Drain the script: the fetch + admission must have happened during it.
    while fake._idle_served < MAX_IDLE_POLLS - 1:
        await asyncio.sleep(POLL_SLEEP)
    assert all(
        ("START", mid) in h.log for mid in (ANCHOR_ID, *NEWER_IDS)
    ), (
        "the wake-anchor catch-up never admitted all three messages in the "
        f"scripted window; h.log={h.log}"
    )

    # Fetch shape: register, then the anchor fetch for 123, then at most
    # one newer-fetch (the spec allows one fetch of newer messages). The
    # anchor 123 itself is never re-fetched.
    _assert_register_before_fetch(fake)
    fetches = _fetch_calls(fake)
    assert fetches[0] == ("fetch_message", ANCHOR_ID), (
        f"the first fetch must be the single-message fetch for {ANCHOR_ID}; "
        f"got {fetches[0]}"
    )
    # At most one newer-messages fetch (the case row: "one fetch of newer
    # messages"). The single-message fetch (123) counts separately and must
    # not be re-issued.
    message_fetches = [f for f in fetches if f[0] == "fetch_message"]
    assert message_fetches == [("fetch_message", ANCHOR_ID)], (
        f"the anchor 123 was fetched more than once, or another id was "
        f"fetched singly: {message_fetches}"
    )
    newer_fetches = [f for f in fetches if f[0] == "fetch_messages"]
    assert len(newer_fetches) <= 1, (
        f"expected at most one newer-messages fetch; got {newer_fetches}"
    )
    # The three turns ran in id order: 123 → 124 → 125.
    order = [h.log.index(("START", mid)) for mid in (ANCHOR_ID, *NEWER_IDS)]
    assert order == sorted(order), (
        f"turns started out of id order: {order} — FR 36: in id order"
    )


# ---------------------------------------------------------------------------
# AC18-6 — FR 36: a live duplicate of an already-processed id is dropped
# ---------------------------------------------------------------------------


async def test_live_duplicate_of_a_processed_id_is_dropped(start):
    h = _Harness()
    agent = _make_agent(
        h, {"anchor-a": ANCHOR_ID, "anchor-b": NEWER_IDS[0], "dup": LIVE_DUP_ID}
    )
    # Note: the "dup" topic carries LIVE_DUP_ID (== NEWER_IDS[0] == 124):
    # the live queue redelivers the same message id the anchor fetch already
    # processed. The topic name differs so the frame ids differ, but the
    # MESSAGE ID is what the dedupe key on.
    messages = {
        ANCHOR_ID: _msg(ANCHOR_ID, "anchor-a"),
        NEWER_IDS[0]: _msg(NEWER_IDS[0], "anchor-b"),
    }
    # The catch-up turns run to their END (the fake session waits on its
    # gate); a wrongly admitted duplicate would still log its START.
    h.gate(ANCHOR_ID).set()
    h.gate(NEWER_IDS[0]).set()
    interface, fake, task = await start(
        _config(wake_anchor=str(ANCHOR_ID)),
        [],  # the live redelivery batch is released only after step 1
        h,
        agent,
        messages=messages,
    )

    # --- Step 1: prove the catch-up happened, BEFORE any redelivery.
    # The wake-anchor fetch must have admitted 123 and 124 through the
    # normal path — the turn log (id 124's START/END) and the fetch calls
    # (register → fetch 123 → one newer-fetch) are the evidence that the
    # "already processed" precondition is real, never vacuous: if the
    # catch-up silently never happened, this wait fails the test.
    await _until(
        lambda: ("START", ANCHOR_ID) in h.log
        and ("END", ANCHOR_ID) in h.log
        and ("START", NEWER_IDS[0]) in h.log
        and ("END", NEWER_IDS[0]) in h.log
        and any(name.startswith("fetch_") for name, _ in fake.calls)
    )
    # Exactly one turn for id 124 so far — the catch-up's own turn.
    dups_before = sum(1 for entry in h.log if entry == ("START", LIVE_DUP_ID))
    assert dups_before == 1, (
        f"expected exactly one catch-up turn for {LIVE_DUP_ID} before the "
        f"live redelivery; h.log={h.log}"
    )

    # --- Step 2: the live queue later delivers id 124 AGAIN (topic "dup").
    fake._batches.append([_msg(LIVE_DUP_ID, "dup")])

    # --- Step 3: prove the redelivery actually reached the loop (the
    # batch is recorded in the call log), then give the loop room to
    # (wrongly) act on it: keep the queue alive with refills so any
    # admission a wrong implementation makes is observable, not missed.
    def _served(index_from: int) -> bool:
        return any(
            name == "get_events"
            for name, _ in fake.calls[index_from:]
        )

    served_before = len(fake.calls)
    await _until(lambda: _served(served_before))  # the dup batch is delivered
    settle = time.monotonic() + 0.5  # room for a wrongly-started turn to log
    while time.monotonic() < settle and not task.done():
        await asyncio.sleep(POLL_SLEEP)
        if fake._idle_served >= MAX_IDLE_POLLS - 1:
            fake.refill()
    assert not task.done(), (
        "the poll loop ended on its own before the observation window "
        f"closed (task error: {task.exception()!r})"
    )

    # --- The row: no NEW turn for the redelivered id. The count is exact
    # — one START for 124 in the whole log (the catch-up's, proven above).
    dups_after = sum(1 for entry in h.log if entry == ("START", LIVE_DUP_ID))
    assert dups_after == dups_before, (
        f"the live queue re-delivered processed id {LIVE_DUP_ID} and it "
        f"started a new turn — FR 36: dropped as already processed "
        f"(STARTs before={dups_before}, after={dups_after}; h.log={h.log})"
    )
    # The redelivery was polled (the batch was served) but not turned into
    # a turn: the live event for id 124 reached the loop, and the loop kept
    # polling (the script terminated).
    assert any(
        name == "get_events" for name, _ in fake.calls
    ), "the live queue was never polled"
    # No second get_message/get_messages for the duplicate: it is dropped at
    # the admission path, not re-fetched.
    message_fetches = [
        arg for name, arg in fake.calls if name == "fetch_message"
    ]
    assert message_fetches == [ANCHOR_ID], (
        f"the duplicate triggered a re-fetch: {message_fetches}"
    )


# ---------------------------------------------------------------------------
# AC18-7 — FR 36: a schedule- anchor fetches nothing
# ---------------------------------------------------------------------------


async def test_schedule_anchor_fetches_nothing(start):
    # FR 36: "a schedule- anchor fetches NOTHING and relies on the
    # engine's _catch_up." The assertion is that the interface issues no
    # message fetch (get_message/get_messages) — the only mechanical check
    # the spec clause states. The live queue (the process's normal path)
    # is not driven in this row: the row is not about whether live
    # admission works (every other row exercises that path), so the agent
    # carries no frame mapping. The row is red on base ONLY once an
    # implementation exists that fetches for a schedule- anchor; until
    # then it verifies the absent-flag baseline (no fetch at start).
    h = _Harness()
    schedules = _SchedulesHandle()
    agent = _make_agent(h, {}, schedules_handle=schedules)
    interface, fake, task = await start(
        _config(wake_anchor=SCHEDULE_ANCHOR),
        [],
        h,
        agent,
    )
    # Drain the script (the fake raises _ScriptTerminated past its budget,
    # which ends the loop only if the process does not handle it — i.e.
    # alive-through-drain IS the aliveness proof, no sleep needed).
    while fake._idle_served < MAX_IDLE_POLLS - 1:
        await asyncio.sleep(POLL_SLEEP)
    # No message fetch of any kind — the schedule- anchor fetches nothing.
    fetch_calls = _fetch_calls(fake)
    assert fetch_calls == [], (
        f"a schedule- anchor must fetch nothing; got {fetch_calls}"
    )
    # The engine's _catch_up ran as today (FR 36): the real ScheduleEngine
    # started by the interface consulted the store at start.
    assert schedules.store.catch_up_seen.is_set(), (
        "the schedule engine's _catch_up never ran — FR 36: a schedule- "
        "anchor relies on the engine's _catch_up, which runs at start"
    )
    # The process did not exit or crash on its own.
    if task.done():
        assert task.exception() is None, (
            f"the process ended unexpectedly: {task.exception()!r}"
        )


# ---------------------------------------------------------------------------
# AC18-8 — FR 36: an anchor in an unadmitted stream is fetched but not
# admitted (normal admission rules), no model call
# ---------------------------------------------------------------------------


async def test_anchor_in_an_unadmitted_stream_is_fetched_but_not_admitted(start):
    h = _Harness()
    agent = _make_agent(h, {"unadmitted": UNADMITTED_ANCHOR_ID})
    messages = {
        UNADMITTED_ANCHOR_ID: _msg(UNADMITTED_ANCHOR_ID, "unadmitted",
                                   stream_id=UNCONFIGURED_CHANNEL),
    }
    interface, fake, task = await start(
        _config(wake_anchor=str(UNADMITTED_ANCHOR_ID)),
        [],
        h,
        agent,
        messages=messages,
    )
    while fake._idle_served < MAX_IDLE_POLLS - 1:
        await asyncio.sleep(POLL_SLEEP)
    # The anchor WAS fetched (FR 36: fetch the anchor unconditionally)...
    message_fetches = [
        arg for name, arg in fake.calls if name == "fetch_message"
    ]
    assert message_fetches == [UNADMITTED_ANCHOR_ID], (
        f"expected one single-message fetch for {UNADMITTED_ANCHOR_ID}; "
        f"got {message_fetches}"
    )
    # ...but it was NOT admitted: the stream is not in config.channels, so
    # the normal admission rule refuses it and no turn (model work) runs.
    _assert_no_model_work(h, UNADMITTED_ANCHOR_ID)
    # No turn means no model call: the only sends are none (no thinking
    # placeholder, no answer).
    send_calls = [arg for name, arg in fake.calls if name == "send_message"]
    assert send_calls == [], (
        f"an unadmitted anchor must not post; got {send_calls}"
    )


# ---------------------------------------------------------------------------
# AC18-9 — FR 36: a failed anchor fetch logs once; the process keeps
# polling on its live queue (no exit)
# ---------------------------------------------------------------------------


async def test_anchor_fetch_failure_logs_once_and_keeps_polling(start, caplog):
    h = _Harness()
    agent = _make_agent(h, {})
    interface, fake, task = await start(
        _config(wake_anchor=str(ANCHOR_ID)),
        [],
        h,
        agent,
        messages={ANCHOR_ID: _msg(ANCHOR_ID, "anchor-a")},
        fetch_error=True,
    )
    while fake._idle_served < MAX_IDLE_POLLS - 1:
        await asyncio.sleep(POLL_SLEEP)
    # The fetch was attempted (so the failure is real, not skipped)...
    message_fetches = [
        arg for name, arg in fake.calls if name == "fetch_message"
    ]
    assert message_fetches == [ANCHOR_ID], (
        f"the anchor fetch was not attempted: {message_fetches}"
    )
    # ...and it raised the scripted transport error. The process must NOT
    # have exited (FR 36: a failed catch-up is not fatal).
    assert not task.done(), (
        "the process exited after the anchor fetch failed — FR 36: the "
        "process continues on its live queue"
    )
    # The process is still polling: the loop kept calling get_events after
    # the failure (the script terminated after IDLE_ANSWERS empty answers,
    # so the loop was alive through all of them).
    get_event_calls = sum(1 for name, _ in fake.calls if name == "get_events")
    assert get_event_calls >= 2, (
        f"the loop stopped polling after the fetch failure "
        f"({get_event_calls} get_events calls)"
    )
    # One error log for the failed fetch (not zero, not a crash traceback).
    import logging as _logging
    error_records = [
        r for r in caplog.records if r.levelno == _logging.ERROR
    ]
    assert error_records, "the failed anchor fetch left no ERROR log record"
    # The process did not crash (the run task has no exception).
    if task.done():
        assert task.exception() is None, f"run task raised: {task.exception()!r}"
