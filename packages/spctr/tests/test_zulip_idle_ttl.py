"""Unit — spc-1136 (harbinger increment 2, AC18): ``--idle-ttl``.

FR 35: ``--idle-ttl SECONDS`` — the Zulip interface stops the process with
exit 0 when no admitted inbound message has arrived and no turn is running
for that long; the schedule engine's pending work counts as a running turn.
Absent or 0 keeps today's behaviour (the poll loop runs until ``stop()``).

Transcribed rows (case table AC18-1..AC18-4):

- ``test_exit_zero_about_two_seconds_after_the_last_admitted_message`` → AC18-1
- ``test_no_exit_while_a_turn_is_streaming_then_ttl_counts_from_turn_end`` → AC18-2
- ``test_a_due_schedule_counts_as_activity``                             → AC18-3
- ``test_without_idle_ttl_the_process_never_exits_on_idle``              → AC18-4 (absent flag)
- ``test_idle_ttl_zero_keeps_today_behaviour``                           → AC18-4 (flag 0)

Shape: the REAL ``ZulipInterface`` poll loop runs over a scripted fake
transport (the cases-file ``zulip`` fake: register, events, messages) and a
fake agent. The fake clock is handed to the interface's existing public
``clock`` seam (the same one the progress throttle uses) so no row burns
real seconds: the clock advances by ``IDLE_TICK`` on each empty poll, so a
TTL of 2 fake seconds is tens of milliseconds of wall time.

The fake transport TERMINATES its event script: scripted batches are served
once, then at most ``MAX_IDLE_POLLS`` empty answers, and every further call
raises — a call past the end of the script never repeats the last reply.
The run task therefore cannot spin past the script: it either returns
(the expected exit) or raises (a crash the test surfaces). The fake clock
advances at most ``MAX_IDLE_POLLS * IDLE_TICK`` fake seconds per drain, so
an AC18-4 "alive" window well past the 2-second TTL costs ~100 ms.

Red on base ``d0ae257`` for the right reason: ``ZulipConfig`` has no
``idle_ttl`` field, so the flag-bearing rows assert
``"idle_ttl" in cfg.model_fields`` (or read it off the interface) and find
nothing — the flag cannot be carried, so no TTL ever fires — while the
absent-flag row fails because today the loop never exits on idle.
"""
from __future__ import annotations

import asyncio
import pathlib
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from spctr.events import AgentDone, AgentTextDelta
from spctr.interfaces.zulip import ZulipConfig, ZulipInterface
from spctr.interfaces.zulip.client import ZulipCredentials
from sr2 import LoadResult

DIEGO_ID = 8
BOT_ID = 9
CHANNEL = 2
TIMEOUT = 10.0

# The due row's next_run_at sits one hour before this real-epoch base. The
# harness-derived engine clock (below) is BASE + fake elapsed seconds, so
# the row is due against the engine exactly when the fake clock reaches
# DUE_AT_FAKE (1.0) and current again immediately after the advance.
_EPOCH_BASE = datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc)

# Each row uses its own (message, topic) pair — a fresh process per row.
MSG_A = 101
MSG_B = 202
MSG_C = 303
MSG_D = 404

# Fake seconds advanced by each EMPTY event poll, and the real sleep that
# yields the loop between polls.
IDLE_TICK = 0.05
POLL_SLEEP = 0.005
# How many empty polls the fake serves before it runs dry. One drain is
# MAX_IDLE_POLLS * IDLE_TICK fake seconds; the AC18-4 window drains the
# script repeatedly to push the fake clock tens of seconds past the TTL.
MAX_IDLE_POLLS = 200


class _ScriptTerminated(Exception):
    """Raised by the fake transport once its event script is exhausted."""


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class _Harness:
    """Shared state: the turn log, one gate per message, and the fake clock.

    ``now()`` is the monotonic clock the interface reads. ``tick()`` advances
    it; AC18-2 freezes it below the TTL (``_freeze``) while its turn runs.
    ``engine_clock()`` derives the schedule engine's UTC clock from the same
    fake clock (see ``_EngineClock``).
    """

    def __init__(self) -> None:
        self.log: list[tuple[str, Any]] = []
        self.started: dict[int, asyncio.Event] = {}
        self.gates: dict[int, asyncio.Event] = {}
        self.time: float = 0.0
        self._freeze: float | None = None

    def now(self) -> float:
        return self.time

    def engine_clock(self) -> "_EngineClock":
        return _EngineClock(self)

    def tick(self, seconds: float = IDLE_TICK) -> None:
        if self._freeze is not None and self.time >= self._freeze:
            return
        self.time += seconds

    def started_event(self, message_id: int) -> asyncio.Event:
        return self.started.setdefault(message_id, asyncio.Event())

    def gate(self, message_id: int) -> asyncio.Event:
        return self.gates.setdefault(message_id, asyncio.Event())


class _FakeSession:
    """One turn: START, then stream until the message's gate opens, then
    END. ``auto_release`` rows open the gate at START (the turn finishes
    immediately); AC18-2 holds the gate open only after the clock is
    frozen, which is what makes the turn "still running" across the TTL."""

    def __init__(
        self, message_id: int, harness: _Harness, auto_release: bool = True
    ) -> None:
        self._id = message_id
        self._h = harness
        self._auto = auto_release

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
        if self._auto:
            self._h.gate(self._id).set()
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
        frame_id_to_message: dict[str, int],
        schedules_handle: Any = None,
        auto_release: bool = True,
    ) -> None:
        # A schedules handle exists only alongside the agent's schedules
        # config block (production builds both from the same YAML).
        self.config = SimpleNamespace(
            agent=SimpleNamespace(
                name="miranda",
                schedules=(
                    SimpleNamespace(zulip_topic="schedules")
                    if schedules_handle is not None else None
                ),
            )
        )
        self._h = harness
        self._frame_to_message = frame_id_to_message
        self._schedules = schedules_handle
        self._auto = auto_release

    def create_session(self, frame_id: str) -> _FakeSession:
        return _FakeSession(
            self._frame_to_message[frame_id], self._h, self._auto
        )

    def apply_config(self, config: Any) -> None:
        pass

    @property
    def schedules(self) -> Any:
        return self._schedules


class _EngineClock:
    """The schedule engine's UTC clock, derived from the harness fake clock.

    ``ScheduleEngine`` owns its own clock (the interface builds it without
    a seam), so the scripted due-at-fake-time row derives the engine's
    "now" from the same fake clock the idle-ttl rows drive:
    ``_EPOCH_BASE + harness.time`` seconds. Frozen between fake ticks —
    elapsed engine time equals elapsed fake time whatever wall time the
    polls take.
    """

    def __init__(self, harness: "_Harness") -> None:
        self._h = harness

    def __call__(self) -> datetime:
        return _EPOCH_BASE + timedelta(seconds=self._h.time)


class _ScheduleStore:
    """Scripted schedule store: ONE due row, due only at fake time >= 1.0.

    At startup (time 0) the store reports nothing, so the real engine's
    ``_catch_up`` finds no work. When the clock passes 1.0 the engine's own
    poll sees the due row and runs it through the REAL
    ``_catch_up``/``_execute`` path (command payload ``true``), advancing
    the row here — which records the finish into the harness log.

    The scheduled row is due only against the FAKE idle clock (``due_at``),
    so the engine's own wall clock is replaced (below) with one derived
    from that same fake: a constant real-epoch base plus the fake elapsed
    seconds. The row's ``next_run_at`` sits one hour before that base, so
    the engine sees it due exactly when the fake clock reaches ``due_at``
    and current immediately after the advance.
    """

    def __init__(self, harness: _Harness, due_at: float) -> None:
        self._h = harness
        self._due_at = due_at
        self._fired = False
        self.engine_clock = _EngineClock(harness)
        self._row = SimpleNamespace(
            id="s1",
            agent="miranda",
            platform="zulip",
            cron="* * * * *",
            next_run_at=_EPOCH_BASE - timedelta(hours=1),
            status="active",
            label=None,
            dest_channel_id=str(CHANNEL),
            topic="",
            on_miss="run_late",
            payload_type="command",
            payload='{"command": "true"}',
        )

    def _due(self) -> list:
        # Fires once: a real row advances past now after its run, so it is
        # seen due at most once across the test's polls.
        if self._h.time >= self._due_at and not self._fired:
            return [self._row]
        return []

    async def due_async(self, now: Any, platform: Any = None) -> list:
        return self._due()

    async def recover_claimed_async(self, now: Any, platform: Any = None) -> list:
        return []

    async def claim_async(
        self, schedule_id: str, platform: Any = None, now: Any = None
    ) -> bool:
        return True

    async def advance_after_run_async(
        self,
        schedule_id: str,
        next_run_at: Any,
        now: Any,
        status: str,
        error: Any = None,
    ) -> None:
        self._fired = True
        self._h.log.append(("SCHEDULE_FINISHED", round(self._h.time, 3)))

    async def reschedule_async(
        self, schedule_id: str, old: Any, new: Any
    ) -> bool:
        return True

    # ---- sync facades the engine's poll loop calls through to_thread ----
    # The REAL ScheduleEngine._scan sweeps temp files and scans the store
    # directory on every poll; without these the poll loop dies with
    # AttributeError before the scripted due row can ever be reached.
    # The shape mirrors the sibling file's store stub.
    def sweep_temp_files(self, now: Any, poll_seconds: Any) -> None:
        return None

    def scan(self) -> tuple[list, list]:
        return self._due(), []


class _ScheduleHandle:
    """The ``agent.schedules`` seam: exactly what the interface's
    ``_start_schedules`` reads, so the interface builds a REAL
    ``ScheduleEngine`` over the scripted store. ``tz`` is only touched by
    the reschedule path, which this row never takes.

    ``clock`` is the seam the AC18-3 runner sets to the harness-derived
    engine clock. A production implementation that never grows a clock
    seam for the engine leaves the scripted row unreachable (the row then
    fails on the missing SCHEDULE_FINISHED evidence, not silently passes).
    """

    def __init__(self, harness: _Harness, due_at: float = 1.0) -> None:
        self.store = _ScheduleStore(harness, due_at)
        self.poll_seconds = IDLE_TICK
        self.tz = None
        self.agent_name = "miranda"
        self.command_timeout = 1.0
        self.agent_timeout = 1.0
        self.invalid_notice_channel_id = ""
        self.texts = None
        self.tool = None
        self.clock = None


class _FakeZulip:
    """The scripted ``zulip`` fake: register + events, plus the wake-anchor
    fetch seam (``get_message``/``get_messages``) the interface must call
    after ``_register`` when a numeric anchor is configured.

    Every call is recorded in ``calls`` in order. The event script is
    TERMINATING: scripted batches are served once, then at most
    ``MAX_IDLE_POLLS`` empty answers (each advancing the harness clock),
    then every further call raises ``_ScriptTerminated`` — never a repeat
    of the last reply. ``refill()`` re-arms the budget, which is how AC18-4
    keeps a no-TTL process polling and proves it is STILL polling.
    """

    def __init__(self, batches: list[list[dict]]) -> None:
        self._batches = list(batches)
        self._idle_served = 0
        self._harness: _Harness | None = None
        self.calls: list[tuple[str, Any]] = []
        self.send_log: list[tuple[str, str]] = []
        self._next_send_id = 900

    def bind(self, harness: _Harness) -> None:
        self._harness = harness

    def refill(self) -> None:
        """Re-arm the terminating script (AC18-4's still-polling proof)."""
        self._idle_served = 0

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
            "streams": [{"name": "sandbox", "stream_id": CHANNEL}],
        }

    async def get_events(self, queue_id: str, last_event_id: int) -> dict:
        assert self._harness is not None, "fake not bound to a harness"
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
            self._idle_served += 1
            self._harness.tick()
            self.calls.append(("get_events", round(self._harness.time, 4)))
            await asyncio.sleep(POLL_SLEEP)
            return {"events": []}
        raise _ScriptTerminated(
            "get_events called past the end of the scripted events; the "
            "script is over — call refill() to keep a no-TTL process alive"
        )

    async def get_message(self, message_id: int) -> dict:
        raise AssertionError("no wake-anchor fetch in the idle-ttl rows")

    async def get_messages(self, **kwargs: Any) -> dict:
        raise AssertionError("no wake-anchor fetch in the idle-ttl rows")

    async def get_topic_messages(self, channel_id: int, topic: str, **_query: Any) -> dict:
        return {"messages": []}

    async def send_message(self, **kwargs: Any) -> int:
        self.calls.append(("send_message", dict(kwargs)))
        self.send_log.append(("send_message", str(kwargs.get("content", ""))))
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


def _msg(message_id: int, topic: str) -> dict:
    return {
        "id": message_id,
        "type": "stream",
        "stream_id": CHANNEL,
        "subject": topic,
        "sender_id": DIEGO_ID,
        "content": f"hello {message_id}",
        "display_recipient": "sandbox",
    }


def _config_kwargs(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "zuliprc": "unused",
        "users": [DIEGO_ID],
        "channels": [CHANNEL],
        "edit_stream_interval": 0,
    }
    base.update(over)
    return base


def _config(**over: Any) -> ZulipConfig:
    return ZulipConfig(**_config_kwargs(**over))


def _idle_ttl_supported() -> bool:
    return "idle_ttl" in ZulipConfig.model_fields


@pytest.fixture
def start(monkeypatch):
    """Start the real interface over a scripted fake transport and clock.

    Patches the interface module's ``load_zulip_credentials`` and
    ``ZulipClient``. The fake clock is handed to the interface's public
    ``clock`` parameter (the documented test seam) — the test NEVER patches
    the global ``time`` module, which would freeze the event loop itself.
    Yields an async runner: ``await start(config, batches, harness, agent)``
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
        *,
        auto_release: bool = True,
    ) -> tuple[ZulipInterface, _FakeZulip, asyncio.Task]:
        fake = _FakeZulip(batches)
        fake.bind(harness)
        monkeypatch.setattr(iface_mod, "ZulipClient", lambda **kw: fake)
        agent._auto = auto_release
        interface = ZulipInterface(config, clock=harness.now)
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
    topic: str,
    message_id: int,
    schedules_handle: Any = None,
    *,
    auto_release: bool = True,
) -> _FakeAgent:
    # The frame id is ``topic_frame_id(name, origin, channel, topic)`` —
    # resolve it through the PUBLIC helper so the mapping stays honest.
    from spctr.interfaces.zulip.interface import topic_frame_id

    frame_id = topic_frame_id("miranda", "https://zulip.example", CHANNEL, topic)
    return _FakeAgent(
        harness, {frame_id: message_id},
        schedules_handle=schedules_handle, auto_release=auto_release,
    )


async def _until(predicate, timeout: float = TIMEOUT) -> None:
    async def wait() -> None:
        while not predicate():
            await asyncio.sleep(0.005)
    await asyncio.wait_for(wait(), timeout)


def _assert_exit_0(task: asyncio.Task) -> None:
    assert not task.cancelled()
    exc = task.exception()
    assert exc is None, f"run task raised: {exc!r}"
    assert task.result() is None, (
        f"interface.run returned {task.result()!r} — the process must stop "
        "cleanly (exit 0), not by raising or returning a value"
    )


async def _await_exit(task: asyncio.Task, harness: _Harness) -> None:
    """Await the run task. The fake transport terminates its script, so a
    loop that never exits raises ``_ScriptTerminated`` out of the task
    (surfaced as a raised task exception by ``_assert_exit_0``) rather than
    hanging; the wall timeout is the outer safety net."""
    try:
        await asyncio.wait_for(task, TIMEOUT)
    except asyncio.TimeoutError:
        pytest.fail(
            "the process was still running after its scripted transport ran "
            f"dry (fake time {harness.time:.2f}s) — FR 35: with --idle-ttl "
            "it must exit 0 once the TTL elapses with no admitted message "
            "and no running turn"
        )
    _assert_exit_0(task)


# ---------------------------------------------------------------------------
# AC18-1 — FR 35: exits 0 about two seconds after the last admitted message
# ---------------------------------------------------------------------------


async def test_exit_zero_about_two_seconds_after_the_last_admitted_message(start):
    assert _idle_ttl_supported(), (
        "ZulipConfig carries no idle_ttl field — the --idle-ttl flag has "
        "nothing to set (FR 35)"
    )
    h = _Harness()
    agent = _make_agent(h, "solo", MSG_A)
    interface, fake, task = await start(
        _config(idle_ttl=2), [[_msg(MSG_A, "solo")]], h, agent
    )
    # The turn opens its gate at START, so the admitted message finishes at
    # fake t≈0; the clock then advances with the empty polls.
    await _until(lambda: ("END", MSG_A) in h.log)
    await _await_exit(task, h)
    assert 1.8 <= h.time <= 3.2, (
        f"exited at fake time {h.time:.2f}s after the last admitted "
        "message; FR 35: about two seconds (idle-ttl 2)"
    )


# ---------------------------------------------------------------------------
# AC18-2 — FR 35: no exit while a turn runs; the TTL counts from turn end
# ---------------------------------------------------------------------------


async def test_no_exit_while_a_turn_is_streaming_then_ttl_counts_from_turn_end(start):
    assert _idle_ttl_supported(), "ZulipConfig carries no idle_ttl field (FR 35)"
    h = _Harness()
    # The turn holds its gate open only when the test opens it (below), so
    # the clock freeze below the TTL is observable: while the turn runs at
    # the frozen time, no exit may happen.
    agent = _make_agent(h, "held", MSG_B, auto_release=False)
    h._freeze = 1.95  # just below the TTL of 2
    interface, fake, task = await start(
        _config(idle_ttl=2), [[_msg(MSG_B, "held")]], h, agent,
        auto_release=False,
    )
    await _until(lambda: ("START", MSG_B) in h.log)
    # Run the loop (empty polls) up to the frozen point.
    await _until(lambda: h.time >= 1.9)
    if task.done():
        pytest.fail(
            f"the process exited at fake time {h.time:.2f}s (the clock is "
            "frozen below the TTL of 2) while the turn was still streaming "
            "— FR 35: no exit while a turn runs"
        )
    # Release the turn; the clock resumes from 1.95, so exit lands at
    # ≈ 1.95 + 2 ≈ 3.95 — the TTL counted from the turn's end, not from
    # the turn's start at 0 (which would have been ≈2.0, inside the frozen
    # window the row just checked).
    h._freeze = None
    h.gate(MSG_B).set()
    await _until(lambda: ("END", MSG_B) in h.log)
    await _await_exit(task, h)
    assert 3.7 <= h.time <= 4.2, (
        f"exited at fake time {h.time:.2f}s; the TTL must count from the "
        "turn END (≈1.95) + 2 ≈ 3.95, not from the turn start"
    )


# ---------------------------------------------------------------------------
# AC18-3 — FR 35: a due schedule counts as activity
# ---------------------------------------------------------------------------


async def test_a_due_schedule_counts_as_activity(start, monkeypatch):
    assert _idle_ttl_supported(), "ZulipConfig carries no idle_ttl field (FR 35)"
    # Pin the schedule command payload's log directory into the conftest's
    # isolated SR2_HOME (the engine runs the payload for real).
    import os

    import spctr.schedules.command as command_mod

    monkeypatch.setattr(
        command_mod,
        "log_dir_for",
        lambda agent, now=None: (
            pathlib.Path(os.environ["SR2_HOME"])
            / "logs" / "schedules" / agent
        ),
    )

    h = _Harness()
    agent = _make_agent(
        h, "sched", MSG_C, schedules_handle=_ScheduleHandle(h, due_at=1.0)
    )
    # The scripted due-at-fake-time row needs the engine's own clock to
    # follow the harness clock: wrap the REAL ScheduleEngine so it runs on
    # the derived clock (see _EngineClock). Every other argument and every
    # line of engine behaviour are untouched.
    import spctr.interfaces.zulip.interface as iface_mod
    from spctr.schedules.engine import ScheduleEngine

    real_init = ScheduleEngine.__init__

    def _init_on_fake_clock(self, store, *a, **kw):
        if getattr(store, "engine_clock", None) is not None:
            kw["clock"] = store.engine_clock
        real_init(self, store, *a, **kw)

    monkeypatch.setattr(ScheduleEngine, "__init__", _init_on_fake_clock)
    interface, fake, task = await start(
        _config(idle_ttl=2), [[_msg(MSG_C, "sched")]], h, agent
    )
    await _until(lambda: ("END", MSG_C) in h.log)

    # The clock advances with the empty polls. The schedule row is due at
    # fake t=1.0; the engine's own poll (IDLE_TICK, through the interface's
    # REAL _start_schedules → ScheduleEngine path) claims and runs it then.
    await _until(
        lambda: any(name == "SCHEDULE_FINISHED" for name, _ in h.log),
        timeout=TIMEOUT,
    )
    finished_at = next(t for name, t in h.log if name == "SCHEDULE_FINISHED")
    assert finished_at >= 1.0, (
        f"the schedule fired at {finished_at}; it was due at 1.0"
    )
    # If the schedule did NOT count as activity, the process would have
    # exited at ≈2.0 (turn end 0.0 + TTL 2.0) — before the schedule
    # finished at ≈1.0 and its own TTL lands at ≈3.0.
    if task.done():
        pytest.fail(
            f"the process exited at fake time {h.time:.2f}s, before/while "
            "the due schedule was running — FR 35: the schedule engine's "
            "pending work counts as a running turn"
        )
    await _await_exit(task, h)
    assert finished_at + 1.8 <= h.time <= finished_at + 3.2, (
        f"exited at fake time {h.time:.2f}s; the schedule finished at "
        f"{finished_at} and FR 35 counts its work as activity — exit only "
        "after it finishes AND the TTL elapses (≈3.0, not 2.0)"
    )


# ---------------------------------------------------------------------------
# AC18-4 — FR 35: absent / 0 keeps today's behaviour (never exits on idle)
# ---------------------------------------------------------------------------


async def _assert_alive_past_ttl(h, fake, task, *, flag: str) -> None:
    """Run the process (fake clock) well PAST the 2-second window the
    flagged rows exit inside, re-arming the terminating script each time.
    A correct no-TTL process keeps polling through every refill; a wrong
    one has already returned, which the run-task check surfaces.

    Bounded: each refill drains at most MAX_IDLE_POLLS polls (~1 fake s of
    wall time per drain) and each drain breaks early if the run task ends."""
    target = 20.0  # fake seconds — 10x the TTL the flagged rows exit inside
    drains = 0
    while h.time < target and not task.done():
        await _until(
            lambda: h.time >= target or task.done() or fake._idle_served >= MAX_IDLE_POLLS - 1,
            timeout=TIMEOUT,
        )
        fake.refill()
        drains += 1
        if drains > 10:  # never spin: 10 drains is ~100 polls of slack
            break
    if task.done():
        exc = task.exception()
        pytest.fail(
            f"the process ended on its own at fake time {h.time:.2f}s "
            f"({flag}): exception {exc!r} — FR 35: absent or 0 keeps "
            "today's behaviour (poll until stop() is called)"
        )


async def test_without_idle_ttl_the_process_never_exits_on_idle(start):
    h = _Harness()
    agent = _make_agent(h, "plain", MSG_D)
    interface, fake, task = await start(
        _config(),  # no idle_ttl key at all
        [[_msg(MSG_D, "plain")]], h, agent
    )
    await _until(lambda: ("END", MSG_D) in h.log)
    await _assert_alive_past_ttl(h, fake, task, flag="no --idle-ttl")
    fake.refill()
    await asyncio.wait_for(interface.stop(), TIMEOUT)
    await asyncio.wait_for(task, TIMEOUT)
    assert not task.cancelled()
    assert task.exception() is None, f"stop path raised: {task.exception()!r}"


async def test_idle_ttl_zero_keeps_today_behaviour(start):
    assert _idle_ttl_supported(), (
        "ZulipConfig carries no idle_ttl field, so --idle-ttl 0 cannot be "
        "distinguished from absent (FR 35)"
    )
    h = _Harness()
    agent = _make_agent(h, "zero", MSG_D + 100)
    interface, fake, task = await start(
        _config(idle_ttl=0),  # explicit 0 = absent
        [[_msg(MSG_D + 100, "zero")]], h, agent
    )
    await _until(lambda: ("END", MSG_D + 100) in h.log)
    await _assert_alive_past_ttl(h, fake, task, flag="--idle-ttl 0")
    fake.refill()
    await asyncio.wait_for(interface.stop(), TIMEOUT)
    await asyncio.wait_for(task, TIMEOUT)
    assert not task.cancelled()
    assert task.exception() is None, f"stop path raised: {task.exception()!r}"


# ---------------------------------------------------------------------------
# AC18-3 (regression, direct build): a schedule run longer than the TTL
# ---------------------------------------------------------------------------


async def test_a_schedule_run_longer_than_the_ttl_holds_the_exit():
    """FR 35: a schedule run is a running turn until it ends, however long
    the payload runs; the TTL then counts from its end."""
    h = _Harness()
    interface = ZulipInterface(_config(idle_ttl=2), clock=h.now)

    interface._schedule_runs_changed(1)             # the engine starts a run
    h.time = 10.0                                   # payload still running
    assert not interface._idle_expired()
    interface._schedule_runs_changed(0)             # the run ends
    h.time = 11.9
    assert not interface._idle_expired()
    h.time = 12.0
    assert interface._idle_expired()


async def test_engine_reports_runs_in_flight_to_its_observer():
    """spc-1136: the engine reports each payload run's start and end."""
    from zoneinfo import ZoneInfo

    from spctr.schedules.engine import ScheduleEngine

    seen: list[int] = []
    engine = ScheduleEngine(
        SimpleNamespace(), send=None, poll_seconds=1, tz=ZoneInfo("UTC"),
        agent_name="miranda", on_runs_changed=seen.append,
    )

    async def _untracked(sched, fire_time):
        assert seen == [1]
        raise RuntimeError("payload failed")

    engine._execute_untracked = _untracked
    with pytest.raises(RuntimeError):
        await engine._execute(None, None)
    assert seen == [1, 0]
